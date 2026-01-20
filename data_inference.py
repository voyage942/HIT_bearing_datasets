import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pywt
import os
import json
from datetime import datetime
import io
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd

# 设置中文字体
rcParams["font.family"] = ["Microsoft YaHei"]


class FaultDiagnosisInference:
    """故障诊断推理类"""

    def __init__(self, model_path, device=None):
        """
        初始化故障诊断推理引擎

        参数:
            model_path: 训练好的模型权重路径
            device: 指定设备 (cpu/cuda), 默认自动选择
        """
        # 设置设备
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 加载模型
        self.model = self._load_model(model_path)
        self.model.eval()  # 设置为评估模式

        # 定义类别名称
        self.class_names = ['正常', '内圈故障', '外圈故障']

        # CWT参数 (与训练时一致)
        self.sampling_rate = 25000  # 采样率(Hz)
        self.sampling_period = 1.0 / self.sampling_rate  # 采样周期(s)
        self.totalscal = 128  # 尺度长度
        self.wavename = 'cmor100-1'  # 小波基函数

        # 图像预处理 (与训练时一致)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # 调整图像大小
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])  # ImageNet标准化
        ])

    def _load_model(self, model_path):
        """加载训练好的模型"""

        # 定义模型结构 (必须与训练时完全一致)
        class ClassicCNN(nn.Module):
            def __init__(self, num_classes=3):
                super(ClassicCNN, self).__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),

                    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),

                    nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )

                # 计算全连接层输入尺寸
                self.avgpool = nn.AdaptiveAvgPool2d((28, 28))
                self.classifier = nn.Sequential(
                    nn.Linear(256 * 28 * 28, 1024),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(1024, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(512, num_classes)
                )

            def forward(self, x):
                x = self.features(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.classifier(x)
                return x

        # 创建模型实例
        model = ClassicCNN(num_classes=3)

        # 安全地加载模型权重
        try:
            # 首先尝试使用 weights_only=True (更安全的方式)
            model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        except (TypeError, RuntimeError) as e:
            # 如果失败，回退到传统方式并显示警告
            print(f"警告: 使用传统方式加载模型，可能存在安全风险: {e}")
            print("建议重新保存模型以使用更安全的 weights_only=True 模式")
            model.load_state_dict(torch.load(model_path, map_location=self.device))

        model.to(self.device)
        return model

    def signal_to_cwt_image(self, signal, save_path=None):
        """
        将一维信号转换为CWT时频图像

        参数:
            signal: 一维振动信号 (numpy数组)
            save_path: 可选，保存图像路径

        返回:
            PIL图像对象
        """
        try:
            # 确保信号长度正确
            if len(signal) != 2048:
                print(f"警告: 信号长度应为2048，当前为{len(signal)}，将自动调整")
                if len(signal) > 2048:
                    signal = signal[:2048]
                else:
                    signal = np.pad(signal, (0, 2048 - len(signal)), 'constant')

            # 计算小波参数
            fc = pywt.central_frequency(self.wavename)
            cparam = 4 * fc * self.totalscal
            scales = cparam / np.arange(self.totalscal, 0, -1)  # 生成从高频到低频的尺度

            # 执行小波变换
            coefficients, frequencies = pywt.cwt(signal, scales, self.wavename, self.sampling_period)
            amp = abs(coefficients)  # 计算幅度

            # 生成时间轴
            t = np.linspace(0, len(signal) * self.sampling_period, len(signal))

            # 创建图像
            fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
            contour = ax.contourf(t, frequencies, amp, cmap='jet')
            plt.colorbar(contour, label='小波系数幅度')
            ax.set_title('振动信号时频分析')
            ax.set_xlabel('时间 (秒)')
            ax.set_ylabel('频率 (Hz)')
            plt.tight_layout()

            # 保存图像（如果指定了路径）
            if save_path:
                plt.savefig(save_path, dpi=100, bbox_inches='tight')

            # 将图像转换为PIL图像（修复的方法）
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            pil_image = Image.open(buf)

            plt.close(fig)
            return pil_image

        except Exception as e:
            print(f"CWT转换失败: {e}")
            plt.close()
            return None

    def preprocess_image(self, image):
        """
        预处理图像以供模型输入

        参数:
            image: PIL图像对象

        返回:
            预处理后的图像张量
        """
        # 确保图像是RGB模式（3通道）
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self.transform(image).unsqueeze(0)  # 增加批次维度

    def predict_from_signal(self, signal, save_image_path=None):
        """
        对振动信号进行故障诊断

        参数:
            signal: 一维振动信号 (numpy数组)
            save_image_path: 可选，保存CWT图像路径

        返回:
            诊断结果字典
        """
        # 转换为时频图像
        cwt_image = self.signal_to_cwt_image(signal, save_image_path)
        if cwt_image is None:
            return {"error": "CWT图像生成失败"}

        # 预处理图像
        input_tensor = self.preprocess_image(cwt_image).to(self.device)

        # 模型推理
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

        # 构建结果字典
        result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "class_id": predicted_class.item(),
            "class_name": self.class_names[predicted_class.item()],
            "confidence": confidence.item(),
            "probabilities": probabilities.squeeze().cpu().numpy().tolist(),
            "status": "正常" if predicted_class.item() == 0 else "故障"
        }

        return result

    def predict_from_image(self, image_path):
        """
        直接从时频图像进行故障诊断

        参数:
            image_path: 时频图像文件路径

        返回:
            诊断结果字典
        """
        try:
            # 打开图像
            image = Image.open(image_path)

            # 预处理图像
            input_tensor = self.preprocess_image(image).to(self.device)

            # 模型推理
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)

            # 构建结果字典
            result = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "class_id": predicted_class.item(),
                "class_name": self.class_names[predicted_class.item()],
                "confidence": confidence.item(),
                "probabilities": probabilities.squeeze().cpu().numpy().tolist(),
                "status": "正常" if predicted_class.item() == 0 else "故障"
            }

            return result
        except Exception as e:
            return {"error": f"图像处理失败: {str(e)}"}


class FaultDiagnosisGUI:
    """故障诊断GUI界面"""

    def __init__(self, root, inference_engine):
        self.root = root
        self.inference = inference_engine
        self.setup_gui()

    def setup_gui(self):
        """设置GUI界面"""
        self.root.title("航空发动机故障诊断系统")
        self.root.geometry("800x600")

        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 输入方式选择
        input_frame = ttk.LabelFrame(main_frame, text="输入方式", padding="10")
        input_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(input_frame, text="选择振动信号文件",
                   command=self.load_signal_file).grid(row=0, column=0, padx=5)
        ttk.Button(input_frame, text="选择时频图像文件",
                   command=self.load_image_file).grid(row=0, column=1, padx=5)

        # 信号显示区域
        signal_frame = ttk.LabelFrame(main_frame, text="信号/图像预览", padding="10")
        signal_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)

        self.signal_canvas = tk.Canvas(signal_frame, width=400, height=300, bg="white")
        self.signal_canvas.grid(row=0, column=0)

        # 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="诊断结果", padding="10")
        result_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)

        self.result_text = tk.Text(result_frame, width=40, height=15)
        self.result_text.grid(row=0, column=0)

        # 诊断按钮
        ttk.Button(main_frame, text="开始诊断",
                   command=self.run_diagnosis).grid(row=2, column=0, columnspan=2, pady=10)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=1, column=0, sticky=(tk.W, tk.E))

        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        signal_frame.columnconfigure(0, weight=1)
        signal_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        # 初始化变量
        self.current_signal = None
        self.current_image_path = None
        self.input_mode = None  # 'signal' 或 'image'

    def load_signal_file(self):
        """加载振动信号文件"""
        file_path = filedialog.askopenfilename(
            title="选择振动信号文件",
            filetypes=[("文本文件", "*.txt"), ("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                # 读取信号文件
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path, header=None)
                    signal = df.values.flatten()
                else:
                    signal = np.loadtxt(file_path)

                # 检查信号长度
                if len(signal) != 2048:
                    messagebox.showwarning("警告", f"信号长度应为2048，当前为{len(signal)}")
                    return

                self.current_signal = signal
                self.current_image_path = None
                self.input_mode = 'signal'

                # 绘制信号图像
                self.plot_signal(signal)
                self.status_var.set(f"已加载信号文件: {os.path.basename(file_path)}")

            except Exception as e:
                messagebox.showerror("错误", f"加载信号文件失败: {str(e)}")

    def load_image_file(self):
        """加载时频图像文件"""
        file_path = filedialog.askopenfilename(
            title="选择时频图像文件",
            filetypes=[("图像文件", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                # 显示图像
                image = Image.open(file_path)
                image.thumbnail((400, 300))
                photo = ImageTk.PhotoImage(image)

                self.signal_canvas.delete("all")
                self.signal_canvas.create_image(200, 150, image=photo)
                self.signal_canvas.image = photo  # 保持引用

                self.current_image_path = file_path
                self.current_signal = None
                self.input_mode = 'image'

                self.status_var.set(f"已加载图像文件: {os.path.basename(file_path)}")

            except Exception as e:
                messagebox.showerror("错误", f"加载图像文件失败: {str(e)}")

    def plot_signal(self, signal):
        """绘制信号图像"""
        # 清空画布
        self.signal_canvas.delete("all")

        # 计算绘图参数
        width = 400
        height = 300
        padding = 20

        # 绘制坐标轴
        self.signal_canvas.create_line(padding, height - padding, width - padding, height - padding, width=2)  # X轴
        self.signal_canvas.create_line(padding, padding, padding, height - padding, width=2)  # Y轴

        # 归一化信号
        signal_min, signal_max = np.min(signal), np.max(signal)
        if signal_max - signal_min > 0:
            normalized_signal = (signal - signal_min) / (signal_max - signal_min)
        else:
            normalized_signal = np.zeros_like(signal)

        # 绘制信号
        x_scale = (width - 2 * padding) / len(signal)
        y_scale = height - 2 * padding

        points = []
        for i, value in enumerate(normalized_signal):
            x = padding + i * x_scale
            y = height - padding - value * y_scale
            points.append((x, y))

        for i in range(len(points) - 1):
            self.signal_canvas.create_line(points[i][0], points[i][1],
                                           points[i + 1][0], points[i + 1][1],
                                           fill="blue", width=1)

    def run_diagnosis(self):
        """运行故障诊断"""
        if self.input_mode == 'signal' and self.current_signal is not None:
            self.status_var.set("正在进行信号诊断...")
            self.root.update()

            result = self.inference.predict_from_signal(self.current_signal)
            self.display_result(result)

        elif self.input_mode == 'image' and self.current_image_path is not None:
            self.status_var.set("正在进行图像诊断...")
            self.root.update()

            result = self.inference.predict_from_image(self.current_image_path)
            self.display_result(result)

        else:
            messagebox.showwarning("警告", "请先选择输入文件")

    def display_result(self, result):
        """显示诊断结果"""
        self.result_text.delete(1.0, tk.END)

        if "error" in result:
            self.result_text.insert(tk.END, f"错误: {result['error']}")
            self.status_var.set("诊断失败")
            return

        # 格式化结果显示
        result_str = f"诊断时间: {result['timestamp']}\n\n"
        result_str += f"诊断结果: {result['class_name']}\n"
        result_str += f"置信度: {result['confidence']:.4f}\n"
        result_str += f"状态: {result['status']}\n\n"
        result_str += "各类别概率:\n"

        for i, prob in enumerate(result['probabilities']):
            result_str += f"  {self.inference.class_names[i]}: {prob:.4f}\n"

        self.result_text.insert(tk.END, result_str)
        self.status_var.set("诊断完成")

        # 显示诊断结论
        if result['class_id'] == 0:
            messagebox.showinfo("诊断结果", "设备状态正常")
        else:
            messagebox.showwarning("诊断结果", f"检测到故障: {result['class_name']}")


# 使用示例
if __name__ == "__main__":
    # 初始化推理引擎
    inference_engine = FaultDiagnosisInference(
        model_path="results/best_model.pth"  # 替换为你的模型路径
    )

    # 创建GUI界面
    root = tk.Tk()
    app = FaultDiagnosisGUI(root, inference_engine)

    # 运行GUI主循环
    root.mainloop()