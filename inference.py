import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pywt
import os
import json
from datetime import datetime
import io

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
                print(f"警告: 信号长度应为20480，当前为{len(signal)}，将自动调整")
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

    def predict(self, signal, save_image_path=None):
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

    def batch_predict(self, signal_list, save_dir=None):
        """
        批量预测

        参数:
            signal_list: 信号列表
            save_dir: 可选，保存图像目录

        返回:
            批量预测结果列表
        """
        results = []
        for i, signal in enumerate(signal_list):
            save_path = os.path.join(save_dir, f"signal_{i}.png") if save_dir else None
            result = self.predict(signal, save_path)
            results.append(result)

        return results


# 使用示例
if __name__ == "__main__":
    # 初始化推理引擎
    inference_engine = FaultDiagnosisInference(
        model_path="results/best_model.pth"  # 替换为你的模型路径
    )

    # 示例信号 (实际应从传感器或文件读取)
    # 生成长度为2048的随机信号模拟振动数据
    sample_signal = np.random.randn(2048)  # 修改为正确的长度2048

    # 进行故障诊断
    result = inference_engine.predict(
        sample_signal,
        save_image_path="cwt_example.png"  # 可选保存图像
    )

    # 打印结果
    print("故障诊断结果:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # 批量预测示例
    # signals = [np.random.randn(20480) for _ in range(5)]
    # batch_results = inference_engine.batch_predict(signals, save_dir="batch_images")
    # print(f"批量处理完成，共{len(batch_results)}个结果")