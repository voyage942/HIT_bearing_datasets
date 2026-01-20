import numpy as np
import matplotlib.pyplot as plt
import pywt
import os
import tqdm
from matplotlib import rcParams
from pathlib import Path

# 设置中文字体
rcParams["font.family"] = ["Microsoft YaHei"]

# 数据参数
data_folder = "progressed_data"
save_folder = "wavelet_images"  # 保存图像的根文件夹
sampling_rate = 25000  # 采样率(Hz)
sampling_period = 1.0 / sampling_rate  # 采样周期(s)
totalscal = 128  # 尺度长度
wavename = 'cmor100-1'  # 小波基函数
image_dpi = 300  # 图像分辨率
image_size = (12, 8)  # 调整图像高宽比，解决显示不全问题

# 创建保存文件夹
try:
    y_train = np.load(os.path.join(data_folder, 'y_train.npy'))
    for folder in ["train", "test", "val"]:
        for label in np.unique(y_train):
            save_path = os.path.join(save_folder, folder, str(label))
            Path(save_path).mkdir(parents=True, exist_ok=True)
except Exception as e:
    print(f"标签加载失败，将不按标签分类保存: {e}")
    for folder in ["train", "test", "val"]:
        save_path = os.path.join(save_folder, folder)
        Path(save_path).mkdir(parents=True, exist_ok=True)


# 定义小波变换与图像生成函数
def generate_wavelet_image(signal, label, folder, index, save=True):
    """对单个信号进行小波变换并生成时频图像"""
    try:
        # 计算小波参数
        fc = pywt.central_frequency(wavename)
        cparam = 4 * fc * totalscal  # 用户指定的cparam计算方式
        scales = cparam / np.arange(totalscal, 0, -1)  # 生成从高频到低频的尺度

        # 执行小波变换
        coefficients, frequencies = pywt.cwt(signal, scales, wavename, sampling_period)
        amp = abs(coefficients)  # 计算幅度

        # 生成时间轴
        t = np.linspace(0, len(signal) * sampling_period, len(signal))

        # 创建图像（关键修改点：调整图形参数）
        plt.figure(figsize=image_size, dpi=image_dpi)
        plt.contourf(t, frequencies, amp, cmap='jet')
        plt.colorbar(label='小波系数幅度', pad=0.01)  # 调整颜色条边距
        plt.title(f'标签: {label} (样本#{index})', y=1.02)  # 标题上移
        plt.xlabel('时间 (秒)')
        plt.ylabel('频率 (Hz)')

        # 优化布局（关键修改点）
        plt.subplots_adjust(top=0.95, bottom=0.1, left=0.1, right=0.9)
        # 不使用tight_layout，避免自动裁剪
        # plt.tight_layout()

        # 保存图像（关键修改点：取消bbox_inches）
        if save:
            save_path = os.path.join(save_folder, folder, str(label), f"sample_{index}.png")
            plt.savefig(save_path, dpi=image_dpi, bbox_inches=None)

        plt.close()
        return True
    except Exception as e:
        print(f"处理样本时出错: {e}")
        plt.close()
        return False


# 处理训练集
print("处理训练集...")
try:
    X_train = np.load(os.path.join(data_folder, 'X_train.npy'))
    y_train = np.load(os.path.join(data_folder, 'y_train.npy'))
    for i in tqdm.tqdm(range(len(X_train))):
        generate_wavelet_image(X_train[i], y_train[i], "train", i)
except Exception as e:
    print(f"训练集加载失败: {e}")

# 处理测试集（如果存在）
if os.path.exists(os.path.join(data_folder, 'X_test.npy')):
    print("处理测试集...")
    try:
        X_test = np.load(os.path.join(data_folder, 'X_test.npy'))
        y_test = np.load(os.path.join(data_folder, 'y_test.npy'))
        for i in tqdm.tqdm(range(len(X_test))):
            generate_wavelet_image(X_test[i], y_test[i], "test", i)
    except Exception as e:
        print(f"测试集加载失败: {e}")

# 处理验证集（如果存在）
if os.path.exists(os.path.join(data_folder, 'X_val.npy')):
    print("处理验证集...")
    try:
        X_val = np.load(os.path.join(data_folder, 'X_val.npy'))
        y_val = np.load(os.path.join(data_folder, 'y_val.npy'))
        for i in tqdm.tqdm(range(len(X_val))):
            generate_wavelet_image(X_val[i], y_val[i], "val", i)
    except Exception as e:
        print(f"验证集加载失败: {e}")

print("所有小波变换图像生成完成！")