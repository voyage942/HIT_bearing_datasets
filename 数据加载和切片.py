import numpy as np
from sklearn.model_selection import train_test_split

# 设置数据路径
base_path = r"原始数据"

# 只选择通道3 (索引为2，因为Python索引从0开始)
channel_index = 2


# 加载并处理数据
def load_data(file_name, sample_ranges):
    """
    从指定文件加载多个样本范围的数据，并只提取通道3
    """
    all_samples = []
    for start, end in sample_ranges:
        data = np.load(f"{base_path}\\{file_name}.npy")
        # 只提取通道3的数据并压缩维度
        samples = np.squeeze(data[start:end, channel_index, :])
        all_samples.append(samples)
    return np.concatenate(all_samples)


# 定义每个文件的切片范围
data1_ranges = [(0, 10), (90, 100), (200, 210),(360, 370),(450, 460)]  # 正常模式，50个样本
data2_ranges = [(0, 10), (90, 100), (200, 210),(360, 370),(440, 450)]  # 正常模式
data3_ranges = [(0, 10), (90, 100), (200, 210),(360, 370),(450, 460)]  # 内圈故障
data4_ranges = [(0, 10), (90, 100), (200, 210),(360, 370),(450, 460)]  # 内圈故障
data5_ranges = [(0, 10), (90, 100), (200, 210),(306, 316),(400, 410)]  # 外圈故障

# 加载数据 - 只取通道3
f1_data1 = load_data("data1", data1_ranges)
f1_data2 = load_data("data2", data2_ranges)
f1_data3 = load_data("data3", data3_ranges)
f1_data4 = load_data("data4", data4_ranges)
f1_data5 = load_data("data5", data5_ranges)

# 合并数据并创建标签
all_data = np.concatenate([f1_data1, f1_data2, f1_data3, f1_data4, f1_data5])
labels = np.concatenate([
    np.zeros(100),  # 前60个为正常样本 (30×2)
    np.ones(100),  # 中间60个为内圈故障 (30×2)
    np.full(50, 2)  # 最后30个为外圈故障
])

print("原始数据形状:", all_data.shape)  # 应为 (250, 20480)

# 参数设置
WINDOW_SIZE = 2048  # 窗口长度
OVERLAP_RATIO = 0  # 重叠率
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP_RATIO))  # 步长


# 数据切片函数 - 处理一维信号
def slice_data(data, labels):
    sliced_data = []
    sliced_labels = []

    # 遍历每个样本
    for i in range(data.shape[0]):
        sample = data[i]  # 形状为 (20480,) 的一维数组
        label = labels[i]

        # 计算可以切分的窗口数量
        num_windows = (len(sample) - WINDOW_SIZE) // STEP_SIZE + 1

        # 对每个样本进行切片
        for j in range(num_windows):
            start_idx = j * STEP_SIZE
            end_idx = start_idx + WINDOW_SIZE

            # 提取当前窗口
            window = sample[start_idx:end_idx]  # 形状 (2048,)
            sliced_data.append(window)
            sliced_labels.append(label)

    return np.array(sliced_data), np.array(sliced_labels)


# 执行数据切片
X, y = slice_data(all_data, labels)
print(f"切片后数据形状: {X.shape}, 标签形状: {y.shape}")

# 数据集划分 (7:2:1)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 再将临时集划分为验证集和测试集 (2:1)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=1 / 3, stratify=y_temp, random_state=42
)

print("\n数据集划分结果:")
print(f"训练集: {X_train.shape} 样本, 标签分布: {np.bincount(y_train.astype(int))}")
print(f"验证集: {X_val.shape} 样本, 标签分布: {np.bincount(y_val.astype(int))}")
print(f"测试集: {X_test.shape} 样本, 标签分布: {np.bincount(y_test.astype(int))}")

# 保存数据集
np.savez_compressed('bearing_dataset_channel3.npz',
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    X_test=X_test, y_test=y_test)

print("\n单通道数据集已保存")