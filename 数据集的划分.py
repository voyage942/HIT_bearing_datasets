import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt

# 创建保存目录
output_dir = Path("progressed_data")
output_dir.mkdir(parents=True, exist_ok=True)

# 加载原始NPZ文件
data = np.load('bearing_dataset_channel3.npz')
files = data.files
print("NPZ文件包含的数组:", files)

# 提取并保存所有数组
for file_name in files:
    # 提取数据
    array_data = data[file_name]

    # 保存为独立的NPY文件
    save_path = output_dir / f"{file_name}.npy"
    np.save(save_path, array_data)

    # 打印信息
    print(f"已保存: {save_path} | 形状: {array_data.shape} | 数据类型: {array_data.dtype}")

