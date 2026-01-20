import numpy as np
import torch
import pywt
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("numpy版本:", np.__version__)
print("PyTorch版本:", torch.__version__)
print("PyWavelets版本:", pywt.__version__)
print("GPU是否可用:", torch.cuda.is_available())