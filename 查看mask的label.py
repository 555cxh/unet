from PIL import Image
import numpy as np

mask_path = r'D:\shixi\ningbo\gonye\mask2\070.png'
mask = Image.open(mask_path).convert('L')  # 单通道灰度图
mask_np = np.array(mask)

unique_labels = np.unique(mask_np)
print("mask中存在的类别标签有：", unique_labels)
print("类别数量：", len(unique_labels))
