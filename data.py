import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

# 固定图像大小
FIXED_SIZE = (224, 224)

# 图像 transform
image_transform = transforms.Compose([
    transforms.Resize(FIXED_SIZE),
    transforms.ToTensor()
])

# mask transform，注意：使用 NEAREST 防止类别值插值
mask_transform = transforms.Compose([
    transforms.Resize(FIXED_SIZE, interpolation=Image.NEAREST),
    transforms.PILToTensor()  # 仍是整数类别，不变成 float
])


class MyDataset(Dataset):
    def __init__(self, path):
        self.path = path
        self.name = os.listdir(os.path.join(path, 'DUTS-TR-Mask'))
        self.label_map = {0: 0, 38: 1, 75: 2}

    def __len__(self):
        return len(self.name)

    def __getitem__(self, index):
        segment_name = self.name[index]  # e.g., xx.png
        segment_path = os.path.join(self.path, 'DUTS-TR-Mask', segment_name)
        image_path = os.path.join(self.path, 'DUTS-TR-Image', segment_name)

        # 打开图像
        segment_image = Image.open(segment_path).convert('L')  # 单通道类别图
        image = Image.open(image_path).convert('RGB')

        # 转换
        image = image_transform(image)
        segment_image = mask_transform(segment_image).squeeze(0).long()  # 去掉通道维度

        mapped_mask = torch.zeros_like(segment_image)
        for k, v in self.label_map.items():
            mapped_mask[segment_image == k] = v

        return image, mapped_mask


# 测试用例
if __name__ == '__main__':
    from torch.nn.functional import one_hot

    data = MyDataset('data')
    print(data[0][0].shape)  # 图像 tensor: [3, 512, 512]
    print(data[0][1].shape)  # mask tensor: [512, 512]

    # 可选：转换为 one-hot 格式 (如多类别)
    out = one_hot(data[0][1], num_classes=3)  # 假设有3类（包括背景）
    print(out.shape)  # [512, 512, 3]
