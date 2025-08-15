# import os
# import cv2
# import numpy as np
# import torch
# from net import *
# from utils import *
# from data import *
# from PIL import Image
#
# # =====================
# # 配置路径和模型
# # =====================
# weights = 'params/unet-tuzhi0804.pth'
# input_dir = r"D:\shuoshi\lunwen1_data\pytorch-UNet-master\test"
# output_dir = r"D:\shuoshi\lunwen1_data\pytorch-UNet-master\result_0804"
#
# # =====================
# # 加载模型
# # =====================
# num_classes = 3  # 根据你训练时的类别数来设定
# net = UNet(num_classes).cuda()
#
# if os.path.exists(weights):
#     net.load_state_dict(torch.load(weights))
#     print('✅ Model loaded successfully.')
# else:
#     raise FileNotFoundError(f"❌ Model weights not found at {weights}")
#
# net.eval()
#
#
# # =====================
# # 上色函数（自动支持任意类别数）
# # =====================
# def apply_colormap(mask):
#     num_classes = mask.max() + 1
#     np.random.seed(42)
#     colormap = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
#     return colormap[mask]
#
#
# # =====================
# # 开始推理每一张图像
# # =====================
# import torch.nn.functional as F
#
# for root, dirs, files in os.walk(input_dir):
#     for file in files:
#         if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
#             input_path = os.path.join(root, file)
#             relative_path = os.path.relpath(input_path, input_dir)
#             output_path = os.path.join(output_dir, relative_path)
#             os.makedirs(os.path.dirname(output_path), exist_ok=True)
#
#             # 读取原始图像和大小
#             img = keep_image_size_open_rgb(input_path)
#             orig_w, orig_h = img.size  # PIL Image的size是(width, height)
#
#             # 预处理并送入网络
#             img_data = image_transform(img).unsqueeze(0).cuda()  # [1, 3, H, W]
#
#             with torch.no_grad():
#                 out = net(img_data)  # [1, num_classes, fixed_H, fixed_W]
#                 # 上采样到原始尺寸
#                 out_upsampled = F.interpolate(out, size=(orig_h, orig_w), mode='nearest')  # 最近邻插值
#                 pred = torch.argmax(out_upsampled, dim=1).squeeze().cpu().numpy()  # [H, W]
#
#             # 应用颜色映射
#             pred_color = apply_colormap(pred)  # [H, W, 3]
#
#             # 保存彩色预测图，转换RGB->BGR
#             cv2.imwrite(output_path, cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR))
#
# print("✅ 所有图像推理完成！")

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from net import UNet
from utils import keep_image_size_open_rgb
from torchvision import transforms
from PIL import Image

# ========== 配置路径和模型 ==========
weights = 'params/unet-tuzhi0730.pth'
input_dir = r"D:\shuoshi\lunwen1_data\pytorch-UNet-master\test"
output_dir = r"D:\shuoshi\lunwen1_data\pytorch-UNet-master\result_0730"
os.makedirs(output_dir, exist_ok=True)

# ========== 加载模型 ==========
num_classes = 3  # 类别数（含背景）
net = UNet(num_classes).cuda()
if os.path.exists(weights):
    net.load_state_dict(torch.load(weights))
    print('✅ Model loaded successfully.')
else:
    raise FileNotFoundError(f"❌ Model weights not found at {weights}")
net.eval()

# ========== 边缘像素值检测 + 膨胀扩张函数 ==========
def expand_mask_until_uniform(mask, max_iters=10):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for i in range(max_iters):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        need_expand = False

        for cnt in contours:
            for point in cnt:
                x, y = point[0]
                neighborhood = mask[max(0, y-1):y+2, max(0, x-1):x+2]
                if neighborhood.size == 0:
                    continue
                if not (np.all(neighborhood == 0) or np.all(neighborhood == 1)):
                    need_expand = True
                    break
            if need_expand:
                break

        if not need_expand:
            break
        else:
            mask = cv2.dilate(mask, kernel, iterations=1)
    return mask

# ===== 多边形拟合函数，返回更平滑的mask =====
def smooth_mask_with_polygon(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    smooth_mask = np.zeros_like(mask)
    for cnt in contours:
        epsilon = 0.01 * cv2.arcLength(cnt, True)  # 这个值可调节
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        cv2.fillPoly(smooth_mask, [approx], 1)
    return smooth_mask

# ========== 图像预处理 ==========
FIXED_SIZE = (224, 224)
image_transform = transforms.Compose([
    transforms.Resize(FIXED_SIZE),
    transforms.ToTensor()
])

# ========== 推理处理单张或多张图像 ==========
def process_image(input_path):
    img_name = os.path.splitext(os.path.basename(input_path))[0]

    # 读取图像
    img = keep_image_size_open_rgb(input_path)
    orig_w, orig_h = img.size

    # 预处理
    img_data = image_transform(img).unsqueeze(0).cuda()

    # 推理
    with torch.no_grad():
        out = net(img_data)
        out_upsampled = F.interpolate(out, size=(orig_h, orig_w), mode='nearest')
        pred = torch.argmax(out_upsampled, dim=1).squeeze().cpu().numpy()

    original = np.array(img)

    for cls_id, color in zip([1, 2], [(255, 0, 0), (0, 255, 0)]):  # 类别1红色，类别2绿色
        mask = (pred == cls_id).astype(np.uint8)
        if mask.sum() == 0:
            print(f"⚠️ {input_path} 中未检测到类别 {cls_id}")
            continue

        # 膨胀扩张保证边缘邻域像素值统一
        mask_refined = expand_mask_until_uniform(mask)

        # 多边形拟合平滑边缘
        mask_smooth = smooth_mask_with_polygon(mask_refined)

        # 生成彩色mask
        mask_color = np.stack([
            mask_smooth * color[0],
            mask_smooth * color[1],
            mask_smooth * color[2]
        ], axis=-1).astype(np.uint8)

        # 叠加原图
        overlay = cv2.addWeighted(original, 0.7, mask_color, 0.3, 0)

        # 保存路径
        save_name = f"{img_name}_class{cls_id}_overlay.png"
        save_path = os.path.join(output_dir, save_name)

        cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"✅ Saved: {save_path}")

# ========== 主逻辑 ==========
if os.path.isfile(input_dir):
    process_image(input_dir)
elif os.path.isdir(input_dir):
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                input_path = os.path.join(root, file)
                process_image(input_path)
else:
    print("❌ 输入路径既不是文件也不是文件夹，请检查！")

print("🎉 所有图像推理并保存完成。")
