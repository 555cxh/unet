import os
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

import tqdm
from torch import nn, optim
import torch
from torch.utils.data import DataLoader
from data import *
from net import *
from torchvision.utils import save_image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
weight_path = 'params/unet-tuzhi0804.pth'
data_path = r'data'
save_path = 'train_image'
os.makedirs(save_path, exist_ok=True)
if __name__ == '__main__':
    num_classes = 3  # +1是背景也为一类
    data_loader = DataLoader(MyDataset(data_path), batch_size=6, shuffle=True)
    net = UNet(num_classes).to(device)
    if os.path.exists(weight_path):
        net.load_state_dict(torch.load(weight_path))
        print('successful load weight！')
    else:
        print('not successful load weight')

    opt = optim.Adam(net.parameters())
    loss_fun = nn.CrossEntropyLoss()

    epoch = 1
    while epoch < 200:
        for i, (image, segment_image) in enumerate(tqdm.tqdm(data_loader)):
            image, segment_image = image.to(device), segment_image.to(device)
            out_image = net(image)
            train_loss = loss_fun(out_image, segment_image.long())
            opt.zero_grad()
            train_loss.backward()
            opt.step()

            if i % 1 == 0:
                print(f'{epoch}-{i}-train_loss===>>{train_loss.item()}')

            _image = image[0]
            _segment_image = torch.unsqueeze(segment_image[0], 0).float() / num_classes
            _out_image = torch.argmax(out_image[0], dim=0).unsqueeze(0).float() / num_classes

            img = torch.cat([_segment_image, _out_image], dim=0)  # 2xHxW
            save_image(img, f'{save_path}/{epoch}_{i}.png')

        if epoch % 5 == 0:
            torch.save(net.state_dict(), weight_path)
            print('save successfully!')
        epoch += 1
