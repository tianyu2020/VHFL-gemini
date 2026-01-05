import torch
import torch.nn as nn
import torch.nn.functional as F

class cifar10_CNN(nn.Module):
    def __init__(self):
        super(cifar10_CNN, self).__init__()
        # 定义卷积层
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 定义池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 定义全连接层
        self.fc1 = nn.Linear(64 * 8 * 8, 256)  # 由于两次池化，图像尺寸减半两次
        self.fc2 = nn.Linear(256, 10)  # 最终输出10类

    def forward(self, x):
        # 第一组卷积和池化
        x = self.pool(F.relu(self.conv1(x)))
        # 第二组卷积和池化
        x = self.pool(F.relu(self.conv2(x)))
        # 将张量展平
        x = x.view(-1, 64 * 8 * 8)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        # x 是模型的输出
        return x
