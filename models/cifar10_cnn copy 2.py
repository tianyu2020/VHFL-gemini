import torch
import torch.nn as nn
import torch.nn.functional as F

class cifar10_CNN(nn.Module):
    def __init__(self):
        super(cifar10_CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=15, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=15, out_channels=28, kernel_size=5)
        self.fc1 = nn.Linear(28 * 5 * 5, 300)
        self.fc2 = nn.Linear(300, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 28 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    # 7199296 bit