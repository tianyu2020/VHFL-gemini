import torch.nn as nn


class cifar_cnn_3conv(nn.Module):
    """CNN."""

    def __init__(self, input_channels, output_channels):
        """CNN Builder."""
        super(cifar_cnn_3conv, self).__init__()

        self.conv_layer = nn.Sequential(

            # Conv Layer block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.05),

            # Conv Layer block 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.fc_layer = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        """Perform forward."""

        # conv layers
        x = self.conv_layer(x)

        # flatten
        x = x.view(x.size(0), -1)

        # fc layer
        x = self.fc_layer(x)

        return x
    
'''
是一个共享特征提取器模型，没有全连接层或输出层。
它仅包含一系列卷积层和池化层，用于提取图像的特征。
通常，这样的模型被用作多任务学习中的共享层，用于提取数据的共享特征。
'''
class cifar_cnn_3conv_shared(nn.Module):
    def __init__(self, input_channels):
        super(cifar_cnn_3conv_shared, self).__init__()
        self.conv_layer = nn.Sequential(

            # Conv Layer block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.05),

            # Conv Layer block 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        """Perform forward."""

        # conv layers
        x = self.conv_layer(x)

        # flatten
        x = x.view(x.size(0), -1)
        return x

    def feature_out_dim(self):
        return 4096

# nn.Module用于构建神经网络模型，所有的自定义神经网络模型都应该继承该类。
# nn.Module提供了许多功能，包括：
# 模型参数的管理：可以跟踪所有模型参数如权重和偏置，并提供了很多方法管理和访问这些参数
# 前向传播的定义：通过重写forward方法，可以定义模型的前向传播逻辑，即输入数据在模型中的流动方式
# 模型组件的管理：允许将不同的模型组件组合在一起，形成一个完整的神经网络模型，组件可以是层、激活函数、损失函数等
# 模型的状态管理：提供了一些方法，如train()和eval()，用于设置模型的训练或评估状态，以及state_dict()和load_state_dict()用于保存和加载模型状态
class cifar_cnn_3conv_specific(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(cifar_cnn_3conv_specific, self).__init__()
        # 定义一个包含多个层的序列模型，用于构建全连接神经网络
        # nn.Dropout(p=0.1)：添加一个dropout层，防止过拟合；p是要被丢弃的神经元的概率，即有10%的概率会将神经元的输出值设置为0
        # nn.Linear(4096, 1024)：第一个线性全连接层，输入大小为 4096，输出大小为 1024，将维度为4096的向量映射到输出维度为1024的向量
        # nn.ReLU(inplace=True)：使用 ReLU 激活函数
        # nn.Linear(1024, 512)：第二个全连接层，输入大小为 1024，输出大小为 512
        # nn.Linear(512, 10)：第三个全连接层，输入大小为 512，输出大小为 10，即最终的类别数目
        self.fc_layer = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        # 将输入数据x传递给全连接层序列模型进行前向传播
        x = self.fc_layer(x)
        return x