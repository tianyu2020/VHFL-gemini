import torch.nn as nn
import torch.optim as optim

from models.cifar_cnn_3conv_layer import cifar_cnn_3conv
from models.cifar_resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from models.mnist_cnn import mnist_lenet, mnist_CNN
from models.mnist_logistic import LogisticRegression
from models.cifar10_cnn import cifar10_CNN
from models.fashion_mnist_cnn import fashion_mnist_CNN
from data_reader.common_config import *

class Model(object):
    def __init__(self, shared_layers, specific_layers, learning_rate, lr_decay, lr_decay_epoch, momentum, weight_decay):
        self.shared_layers = shared_layers
        self.specific_layers = specific_layers
        self.learning_rate = learning_rate
        self.lr_decay = lr_decay
        self.lr_decay_epoch = lr_decay_epoch
        self.momentum = momentum
        self.weight_decay = weight_decay

        param_dict = [{"params": self.shared_layers.parameters()}]
        if self.specific_layers:
            param_dict += [{"params": self.specific_layers.parameters()}]
        self.optimizer = optim.SGD(params = param_dict,
                                  lr = step_size,
                                  momentum = momentum,
                                  weight_decay=weight_decay)
        self.optimizer_state_dict = self.optimizer.state_dict() # 优化器的状态字典，保存当前优化器的状态
        self.criterion = nn.CrossEntropyLoss() # 损失函数，使用交叉熵损失
    
    def exp_lr_sheduler(self, epoch):
        if  (epoch + 1) % self.lr_decay_epoch:
            return None
        for param_group in self.optimizer.param_groups:
            # print(f'epoch{epoch}')
            param_group['lr'] *= self.lr_decay
            return None        

    def step_lr_scheduler(self, epoch):
        if epoch < 150:
            for param_group in self.optimizer.param_groups:
                # print(f'epoch{epoch}')
                param_group['lr'] = 0.1
        elif epoch >= 150 and epoch < 250:
            for param_group in self.optimizer.param_groups:
                # print(f'epoch{epoch}')
                param_group['lr'] = 0.01
        elif epoch >= 250:
            for param_group in self.optimizer.param_groups:
                # print(f'epoch{epoch}')
                param_group['lr'] = 0.001

    def print_current_lr(self):
        for param_group in self.optimizer.param_groups:
            print(param_group['lr'])

    def optimize_model(self, input_batch, label_batch):
        self.shared_layers.train(True) # shared_layers本身没有train方法，但是可以委托给模型内部的train方法，从而将模型设置为训练模式
        if self.specific_layers:
            self.specific_layers.train(True)
        if self.specific_layers:
            output_batch = self.specific_layers(self.shared_layers(input_batch))
        else:
            output_batch = self.shared_layers(input_batch) # 将输入input_batch通过共享层进行前向传播，得到的输出至存储在output_batch中
        self.optimizer.zero_grad()
        batch_loss = self.criterion(output_batch, label_batch) # 使用损失函数criterion计算输出和标签之间的损失
        batch_loss.backward() # 使用反向传播计算损失函数关于模型参数的梯度
        self.optimizer.step() # 使用优化器更新模型参数，以减少损失函数的值
        
        return batch_loss

    def test_model(self, input_batch):
        self.shared_layers.train(False)
        with torch.no_grad():
            if self.specific_layers:
                output_batch = self.specific_layers(self.shared_layers(input_batch))
            else:
                output_batch = self.shared_layers(input_batch)
        self.shared_layers.train(True)
        return output_batch
    
    def update_model(self, new_shared_layers):
        self.shared_layers.load_state_dict(new_shared_layers)



def initialize_model(dataset, model_name, device):

    # print(f'The model of the {cid}-th vehicle is being initialized')
           
    if dataset == 'mnist':
        if model_name == 'lenet':
            shared_layers = mnist_lenet(input_channels=1, output_channels=10)
            print(' -----------model_name is lenet---------------------')
            specific_layers = None
        elif model_name == 'logistic':
            shared_layers = LogisticRegression(input_dim=1, output_dim=10)
            specific_layers = None
        elif model_name == 'MnistModelCNN':
            shared_layers = mnist_CNN()
            specific_layers = None
        else:
            raise ValueError('Model not implemented for MNIST')
        
    elif dataset == 'fashion-mnist':    
        if model_name == 'FashionMnistModelCNN':
            shared_layers = fashion_mnist_CNN()
            specific_layers = None
        else:
            raise ValueError('Model not implemented for fashion-mnist')

    elif dataset == 'cifar10':
        if model_name == 'cnn_complex':
            shared_layers = cifar_cnn_3conv(input_channels=3, output_channels=10)
            specific_layers = None
        elif model_name == 'resnet18':
            shared_layers = ResNet18()
            specific_layers = None
        elif model_name == 'Cifar10ModelCNN':
            shared_layers = cifar10_CNN()
            specific_layers = None
        else:
            raise ValueError('Model not implemented for CIFAR-10')    
    else:
        raise ValueError('The dataset is not implemented for mtl yet')
    
    if is_cuda:
        shared_layers = shared_layers.cuda(device)
    
    model = Model(shared_layers = shared_layers,
                      specific_layers = specific_layers,
                      learning_rate= step_size,
                      lr_decay= decay_rate,
                      lr_decay_epoch= 1,
                      momentum= momentum,
                      weight_decay = weight_decay)
    return model

# 初始化全局网络模型
def initialize_global_nn(dataset, model_name):
    if dataset == 'mnist':
        if model_name == 'lenet':
            global_nn = mnist_lenet(input_channels=1, output_channels=10)
        elif model_name == 'logistic':
            global_nn = LogisticRegression(input_dim=1, output_dim=10)
        elif model_name == 'MnistModelCNN':
            global_nn = mnist_CNN()
        else: raise ValueError(f"Model{model_name} not implemented for mnist")
    elif dataset == 'fashion-mnist':
        if model_name == 'FashionMnistModelCNN':
            global_nn = fashion_mnist_CNN()
        else: 
            raise ValueError(f"Model{model_name} not implemented for fashion-mnist")
    elif dataset == 'cifar10':
        if model_name == 'cnn_complex':
            global_nn = cifar_cnn_3conv(input_channels=3, output_channels=10)
        elif model_name == 'resnet18':
            global_nn = ResNet18()
        elif model_name == 'Cifar10ModelCNN':
            global_nn = cifar10_CNN()
        else: 
            raise ValueError(f"Model{model_name} not implemented for cifar")
    else: 
        raise ValueError(f"Dataset {dataset} Not implemented")
    return global_nn

def fast_all_clients_test(v_test_loader, global_nn, device):
    correct_all = 0.0
    total_all = 0.0
    with torch.no_grad():
        for data in v_test_loader:
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = global_nn(inputs)
            _, predicts = torch.max(outputs, 1)
            total_all += labels.size(0)
            correct_all += (predicts == labels).sum().item()
    return correct_all, total_all