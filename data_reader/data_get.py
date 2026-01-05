import os
#from struct import *
#from data_reader.config import *

import torchvision.transforms as transforms
from torchvision import datasets

def get_mnist(dataset_file_path, model_name):  
    """
    输入：数据集文件夹地址
    输出: train是图像和标签对元组组成的训练集对象
    """    
    # 将数据转换为张量格式，并归一化
    transform=transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize((0.1307,), (0.3081,)),
                        ])
    train = datasets.MNIST(os.path.join(dataset_file_path, 'mnist'), train = True,
                            download = True, transform = transform)
    test =  datasets.MNIST(os.path.join(dataset_file_path, 'mnist'), train = False,
                            download = True, transform = transform)    
    
    return train, test
    
def get_fashion_mnist(dataset_file_path):  
    """
    输入：数据集文件夹地址
    输出: train是图像和标签对元组组成的训练集对象
    """    
    # 将数据转换为张量格式，并归一化
    transform=transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Normalize((0.5,), (0.5,)),
                        ])
    train = datasets.FashionMNIST(os.path.join(dataset_file_path, 'fashion-mnist'), train = True,
                            download = True, transform = transform)
    test =  datasets.FashionMNIST(os.path.join(dataset_file_path, 'fashion-mnist'), train = False,
                            download = True, transform = transform)    
    
    return train, test

def get_cifar10(dataset_file_path, model_name):
    if model_name == 'cnn_complex':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    elif model_name == 'resnet18':
        transform_train = transforms.Compose([
                        transforms.RandomCrop(32, padding = 4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    elif model_name == 'Cifar10ModelCNN':
        transform_train = transforms.Compose([
                        transforms.RandomCrop(32, padding = 4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    else:
        raise ValueError("this nn for cifar10 not implemented")    
    
    train = datasets.CIFAR10(os.path.join(dataset_file_path, 'cifar10'), train = True,
                        download = True, transform = transform_train)
    test = datasets.CIFAR10(os.path.join(dataset_file_path,'cifar10'), train = False,
                        download = True, transform = transform_test)  

    return train, test  


def get_dataset(dataset, dataset_file_path, model_name):
    if dataset == 'mnist':
        # train_image：大小为60000*宽*高的数组
        # train_label：60000个元素大小为10的向量
        train_image_label, test_image_label = get_mnist(dataset_file_path, model_name)

    elif dataset == 'fashion-mnist':
        train_image_label, test_image_label = get_fashion_mnist(dataset_file_path)

    elif dataset == 'cifar10':
        train_image_label, test_image_label = get_cifar10(dataset_file_path, model_name)
    
    else:
        raise Exception('Unknown dataset name.')
    
    return train_image_label, test_image_label

