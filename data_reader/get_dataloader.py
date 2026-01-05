import torch
from data_reader.data_get import get_dataset
from data_reader.data_split import DatasetSplit
from torch.utils.data import DataLoader

def get_dataloaders(config):
    dataset = config.data.dataset
    is_cuda = config.is_cuda
    cuda_seed = config.cuda_seed
    batch_size = config.hfl.batch_size
    dataset_file_path = config.paths.data
    model_name = config.model.model_name

    if dataset in ['mnist', 'fashion-mnist', 'cifar10']:
        train_image_label, test_image_label = get_dataset(dataset, dataset_file_path, model_name)
    else:
        raise ValueError("This dataset is not implemented yet")
    
    if is_cuda:
        torch.cuda.manual_seed(cuda_seed)
    # 提高运行效率：当使用 GPU 时，使用 pin_memory 并增大 num_workers 以并行加载数据
    if is_cuda:
        # 在 Windows 上 spawn 成本较高，默认将 num_workers 设为 0 以避免子进程重复导入 heavy 库。
        # 在 Linux 或明确需要时可适当增大 num_workers。
        try:
            import os, multiprocessing
            cpu_count = multiprocessing.cpu_count()
        except Exception:
            cpu_count = 4
        if os.name == 'nt':
            num_workers = 0
        else:
            # 合理选择 worker 数：不超过 CPU 核心数的一半，至少 2
            num_workers = max(2, min(8, cpu_count // 2))
        kwargs = {'num_workers': num_workers, 'pin_memory': True}
    else:
        kwargs = {'num_workers': 0, 'pin_memory': False}

    # 每个客户端的数据加载器
    
    train_loaders = DatasetSplit(config).split_data(train_image_label, kwargs) # 为客户端分配数据集, 每个单元是batch大小的图像数据集+标签
    cloud_test_loader = DataLoader(test_image_label, batch_size = batch_size,
                                shuffle = False, **kwargs)    
    print('-----------------get_dataloaders is completed--------------')
    return train_loaders, cloud_test_loader