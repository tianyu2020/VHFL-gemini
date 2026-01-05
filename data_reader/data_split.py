import numpy as np
from data_reader.data_get import get_dataset
# from data_reader.config import *

from torch.utils.data import DataLoader, Dataset

class DatasetExtract(Dataset):
    # 自定义提取数据样本

    def __init__(self, dataset, idxs):
        super(DatasetExtract, self).__init__()
        self.dataset = dataset # 数据集
        self.idxs = idxs # 数据集索引
        

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, target = self.dataset[self.idxs[item]] # 获取数据集中指定索引的图像和标签
        return image, target

class DatasetSplit:
    def __init__(self, config):
        # data
        self.data_split_mode = config.data.data_split_mode
        self.niid_para = config.data.niid_para
        self.beta = config.data.niid_nesize_beta
        self.num_vehicle = config.mobility.total_num_vehicle
        self.num_vehicle_group = config.mobility.num_vehicle_group
        
        self.batch = config.hfl.batch_size
        self.cs_method = config.css.cs_method

    """
    功能：为车辆客户端分配数据集
    选项：
        data_split_mode = 'iid_esize': 独立同分布，数据量相同
        data_split_mode = 'iid_nesize': 独立同分布，数据量不同
        data_split_mode = 'niid_esize'：非独立同分布，数据量相同
            niid_para = 'one_class': 每个客户端只有1种类
            niid_para = 'two_class': 每个客户端只有2种类
            niid_para = 'five_class':每个客户端只有5种类
        data_split_mode = 'niid_nesize': 非独立同分布，数据量不同
            beta_1 = 1.0: 所有客户端的总数据量分配参数
            beta_2 = 0.1: 客户端标签偏斜参数    
    """
    def split_data(self, train_image_label, kwargs):
        data_split_mode = self.data_split_mode
        if data_split_mode == 'iid_esize':
            data_loaders = self.iid_esize_split(train_image_label, kwargs)
        elif data_split_mode == 'iid_nesize':
            data_loaders = self.iid_nesize_split(train_image_label, kwargs)
        elif data_split_mode == 'niid_esize':
            data_loaders = self.niid_esize_split(train_image_label, kwargs)
        elif data_split_mode == 'niid_nesize':
            data_loaders = self.niid_nesize_split(train_image_label, kwargs)
        else:
            raise ValueError('Data Distribution mode is not implemented.')
        return data_loaders        

    def gen_ran_sum(self, _sum, num_users):
        # 基于迪利克雷分布的客户端数据量分配
        # 迪利克雷参数为1
        # 用基础值的作用是防止客户端的数量太少

        base = 100*np.ones(num_users, dtype=np.int32) # 每个用户的基础数据量
        _sum = _sum - 100*num_users # 减去基础值后的总数量
        p = np.random.dirichlet(np.ones(num_users), size=1) # 使用迪利克雷分布生成随机概率向量
        # np.ones(num_users)：创建一个长度为 num_users 的数组，其中所有元素均为 1。这个数组用作迪利克雷分布的参数，表示每个类别的初始权重。
        # p.random.dirichlet()：根据参数生成迪利克雷分布的样本。参数包括迪利克雷分布的参数，即权重数组。
        # size=1：指定生成的样本数量为 1。即生成一个迪利克雷分布样本。
        # 生成的是元素为数组的数组
        print(p.sum())
        p = p[0] # 提取数组
        data_size_users = np.random.multinomial(_sum, p, size=1)[0] # 使用多项式分布生成随机数量列表
        data_size_users = data_size_users + base # 加上基础值得到每个用户的数据量
        print(data_size_users.sum())
        return data_size_users

    def iid_esize_split(self, train_image_label, kwargs):
        """
        split the dataset to users
        Return:
            dict of the data_loaders
        """
        cs_method = self.cs_method
        num_vehicle_group = self.num_vehicle_group
        num_vehicle = self.num_vehicle
        
        sum_samples = len(train_image_label)
        
        if num_vehicle % num_vehicle_group != 0:
            raise ValueError(f"cs_method {cs_method} does not exist")
        
        num_samples_per_client = int(sum_samples / num_vehicle_group)
        # change from dict to list
        data_loaders = [0] * num_vehicle # 数据加载器列表
        np.random.seed(41)
        num_split = int(num_vehicle / num_vehicle_group)
        for j in range(num_split):
            dict_users, all_idxs = {}, [l for l in range(len(train_image_label))] # 用户索引字典
            for i in range(num_vehicle_group):
                # 从所有索引中随机选择样本
                dict_users[i] = np.random.choice(all_idxs, num_samples_per_client, replace = False)
                all_idxs = list(set(all_idxs) - set(dict_users[i])) # 更新剩余索引列表
                # 加载数据
                # 车辆的序号
                k = j * num_vehicle_group + i
                data_loaders[k] = DataLoader(DatasetExtract(train_image_label, dict_users[i]),
                                            batch_size = self.batch,
                                            shuffle = True, **kwargs)

        return data_loaders

    def iid_nesize_split(self, train_image_label, kwargs):
       
        num_vehicle_group = self.num_vehicle_group
        num_vehicle = self.num_vehicle

        num_split = int(num_vehicle / num_vehicle_group)
        data_loaders = [0] * num_vehicle
        for jdx in range(num_split):
            sum_samples = len(train_image_label)
            # 生成一个随机的样本数量分布
            num_samples_per_client = self.gen_ran_sum(sum_samples, num_vehicle)
            # change from dict to list
            data_loaders = [0] * num_vehicle
            dict_users, all_idxs = {}, [i for i in range(len(train_image_label))]
            for (i, num_samples_client) in enumerate(num_samples_per_client):
                k = jdx * num_vehicle_group + i
                dict_users[i] = np.random.choice(all_idxs, num_samples_client, replace = False)
                all_idxs = list(set(all_idxs) - set(dict_users[i]))
                data_loaders[k] = DataLoader(DatasetExtract(train_image_label, dict_users[i]),
                                            batch_size = self.batch,
                                            shuffle = True, **kwargs)

        return data_loaders

    def niid_esize_split(self, train_image_label, kwargs):
        cs_method = self.cs_method
        num_vehicle_group = self.num_vehicle_group
        num_vehicle = self.num_vehicle

        if num_vehicle % num_vehicle_group != 0:
            raise ValueError(f"cs_method {cs_method} does not exist")
        niid_para = self.niid_para
        data_loaders = [0] * num_vehicle
        num_split = int(num_vehicle / num_vehicle_group)
        if niid_para == 'one_class':
            classes_per_client = 1 # 最大种类数
        elif niid_para == 'two_class':
            classes_per_client = 2
        elif niid_para == 'five_class':
            classes_per_client = 5
        else:
            raise ValueError('niid_para is wrong.')
        
        np.random.seed(41)
        for jdx in range(num_split):
            num_shards = classes_per_client * num_vehicle_group # 总样本块数量
            # print(f'num_shards: {num_shards}')
            num_imgs = int(len(train_image_label) / num_shards) # 每个样本块中的样本数量
            idx_shard = [i for i in range(num_shards)] # 样本块索引列表
            dict_users = {i: np.array([]) for i in range(num_vehicle_group)} # 存储每个客户端样本索引的字典     
            idxs = np.arange(num_shards * num_imgs) # 所有样本的索引数组

            labels = train_image_label.targets

            # 根据标签值对样本索引和标签进行排序    
            idxs_labels = np.vstack((idxs, labels)) # 将两个一维数组按垂直方向堆叠形成一个二维数组
            idxs_labels = idxs_labels[:, idxs_labels[1,:].argsort()] # 将数据按照标签大小排序
            idxs = idxs_labels[0,:]  # 获取样本索引数组
            idxs = idxs.astype(int) # 转换为整数类型

            for i in range(num_vehicle_group):
                # 分配样本块给每个客户端
                k = jdx * num_vehicle_group + i
                rand_set = set(np.random.choice(idx_shard, classes_per_client, replace= False))
                # 更新剩余样本块索引
                idx_shard = list(set(idx_shard) - rand_set)
                # 将选定的类中的样本索引添加到相应客户端的字典中
                for rand in rand_set:
                    dict_users[i] = np.concatenate((dict_users[i], idxs[rand * num_imgs: (rand + 1) * num_imgs]), axis=0)
                    dict_users[i] = dict_users[i].astype(int)

                data_loaders[k] = DataLoader(DatasetExtract(train_image_label, dict_users[i]),
                                            batch_size = self.batch,
                                            shuffle = True, **kwargs)        

        return data_loaders
        

    def niid_nesize_split(self, train_image_label, kwargs):
        cs_method = self.cs_method
        num_vehicle_group = self.num_vehicle_group
        num_vehicle = self.num_vehicle
        if num_vehicle % num_vehicle_group != 0:
            raise ValueError(f"cs_method {cs_method} does not exist")
    
        # change from dict to list
        data_loaders = [0] * num_vehicle # 数据加载器列表
        each_label_nums = [0] * num_vehicle # 数据标签对应数目

        num_split = int(num_vehicle / num_vehicle_group)    
        labels = train_image_label.targets
        min_label = min(labels) # mnist:0
        max_label = max(labels) # mnist:9
        num_labels = max_label - min_label + 1 # mnist:10 

        for jdx in range(num_split):        
            label_based_indices =[] # 按标签种类给数据的序号分组
            for k in range(num_labels):
                indices = [i for i, label in enumerate(labels) if label == k]
                label_based_indices.append(indices)   
            print("--------------------------------------------")
            print("size of each label: ", end=' ')
            for i in range(num_labels):
                print(len(label_based_indices[i]), end=' ')
            print("\n")

            # 所有客户端将要使用的总数据集获取，保证每种标签的数量是基于dirichlet随机生成的
            base = 200 * np.ones(num_labels, dtype=np.int32) # 每个标签的基础数据量
            sum_samples = len(train_image_label)
            sum_samples = sum_samples - 200*num_labels # 减去基础值后的总数量
            seed_num = 41
            rng1 = np.random
            rng1.seed(seed_num)    
            beta_1 = 1
            p = rng1.dirichlet(np.repeat(beta_1, num_labels)) # 使用迪利克雷分布生成随机概率向量 
            print(f"p-----------------{p}")
            print(f"dirichlet para p.sum() = {p.sum()}")

            # multinomial生成的值都是整数
            each_label_size = rng1.multinomial(sum_samples, p, size=1)[0] # 使用多项式分布生成随机数量列表
            # 位置：先加基础值再与总量对比
            each_label_size = each_label_size + base # 加上基础值得到每个用户的数据量
            for i in range(num_labels):
                if each_label_size[i] > len(label_based_indices[i]):
                    each_label_size[i] = len(label_based_indices[i])
            
            print(f"total data size of all clients = {each_label_size.sum()}")
            print(f"each_label_size of all clients:{each_label_size}")

            labels = train_image_label.targets
            min_size = 0
            while min_size < self.batch:
                idx_batch = [[] for _ in range(num_vehicle_group)] # 存储每个客户端的数据在原始数据中的序号
                proportions_all_labels = [[] for _ in range(num_labels)] # 10是标签数量
                label_of_clients = [[] for _ in range(num_labels)] # 10标签数量    
                
                for k in range(num_labels):
                    idx_label_k = label_based_indices[k]  # 标签k所有数据的原始数据集序列号
                    proportions = rng1.dirichlet(np.repeat(self.beta, num_vehicle_group))
                    # print(proportions)     
                    proportions_all_labels[k] = proportions.tolist()   
                    # .astype(int)向下取整
                    label_of_clients[k] = (np.cumsum(proportions) * each_label_size[k]).astype(int) # 每个标签分配给客户端的数据量的分割点
                    label_of_clients[k][num_vehicle_group-1] = each_label_size[k] # 纠正
                    print(f'each_label_size[{k}]= {each_label_size[k]}')
                    split_point = label_of_clients[k][:-1]
                    # concatenate 拼接数组
                    # label_of_clients没有任何错误
                    label_of_clients[k] = np.concatenate(([label_of_clients[k][0]],np.diff(label_of_clients[k]))).tolist()             
                    # split_point = (np.cumsum(proportions) * each_label_size[k]).astype(int)[:-1]-1 # 最后一个客户端的数据量是剩余的不用分配，因此去掉最后一个元素
                    # split_point = (np.cumsum(proportions) * each_label_size[k]).astype(int)[:-1]
                    if split_point[0] < 0:
                        split_point[0] = 0
                    # print(f'split_point: {split_point}')
                    
                    idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_label_k[0:(each_label_size[k])], split_point))]
                    for i in range(num_vehicle_group):
                        print(f'idx_batch size of client {i}: {len(idx_batch[i])}')
                min_size = min([len(idx_j) for idx_j in idx_batch]) 
                print(f"min_size:{min_size}")

            net_dataidx_map = [[] for i in range(num_vehicle_group)]
            print('net_dataidx_map ========== ')
            sum_data_size = 0
            for j in range(num_vehicle_group):
                rng1.shuffle(idx_batch[j]) # 将序列打乱
                net_dataidx_map[j] = idx_batch[j]
                print(len(net_dataidx_map[j]))
                sum_data_size += len(net_dataidx_map[j])
            print(f'sum  = {sum_data_size}')
            print(f"size for each client of each label: {label_of_clients}") # 代表每个标签分给每个客户端的数目,行对应label，列对应客户端
            label_type = [0]*num_vehicle_group #每个客户端的标签种类数
            each_label_size_of_each_client= [[0]*num_labels for _ in range(num_vehicle_group)]# 每个客户端中每种标签的数目

            for k in range(num_labels):
                for j in range(num_vehicle_group):
                    if label_of_clients[k][j] > 0:
                        label_type[j] += 1  
                    each_label_size_of_each_client[j][k] += label_of_clients[k][j]
            
            data_sizes = []
            for j in range(num_vehicle_group):
                data_sizes.append(sum(each_label_size_of_each_client[j]))

            print(f'data_sizes :{data_sizes}')    
            print(f'sum(data_sizes) = {sum(data_sizes)}')
            print(f"type of label for each client:{label_type}") 
            print(f"size of each label for each client: {each_label_size_of_each_client}")

            for i in range(num_vehicle_group):
                k = jdx * num_vehicle_group + i
                print(f'i = {i}')
                print(f'k = {k}')
                data_loaders[k] = DataLoader(DatasetExtract(train_image_label, net_dataidx_map[i]),
                                            batch_size = self.batch,
                                            shuffle = True, **kwargs)     
                each_label_nums[k] = each_label_size_of_each_client[i]   

        return data_loaders






