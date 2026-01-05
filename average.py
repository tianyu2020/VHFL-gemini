import copy
import torch
from torch import nn

def average_weight(w, s_num):
    #copy the first client's weights
    total_sample_num = sum(s_num) # 所有客户端的样本总数
    temp_sample_num = s_num[0] # 获取第一个客户端的样本数量，用于后续计算每个客户端的权重比例
    # 使用 per-tensor clone 替代 deepcopy，避免拷贝 Python 层结构的高开销
    w_avg = {k: v.clone().float() for k, v in w[0].items()}
    for k in list(w_avg.keys()):  # the nn layer loop
        for i in range(1, len(w)):
            w_avg[k] += torch.mul(w[i][k].float(), s_num[i] / temp_sample_num)
        w_avg[k] = torch.mul(w_avg[k], temp_sample_num / total_sample_num)
    return w_avg

def average_weights(w, s_num):
    # 计算所有客户端的样本总数
    total_sample_num = sum(s_num)
    client_num = len(s_num)
   
    # 复制第一个客户端的权重，作为初始的平均权重
    #print(w[0])
    # 使用 per-tensor clone 替代 deepcopy
    w_avg = {k: v.clone().float() for k, v in w[0].items()}

    # 对模型参数进行加权平均
    for k in list(w_avg.keys()):
        weighted_sum = torch.zeros_like(w_avg[k]).float()
        for i in range(len(w)):
            weight = float(s_num[i]) / float(total_sample_num)
            weighted_sum += torch.mul(w[i][k].float(), weight)
        w_avg[k] = weighted_sum
        

    
    return w_avg