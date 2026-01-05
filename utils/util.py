import numpy as np
import math
from data_reader.common_config import *
import random

# 将标签映射到0-9
def get_index_from_one_hot_label(label):
    # len(label) = 10
    for i in range(0, len(label)):
        if label[i] == 1:
            # 找到标签对应的十进制数字
            return [i]

# 将标签对应的数字转换为一维数组对应序号的1，如1对应[0,1,0,0,0,0,0,0,0,0]
def get_one_hot_from_label_index(label, number_of_labels=10):
    # 十个元素组成的数组
    # 将标签对应的数字转换为一维数组对应序号的1，如1对应[0,1,0,0,0,0,0,0,0,0]
    one_hot = np.zeros(number_of_labels)
    one_hot[label] = 1
    return one_hot