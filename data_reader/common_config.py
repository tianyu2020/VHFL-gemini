import os
import torch

dataset_file_path = os.path.join(os.path.dirname(__file__), 'datasets')
data_allocation_file_path = os.path.join(os.path.dirname(__file__), 'data_allocation_result')
data_allocation_result_file_path = data_allocation_file_path + '/data_allocation_result_0318.py'

is_cuda = torch.cuda.is_available()
cuda_seed = 1
gpu = 0
torch.manual_seed(cuda_seed)
if is_cuda:
        torch.cuda.manual_seed(cuda_seed)
        cuda_to_use = torch.device(f'cuda:{gpu}')
device = cuda_to_use if torch.cuda.is_available() else "cpu"



#dist_y = 10
#max_num_edge = 16




#batch_size = 20
step_size = 0.01
decay_rate = 0.995 
weight_decay = 0
momentum = 0