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


#data_split_mode =  'iid_esize'
#data_split_mode = 'iid_nesize'
data_split_mode = 'niid_esize'
#niid_para = 'one_class'
niid_para = 'two_class'
#niid_para = 'five_class'

#data_split_mode = 'niid_nesize'

dataset = 'mnist'
model_name = 'MnistModelCNN'

rou = 10**5
total_data_train = 60000
total_data_test = 10000
beta_1 = 1.0
beta_2 = 0.1


#dataset = 'cifar10'
#model_name = 'Cifar10ModelCNN'
#rou = 10**7
#total_data_train = 50000
#total_data_test = 10000

num_vehicle_group = 200
edgeiid = 'iid'
# edgeiid = 'niid'

num_edge_max = 16
num_edge = 5
edge_spacing = 200
dist_y = 5

num_vehicle = 2000
velocity = 20
velocity_generator_mode = 'equal' 
# velocity_generator_mode = 'Gaussi'

lambda_vehicle = 1.0

cloud_intervals = 5
edge_intervals = 5

batch_size = 20
step_size = 0.01
decay_rate = 0.995 
weight_decay = 0

convergence_threshold = 0.001 
edge_aggregate_method = 'use_last_edge_model'
# edge_aggregate_method = 'use_Neighbor_edge_model'
# edge_aggregate_method = 'use_hybrid_model'

momentum = 0

cs_method = 'AutoFL'
bandwidth_num = 20

target_acc = 0.95
