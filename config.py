from collections import namedtuple
import json
import torch

class Config(object):
    """Parameter Configuration"""

    def __init__(self, config):

        self.paths = ""
        # 加载配置文件
        with open(config, 'r') as config:
            self.config = json.load(config)
        # 提取配置
        self.extrate()

    def extrate(self):
        config = self.config
        # -- device --
        self.is_cuda = torch.cuda.is_available()
        self.cuda_seed = 1
        gpu = 0
        torch.manual_seed(self.cuda_seed)
        if self.is_cuda:
            torch.cuda.manual_seed(self.cuda_seed)
            cuda_to_use = torch.device(f'cuda:{gpu}')
        self.device = cuda_to_use if torch.cuda.is_available() else "cpu"
        
        # -- CloudServer
        self.cloudserver = config['cloudserver']

        # -- Data allocation --
        fields = ['dataset', 'data_split_mode', 'niid_para', 'niid_nesize_beta',
                   'total_data_train', 'total_data_test']
        defaults = ('mnist', 'niid_esize', 'five_class', 0.1, 
                    60000, 10000)
        params = [config['data'].get(field, defaults[i])
                   for i, field in enumerate(fields)]
        self.data = namedtuple('data', fields)(*params)

        # -- Model -- 
        fields = ['model_name', 'model_complexity', 'model_size']
        defaults = ('MnistModelCNN', 102412, 13492544) # 模型大小需要修改
        params = [config['model'].get(field, defaults[i])
                   for i, field in enumerate(fields)]
        self.model = namedtuple('model', fields)(*params)

        # -- Paths --
        fields = ['data', 'model', 'case_name',
                  'round_log']   
        defaults = ('./data_reader/datasets', './models', None,
                    './results/round_log.csv')
        params = [config['paths'].get(field, defaults[i])
                  for i, field in enumerate(fields)]
        self.paths = namedtuple('paths', fields)(*params)

        # -- Moblity --
        
        fields = ['average_speed', 'std_speed', 'average_lambda', 'max_num_edge', 'edge_spacing',
                  'speed_mode', 'total_num_vehicle', 'num_vehicle_group']
        if self.data.dataset == 'mnist' or self.data.dataset == 'fashion-mnist':
            defaults = (20, 3, 1, 4, 300, 
                        'Gaussi',1500, 300) 
        elif self.data.dataset == 'cifar10':
            defaults = (20, 3, 1, 4, 300, 
                        'Gaussi',2500, 250) 
             
        params = [config['mobility'].get(field, defaults[i])
                   for i, field in enumerate(fields)]
        self.mobility = namedtuple('mobility', fields)(*params)

        # -- HFL --
        fields = ['cloud_intervals', 'edge_intervals',
                  'batch_size', 'step_size', 'decay_rate',
                  'convergence_threshold', 'target_accuracy']
        defaults = (1, 1,
                20, 0.01, 0.995,
                0.01, 0.95) 
           
        params = [config['hfl'].get(field, defaults[i])
                   for i, field in enumerate(fields)]
        self.hfl = namedtuple('hfl', fields)(*params)

        # -- Client selection and Resource allocation --
        fields = ['cs_method', 'num_select_vehicle']
        defaults = ('Random', 4)
        params = [config['css'].get(field, defaults[i])
                   for i, field in enumerate(fields)]
        self.css = namedtuple('css', fields)(*params)
        self.total_num_RB = 20

        # -- DQN -- 
        fields = ['learning_rate', 'gamma', 'epsilon_initial', 
                  'epsilon_decay', 'epsilon_min', 'memory_size', 'batch_size', 'target_update',
                  'hidden_layers', 
                  'reward_fun', 'reward_xi', 
                  'rewards_log', 'saved_model', 'trained_model',
                  ]       
        defaults = (0.01, 0.95, 1.0,
                    0.95, 0.01, 16, 4, 8, 
                    [128,64], 
                    'target', 80, 
                    'output/dqn_oneline_rewards.csv',
                    'output/dqn_models/dqn_online_model',
                    "output/dqn_models/dqn_online.h5",
                    )        
        params = [config['dqn_online'].get(field, defaults[i])
                   for i, field in enumerate(fields)]       
        self.dqn = namedtuple('dqn_online', fields)(*params)


        self.algo_mode = "ppo"