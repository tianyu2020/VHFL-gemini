import os

results_file_path = os.path.join(os.path.dirname(__file__), 'results')
client_and_edge_file_path = results_file_path + '/edge8_Random3.csv'
round_accu_file_path = results_file_path + '/accu_edge8_Random3.csv'

conclusion_file_path = results_file_path + '/edge8_conclusion.csv'

#client_and_edge_file_path = results_file_path + '/C1200_e8RB40_all_iid_cifar_20240514_RCS_5_einter5.csv'
#round_accu_file_path = results_file_path + '/accu_C1200_e84B40_all_iid_cifar_20240514_RCS_5_einter5.csv'

#conclusion_file_path = results_file_path + '/C1200_e8RB40_conclusion_all_iid_cifar_20240514.csv'



pretrain_file_path = os.path.join(os.path.dirname(__file__), 'pretrain_model')
pretrain_model_file_path = pretrain_file_path + '/pretrained_cifar10_model.pth'