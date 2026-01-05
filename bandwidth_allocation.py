import numpy as np
from scipy.optimize import minimize
import math

class Average_allocation:
    def __init__(self, t_cmp, t_comm):
        self.t_cmp = t_cmp # 10个候选客户端的计算时间 
        self.t_comm = t_comm

    def allocation(self):
        t = [0]* 10
        for i in range(10):
            t[i] = self.t_cmp[i] + self.t_comm[i]
        t_global = max(t)
        B_best = [2]*10
        return B_best,t_global

class Coarse_grained_Alocation:
    def __init__(self, P, s, d, t_cmp, t_comm):
        self.trandmit_Pdm = P # 候选客户端的发射功率，单位dBm，不一定是10个
        self.shadow_fading = s # 候选客户端的阴影衰落
        self.distance = d # 候选客户端与参数服务器的距离
        self.compute_time = t_cmp # 候选客户端的计算时间
        self.comm_time = t_comm

    def allocation(self):
        B_initial_guess = [1]*10 # 初始猜测值
        def objective_function(B):
            # 化简后的通信时间计算公式
            max_t = max([(430698 * 32 / (10**3 * B[i] * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[i] - self.shadow_fading[i]) + 18.87) * (math.pow(self.distance[i],-3.76))) / (B[i] * 180))) + self.compute_time[i]) for i in range(len(B))])
            return max_t
        
        # 约束条件
        constraints = [{'type': 'eq', 'fun': lambda B: sum(B) - 20}]
        # 定义变量边界
        bounds = [(1, None)]* 10 # 下界为1，无上界
        # 使用非线性优化求解
        result = minimize(objective_function, B_initial_guess, constraints=constraints, bounds=bounds, method='SLSQP')
        
        def tatal_time(B):
            t_t = [(430698 * 32 / (10**3 * B[i] * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[i] - self.shadow_fading[i]) + 18.87) * (math.pow(self.distance[i],-3.76))) / (B[i] * 180))) + self.compute_time[i]) for i in range(len(B))]
            max_value, max_index = max((v, i) for i, v in enumerate(t_t))
            min_value, min_index = min((v, i) for i, v in enumerate(t_t))
            return t_t,max_value,max_index,min_value,min_index
        
        def modified_allocation(Original_B):
            inte_B = [round(x) for x in Original_B]             
            for i in range(len(inte_B)):
                if inte_B[i] == 0:
                    inte_B[i] += 1 # 防止带宽分配为0
            t_t,max_v,max_i,min_v,min_i = tatal_time(inte_B) 
            

            # 第一次修正：保证RB总数等于20
            for k in range(10):
                t_t,max_v,max_i,min_v,min_i = tatal_time(inte_B) 
                if sum(inte_B) < 20:
                    inte_B[max_i] +=  1                

                elif sum(inte_B) > 20:
                    if inte_B[min_i] > 1:
                        inte_B[min_i] -= 1
                    else:
                        max_B = max(inte_B)
                        max_B_index = inte_B.index(max_B)
                        inte_B[max_B_index] -= 1
                if sum(inte_B) == 20:
                    break
            
            # 第二次修正：保证客户端最大用时最小
            t_t,max_v,max_i,min_v,min_i = tatal_time(inte_B)             
            best_max = max_v # 记录最优的用时最大值
            best_B = inte_B[:] # 记录最优的B

            allocation_class_aver = Average_allocation(self.compute_time, self.comm_time)
            B_aver,t_aver = allocation_class_aver.allocation()
            if best_max > t_aver:
                best_B = B_aver
                best_max = t_aver            
            for i in range(100):
                
                update_B = best_B[:]
                t_t1,max_v1,max_i1,min_v1,min_i1 = tatal_time(update_B)
                print(f"========={i}+ 1=========",update_B,max_v1)
                # 方式1：将用时最短的客户端的1个RB分给用时最长的客户端
                if update_B[min_i1] > 1:
                    
                    update_B[min_i1] -= 1
                    update_B[max_i1] += 1
                    t_t2,max_v2,max_i2,min_v2,min_i2 = tatal_time(update_B) # 计算修正后的B对应的最大值最小值
                    # 判断方式1是否有效
                    if max_v2 < best_max:
                        best_max = max_v2
                        best_B = update_B[:] # 更新最优B
                        print(f"========={i}+ 2=========",best_B,best_max)
                        continue
                    else:
                        # 方式1无效，复原
                        update_B[min_i1] += 1
                        update_B[max_i1] -= 1
                        # 方式2
                        tmp_index = update_B.index(max(update_B)) # 找到RB资源最多的客户端序号
                        update_B[tmp_index] -= 1 
                        update_B[max_i1] += 1           
                        t_t3,max_v3,max_i3,min_v3,min_i3 = tatal_time(update_B) # 计算修正后的B和对应的最大值最小值
                        if max_v3 < best_max:
                            best_max = max_v3
                            best_B = update_B
                            print(f"========={i}+ 3=========",best_B,best_max)
                        else:
                            break                        


                # 无法使用方式1
                # 方式2：将RB资源最多的客户端的一个RB划分给用时最多的客户端
                else: 
                    tmp_index = best_B.index(max(update_B)) # 找到RB资源最多的客户端序号
                    update_B[tmp_index] -= 1 
                    update_B[max_i1] += 1           
                    t_t3,max_v3,max_i3,min_v3,min_i3 = tatal_time(update_B) # 计算修正后的B和对应的最大值最小值
                    if max_v3 < best_max:
                        best_max = max_v3
                        best_B = update_B
                        print(f"========={i}+ 3=========",best_B,best_max)
                    else:
                        break
            return best_B,best_max    
            
        if result.success:
            B = result.x            
            B_best,t_global = modified_allocation(B)
                
        return B_best,t_global    

class TDMA_grained_Alocation:
    def __init__(self, P, s, d, t_cmp):
        self.trandmit_Pdm = P # 10个候选客户端的发射功率，单位dBm
        self.shadow_fading = s # 10个候选客户端的阴影衰落
        self.distance = d # 10个候选客户端与参数服务器的距离
        self.compute_time = t_cmp # 10个候选客户端的计算时间    
        self.B = 20

    def allocation(self):
        # 被选的客户端的原始序号在该类中不再被使用，该类中10个客户端重新从0-9排序
        t_cmp_AO = np.argsort(self.compute_time) # 计算时间升序的被选的客户端序号
        sorted_list = sorted(self.compute_time) # 将被选择的客户端时间按升序排列
        t_SU = sorted_list[0] # t_cmp_AO[0]客户端开始上传的时刻
        time_comm = []
        # client_index:用于对应客户端信息，如发射功率
        for i, client_index in enumerate(t_cmp_AO[:-1]):
            # 计算被选择的客户端的通信时间
            t_comm = 430698 * 32 / (10**3 * self.B * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[client_index] - self.shadow_fading[client_index]) + 18.87) * (math.pow(self.distance[client_index],-3.76))) / (self.B * 180)))
            time_comm.append(t_comm)
            # 当客户端通信时间较长，下一个客户端需要等待一段时间再上传
            if (t_SU + t_comm) > sorted_list[i+1]:
                t_SU = t_SU + t_comm
            # 当客户端通信时间较短，下一个客户端完成本地训练后立刻上传
            else:
                t_SU = sorted_list[i+1]
        client_index = t_cmp_AO[-1]
        t_comm = 430698 * 32 / (10**3 * self.B * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[client_index] - self.shadow_fading[client_index]) + 18.87) * (math.pow(self.distance[client_index],-3.76))) / (self.B * 180)))
        time_comm.append(t_comm)
        total_t = t_SU + t_comm
        print(sorted_list)
        print(time_comm)
        B_best = [20]*10
        return B_best,total_t            


class Fine_grained_Alocation:
    def __init__(self, P, s, d, t_cmp, t_comm):
        self.trandmit_Pdm = P # 10个候选客户端的发射功率，单位dBm
        self.shadow_fading = s # 10个候选客户端的阴影衰落
        self.distance = d # 10个候选客户端与参数服务器的距离
        self.t_cmp = t_cmp # 10个候选客户端的计算时间    
        self.t_comm = t_comm
        self.pre_B = 2

    def allocation(self):
        t = [0]* 10
        for i in range(10):
            t[i] = self.t_cmp[i] + self.t_comm[i]
        max_t = max(t)
        max_t_index = t.index(max_t) # 计算和通信时间和最大的客户端临时序号
        max_t_cmp = max(self.t_cmp)
        max_t_cmp_index = (self.t_cmp).index(max_t_cmp) # 计算时间最大的客户端临时序号
        B_best = [2]* 10

        if max_t_index == max_t_cmp_index:
            add_B = 0 # 统计能够在用时最大的客户端开始通信前其他客户端释放的RB数量
            for i in range(10):
                if t[i] <= max_t_cmp:
                    add_B += 1
            if add_B > 0:
                available_RB = self.pre_B * (1+add_B)
                self.t_comm[max_t_index] = 430698 * 32 / (10**3 * available_RB * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[i] - self.shadow_fading[i]) + 18.87) * (math.pow(self.distance[i],-3.76))) / (available_RB * 180)))     
                t[max_t_index] =  self.t_cmp[max_t_index] + self.t_comm[max_t_index] # 获取释放的资源后的用时，可能不是客户端中用时最大的
                total_t = max(t)
                B_best[max_t_index] = available_RB
            else:
                allocation_class_tmp = Coarse_grained_Alocation(self.trandmit_Pdm, self.shadow_fading, self.distance, self.t_cmp, self.t_comm)
                B_best, total_t = allocation_class_tmp.allocation()  
                # 判断将释放的资源全部留给计算最慢的客户端，是否客户端的用时仍最大，如果是，就全部留给该客户端
        
        # 用时最大的客户端是通信时间长导致的
        else:       
            add_RB = 0
            for i in range(10):
                # 统计客户端max_t_index能够获取的资源数量
                if t[i] <= self.t_cmp[max_t_index]:
                    add_RB += 1
            if add_RB > 0:
                available_RB = self.pre_B * (1+ add_RB)
                self.t_comm[max_t_index] = 430698 * 32 / (10**3 * available_RB * 180 * np.log2(1 + (10**(0.1 * (self.trandmit_Pdm[i] - self.shadow_fading[i]) + 18.87) * (math.pow(self.distance[i],-3.76))) / (available_RB * 180)))
                t[max_t_index] =  self.t_cmp[max_t_index] + self.t_comm[max_t_index] # 获取释放的资源后的用时，可能不是客户端中用时最大的
                total_t = max(t)
                B_best[max_t_index] = available_RB
            else:
                allocation_class_tmp = Coarse_grained_Alocation(self.trandmit_Pdm, self.shadow_fading, self.distance, self.t_cmp, self.t_comm)
                B_best, total_t = allocation_class_tmp.allocation()  
        
        
        return B_best, total_t        

class Joint_Alocation:
    def __init__(self, P, s, d, t_cmp, t_comm):
        self.trandmit_Pdm = P # 10个候选客户端的发射功率，单位dBm
        self.shadow_fading = s # 10个候选客户端的阴影衰落
        self.distance = d # 10个候选客户端与参数服务器的距离
        self.t_cmp = t_cmp # 10个候选客户端的计算时间    
        self.t_comm = t_comm
        self.pre_B = 2

    def allocation(self):
        class_BA_1 = Average_allocation(self.t_cmp, self.t_comm)
        B_best_average, totl_t_average = class_BA_1.allocation()      
        print(f"Average_allocation :{totl_t_average}, {B_best_average}")   

        class_BA_2 = Coarse_grained_Alocation(self.trandmit_Pdm,self.shadow_fading,self.distance,self.t_cmp, self.t_comm)
        B_best_Coarse, totl_t_Coarse = class_BA_2.allocation()
        print(f"Coarse_grained_Alocation :{totl_t_Coarse},{B_best_Coarse}")

        #class_BA_3 = TDMA_grained_Alocation(self.trandmit_Pdm,self.shadow_fading,self.distance,self.t_cmp)
        #B_best_TDMA, totl_t_TDMA = class_BA_3.allocation()
        #print(f"TDMA_grained_Alocation :{totl_t_TDMA},{B_best_TDMA}")
        class_BA_4 = Fine_grained_Alocation(self.trandmit_Pdm,self.shadow_fading,self.distance,self.t_cmp,self.t_comm)
        B_best_Fine, totl_t_Fine = class_BA_4.allocation()
        print(f"Fine_grained_Alocation:{totl_t_Fine},{B_best_Fine}")
        
        t_group = [totl_t_average, totl_t_Coarse, totl_t_Fine]
        B_best_group = [B_best_average,B_best_Coarse, B_best_Fine]
        t_min = min(t_group)
        B_best = B_best_group[t_group.index(t_min)]
        total_t = t_min
        if t_group.index(t_min) == 0:
            RA_Algo = 'Average'
        elif t_group.index(t_min) == 1:
            RA_Algo = 'Coarse-grained'  
        #elif t_group.index(t_min) == 2:
            #RA_Algo = 'TDMA'  
        elif t_group.index(t_min) == 2:
            RA_Algo = 'Fine-grained'  
            
        return B_best,total_t,RA_Algo