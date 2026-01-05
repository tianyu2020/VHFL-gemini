# manager.py
import numpy as np
import random
import gc
import copy
import math
import torch

from client import Vehicle
from edge import EdgeServer
from cloud import CloudServer
from bandwidth_allocation import *
from data_reader.get_dataloader import get_dataloaders
from models.initialize_model import initialize_global_nn, fast_all_clients_test

import numpy as np
from scipy.special import lambertw
from scipy.optimize import minimize_scalar


class JCDO_Optimizer:
    """
    JCDO 算法求解器
    参考文献: "Joint Compression and Deadline Optimization for Wireless Federated Learning"
    """
    def __init__(self, num_params, bit_width=32, bandwidth_hz=1e6, noise_psd_w_hz=1e-17):
        """
        :param num_params: 模型参数总数量 (S)
        :param bit_width: 每个参数的比特数 (例如 32)
        :param bandwidth_hz: 系统总带宽或子载波带宽 (Hz)
        :param noise_psd_w_hz: 噪声功率谱密度 N0 (W/Hz)
        """
        self.S = num_params
        # 论文中 b 是编码一个非零元素所需的比特数 (值 + 索引)
        # 假设索引需要 log2(S) bits，值需要 32 bits
        index_bits = np.ceil(np.log2(num_params)) if num_params > 0 else 32
        self.b = bit_width + index_bits 
        
        self.B = bandwidth_hz
        self.N0 =  10 ** ((-174.0 - 30) / 10.0)

    def _h_inverse(self, y):
        """
        计算 h(x) = x * 2^x 的反函数 h^{-1}(y)
        解析解: h^{-1}(y) = W(y * ln2) / ln2
        """
        if y <= 1e-12: return 0.0
        val = y * np.log(2)
        # Lambert W 函数的主分支
        w_val = np.real(lambertw(val))
        return w_val / np.log(2)

    def solve_s_given_t(self, T_d, clients_data):
        """
        子问题 1: 给定截止时间 T_d，优化稀疏率 s (论文中的 r)
        基于论文 Eq. (22)
        :param T_d: 截止时间
        :param clients_data: 包含物理层参数的列表 [{'t_comp':.., 'p_tx':.., 'channel_gain':..}, ...]
        :return: 最优稀疏率数组 s_list
        """
        s_list = []
        for client in clients_data:
            T_cmp = client['t_comp']   # 本地计算时间
            P_tx = client['p_tx']      # 发射功率 (Watts)
            sigma2 = client['channel_gain'] # 信道增益/路损 sigma^2 (非瞬时值)
            
            # 如果截止时间比计算时间还短，无法上传，s 设为极小值
            if T_d <= T_cmp + 1e-5:
                s_list.append(1e-5)
                continue

            # 计算 Eq. (22) 中的 h^{-1} 参数项: (P * sigma^2) / (B * N0 * ln2)
            # 注意：这里使用的是分配给该用户的带宽 client_bw
            client_B = client.get('bandwidth', self.B)
            
            arg_val = (P_tx * sigma2) / (client_B * self.N0 * np.log(2))
            h_inv = self._h_inverse(arg_val)

            # 计算 s* = [ B * (T_d - T_cmp) / (b * S) ] * h^{-1}(...)
            pre_factor = (client_B * (T_d - T_cmp)) / (self.b * self.S)
            
            s_opt = pre_factor * h_inv
            
            # 截断 s 到 [s_min, 1.0]
            s_opt = np.clip(s_opt, 1e-4, 1.0)
            s_list.append(s_opt)
            
        return np.array(s_list)

def _clip(x, lo, hi):
    return float(max(lo, min(hi, x)))


class SystemManager(object):
    def __init__(self, config):
        self.config = config

        # data
        self.dataset = self.config.data.dataset

        # -- Mobility --
        self.avg_speed = config.mobility.average_speed
        self.std_speed = config.mobility.std_speed
        self.avg_lambda = config.mobility.average_lambda
        self.max_num_edge = config.mobility.max_num_edge
        self.edge_spacing = config.mobility.edge_spacing
        self.speed_mode = config.mobility.speed_mode
        self.total_num_vehicle = config.mobility.total_num_vehicle
        self.num_vehicle_group = config.mobility.num_vehicle_group

        # -- HFL --
        self.cloud_intervals = config.hfl.cloud_intervals
        self.edge_intervals = config.hfl.edge_intervals
        self.batch = config.hfl.batch_size
        self.step_size = config.hfl.step_size
        self.decay_rate = config.hfl.decay_rate
        self.convergence_threshold = config.hfl.convergence_threshold
        self.target_accuracy = config.hfl.target_accuracy

        # -- resource --
        self.RB_bandwidth = 0  # 单个 RB 的带宽 (kHz)

        self.device = config.device

        # -- 边云传输(有线) --
        self.time_edge_cloud = round(self.config.model.model_size / 50000000, 3)
        self.energy_oneedge_cloud = round(10 * self.time_edge_cloud)

        self.episode_selected_total = 0
        self.episode_success_total = 0

        # baseline compression config（PPO会按 client.last_compress_ratio 覆盖）
        self.compression = {"method": "none", "params": {}}
        self.fixed_num_bits = 32
        

        # 边缘轮截止时间（PPO动作会改它）
        self.edge_round_deadline = float(getattr(config.hfl, "edge_round_deadline", 5.0))

        # PPO agent (runner 会挂载)
        self.ppo_agent = None
        self._ppo_cache = None
        self.last_ppo_reward = None
        self.last_fail_rate = None
        self.last_selected_cidxs = []
        self.ppo_traj = []

    # -------------------------------------------------
    # PPO: state/action/reward helpers
    # -------------------------------------------------
    def build_ppo_state(self,  idx_cloud_round, idx_edge_round, selected_cidxs, max_k,):
        """
        state: [t_comp_hat, t_comm_hat, speed] * max_k (padding zeros)
        同时计算：
        t_comp_max = max_i t_comp_i
        t_sum_max  = max_i (t_comp_i + t_comm_i_full)
        其中 t_comm_i_full 用 ratio=1.0（未压缩）估计上界，RB 用每车 allocated_RB。
        """
        RB_unit_kHz = self.RB_bandwidth

        try:
            model_para_bits = float(getattr(self, "model_para_size", self.config.model.model_size))
        except Exception:
            model_para_bits = float(self.config.model.model_size)

        feat = []
        t_comp_max = 0.0
        t_sum_max = 0.0
        
        cur_edge_round = idx_cloud_round * self.cloud_intervals + idx_edge_round
        train_stage = np.log1p(float(cur_edge_round))
        feat = [train_stage]

        for i in range(max_k):
            if i < len(selected_cidxs):
                cidx = selected_cidxs[i]
                client = self.clients[cidx]

                t_comp = float(getattr(client, "cmp_duration", 0.0))
                v = float(getattr(client, "velocity", 0.0))

                rate_rb = float(client.compute_uplink_rate_per_rb(RB_unit_kHz))
                rb_i = int(getattr(client, "allocated_RB", 1))
                rb_i = max(1, rb_i)
                total_rate = rate_rb * rb_i

                # ratio=1.0（未压缩）通信时间估计
                t_comm = float(model_para_bits / (total_rate + 1e-9))

                feat += [t_comp, t_comm, v]

                # ✅ 同步计算 T_min / T_max 所需的 max
                if t_comp > t_comp_max:
                    t_comp_max = t_comp
                if (t_comp + t_comm) > t_sum_max:
                    t_sum_max = (t_comp + t_comm)

            else:
                feat += [0.0, 0.0, 0.0]

        # 数值保护：保证 t_sum_max >= t_comp_max
        t_comp_max = float(max(1e-6, t_comp_max))
        t_sum_max = float(max(t_comp_max + 1e-6, t_sum_max))

        return np.array(feat, dtype=np.float32), t_comp_max, t_sum_max

    def decode_ppo_action(
        self,
        a_tanh,
        T_min=1.0,
        T_max=10.0,
    ):
        """
        a_tanh in [-1,1], shape (1+max_k,)
        return:
          T_dead in [T_min, T_max]
          sparsity list length=num_sel, each in [spars_min, spars_max]
        """
        a = np.asarray(a_tanh, dtype=np.float32).reshape(-1)
        

        T_dead = T_min + (T_max - T_min) * float(a[0])
        T_dead = _clip(T_dead, T_min, T_max)

     
        return T_dead


    # -------------------------------------------------
    # 系统初始化
    # -------------------------------------------------
    def hfl_system_init(self):
        # 1) 创建车辆
        self.clients = self.simulate_vehicles()
        print(f"system vehicle have been created")

        # 2) 初始化一个客户端模型，用于估计模型大小(bits)
        self.clients[0].init_model()
        pretrained_state_dict = self.clients[0].model.shared_layers.state_dict()
        model_para_bits = sum(p.numel() * p.element_size() * 8 for p in pretrained_state_dict.values())
        self.model_para_size = float(model_para_bits)
        param_num = self.model_para_size / 32 
        n0_w_hz = 10**(-17.4)
        self.jcdo_solver = JCDO_Optimizer(
            num_params=param_num,
            bit_width=32,
            bandwidth_hz=1e6, # 默认 1MHz，后面会动态更新
            noise_psd_w_hz=n0_w_hz 
        )
        # 删除临时模型，释放显存
        try:
            del self.clients[0].model
        except Exception:
            self.clients[0].model = None
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        if self.dataset == "mnist":
            self.convergence_threshold = 0.01
            self.RB_bandwidth = 180
        elif self.dataset == "fashion-mnist":
            self.convergence_threshold = 0.1
            self.RB_bandwidth = 180
        elif self.dataset == "cifar10":
            self.convergence_threshold = 0.1
            self.RB_bandwidth = 360

        # 3) 初始化边缘
        edges = []
        for eidx in range(self.max_num_edge):
            cidxs_connected = []
            for cidx in range(self.num_initial_vehicle):
                if self.clients[cidx].initial_eidx_connected == eidx:
                    cidxs_connected.append(cidx)
            try:
                cloned_state = {k: v.cpu().clone() for k, v in pretrained_state_dict.items()}
            except Exception:
                cloned_state = copy.deepcopy(pretrained_state_dict)
            edges.append(
                EdgeServer(
                    eidx=eidx,
                    cidxs_connected=cidxs_connected,
                    state_dict=cloned_state,
                )
            )
        self.edges = edges
        print("all edges have been initialized")

        # 4) 初始化云
        cloud = CloudServer(self.max_num_edge)
        cloud.refresh_cloudserver()
        cloud.cidxs_connected = list(range(self.num_initial_vehicle))
        self.cloud = cloud
        print("The cloud have been initialized")

        self.not_arrival_clients = list(range(self.num_initial_vehicle, self.total_num_vehicle))
        self.previous_loss = float("inf")
        self.prev_accuracy = 0.0

        self.global_nn = initialize_global_nn(Vehicle.config.data.dataset, Vehicle.config.model.model_name)
        if self.config.is_cuda:
            self.global_nn = self.global_nn.cuda(self.config.device)
        try:
            init_state = {k: v.cpu().clone() for k, v in self.global_nn.state_dict().items()}
        except Exception:
            init_state = copy.deepcopy(self.global_nn.state_dict())
        self.cloud.shared_state_dict = init_state

        print(f"system init have finished !")

    # -------------------------------------------------
    # 旧版 hfl_train（暂保留，可不用）
    # -------------------------------------------------
    def hfl_train(self, num_select_edge, num_select_vehicle):
        self.consecutive_small_changes = 0
        global_round_max = 500

        self.global_nn = initialize_global_nn(Vehicle.config.data.dataset, Vehicle.config.model.model_name)
        if self.config.is_cuda:
            self.global_nn = self.global_nn.cuda(self.config.device)

        for idx_cloud_round in range(global_round_max):
            if not self.cloud.cidxs_connected:
                break
            self.train_cloud_round(idx_cloud_round, num_select_edge, num_select_vehicle)
            if self.consecutive_small_changes >= 5 and self.now_round_accuracy >= self.target_accuracy:
                break

    # -------------------------------------------------
    # 云轮次
    # -------------------------------------------------
    def train_cloud_round(self, idx_cloud_round, num_select_edge, num_select_vehicle):
        self.cloud.refresh_cloudserver()
        self.cloud.update_cloud_round(idx_cloud_round)
        selected_edges = self.edges[0:num_select_edge]


        self.edge_round_deadlines = [] 
        self.edge_round_durations = []
        self.edge_round_energies = []
        self.total_succ_uploads = []
        self.avg_loss_drops = []
        self.rewards = []
        
        for idx_edge_round in range(self.cloud_intervals):
            edge_round_duration = self.train_edge_round(
                idx_cloud_round,
                idx_edge_round,
                num_select_edge,
                num_select_vehicle,
            )
            self.edge_round_deadlines.append(self.edge_round_deadline)
            self.edge_round_durations.append(edge_round_duration)
            self.edge_round_energies.append(self.edge_round_energy)
            self.total_succ_uploads.append(self.total_succ_upload)
            self.avg_loss_drops.append(self.avg_loss_drop)
            self.rewards.append(self.last_ppo_reward)
            self.cloud.cloud_round_duration += edge_round_duration
            
        

            # ✅ 新增：收集 PPO transition
            cache = getattr(self, "_ppo_cache", None)
            rew = getattr(self, "last_ppo_reward", None)
            if cache is not None and rew is not None:
                self.ppo_traj.append({
                    "state": cache["state"],
                    "act": cache["act"],
                    "logp": cache["logp"],
                    "val": cache["val"],
                    "reward": float(rew),
                    "done": 0.0,
                })

        # 边云有线传输
        self.cloud.cloud_round_duration += self.time_edge_cloud
        self.cloud.cloud_round_energy += (num_select_edge * self.energy_oneedge_cloud)
        self.cloud.system_time += self.time_edge_cloud
        self.cloud.system_energy += (num_select_edge * self.energy_oneedge_cloud)

        # 边->云上传
        for edge in selected_edges:
            edge.send_to_cloudserver(self.cloud)
        print("edge uploads the edge model")

        # 云聚合
        if sum(self.cloud.cumu_edge_sample_sizes) > 0:
            self.cloud.aggregate()
            print(f"cloud finishes the {idx_cloud_round}-th global aggregation")
            for eidx, edge in enumerate(selected_edges):
                self.cloud.global_loss += edge.edge_loss * self.cloud.cumu_edge_sample_sizes[eidx]
            self.cloud.global_loss = self.cloud.global_loss / sum(self.cloud.cumu_edge_sample_sizes)
            current_loss = self.cloud.global_loss
            loss_change = self.previous_loss - current_loss
            self.previous_loss = current_loss
        else:
            loss_change = 0.0

        if abs(loss_change) < self.convergence_threshold:
            self.consecutive_small_changes += 1
        else:
            self.consecutive_small_changes = 0

        # 云->边广播
        for edge in selected_edges:
            self.cloud.send_to_edge(edge)
        print("cloud broadcasts the global model to edges")

        # 测试准确率
        try:
            load_state = {k: v.clone() for k, v in self.cloud.shared_state_dict.items()}
        except Exception:
            load_state = copy.deepcopy(self.cloud.shared_state_dict)

        self.global_nn.load_state_dict(state_dict=load_state)
        self.global_nn.train(False)
        correct_all_v, total_all_v = fast_all_clients_test(self.test_loader, self.global_nn, self.device)
        self.now_round_accuracy = round(correct_all_v / total_all_v, 4)

    # -------------------------------------------------
    # 边缘轮次
    #   - PPO 决策：edge_round_deadline + 每车稀疏率
    #   - RB 分配：每个 edge 独立使用 total_RB_edge 分配给自己的车辆
    # -------------------------------------------------
    def train_edge_round(self, idx_cloud_round, idx_edge_round, num_select_edge, num_select_vehicle):
        selected_edges = self.edges[0:num_select_edge]

        # 模型大小（bits）
        try:
            model_para_bits = float(getattr(self, "model_para_size", None))
            if model_para_bits is None:
                raise ValueError
        except Exception:
            model_para_bits = float(self.config.model.model_size)

        self.cloud.update_edge_round(idx_edge_round)

        # 更新系统里所有 client 的随机参数
        for cidx in self.cloud.cidxs_connected:
            self.clients[cidx].update_client()

        # 刷新每个边缘
        for eidx, edge in enumerate(self.edges):
            edge.refresh_edgeserver()
            edge.update_cloud_round(idx_cloud_round)
            edge.update_edge_round(idx_edge_round)

        # -------------------------
        # 客户端选择（Random）
        # -------------------------
        if self.config.css.cs_method == "Random":
            cidxs_cloud_selected = []
            base_seed = int(getattr(self.config, "seed", 42))
            rng = np.random.default_rng(base_seed)

            for edge in selected_edges:
                if len(edge.cidxs_connected) > num_select_vehicle:
                    edge.cidxs_selected = list(rng.choice(edge.cidxs_connected, size=num_select_vehicle, replace=False))
                else:
                    edge.cidxs_selected = list(edge.cidxs_connected)

            for edge in selected_edges:
                cidxs_cloud_selected.extend(edge.cidxs_selected)
                self.episode_selected_total += len(edge.cidxs_selected)

            self.cloud.cidxs_selected = list(cidxs_cloud_selected)

        else:
            raise ValueError(f"cs_method {self.config.css.cs_method} does not exist")

        # =========================================================
        # ✅ RB 分配：每个 edge 独立分配 total_RB_edge 给自己的车辆
        # =========================================================
        total_RB_edge = int(getattr(self.config, "total_num_RB", 20))  # 每个RSU的总RB
        RB_unit_kHz = self.RB_bandwidth

        for edge in selected_edges:
            sel = list(getattr(edge, "cidxs_selected", []))
            if not sel:
                continue
            n_edge = len(sel)

            base = max(1, total_RB_edge // n_edge)
            RB_alloc = np.array([base] * n_edge, dtype=int)

            # 调整使 sum(RB_alloc)=total_RB_edge
            while RB_alloc.sum() > total_RB_edge:
                j = int(np.argmax(RB_alloc))
                if RB_alloc[j] > 1:
                    RB_alloc[j] -= 1
                else:
                    break
            while RB_alloc.sum() < total_RB_edge:
                j = int(np.argmin(RB_alloc))
                RB_alloc[j] += 1

            for i, cidx in enumerate(sel):
                client = self.clients[cidx]
                client.is_selected = 1
                client.num_selected += 1
                client.allocated_RB = int(RB_alloc[i])  # ✅ 本轮该车RB数量
                client.allo_Bandwidth = float(RB_unit_kHz * client.allocated_RB)  # kHz
                print(f"client {cidx} selected by edge {client.current_eidx_connected}, RB={client.allocated_RB}")

        # -------------------------
        # 广播上一轮的边缘模型
        # -------------------------
        for edge in selected_edges:
            for cidx in edge.cidxs_selected:
                client = self.clients[cidx]
                if client is None:
                    continue
                if getattr(client, "model", None) is None:
                    client.init_model()
                edge.send_to_client(client)
                client.sync_with_edgeserver()
        print("Broadcast the results of the last round of edge aggregation")

        # -------------------------
        # 本地训练
        # -------------------------
        for cidx in self.cloud.cidxs_selected:
            client = self.clients[cidx]
            num_iter = client.total_iter_num * self.edge_intervals
            client.local_loss = client.local_update(num_iter=num_iter, device=self.device)
            print(f"client {cidx} finished local training")

            client.cmp_duration, client.cmp_energy = client.function_comp_delay_and_energy()
            self.cloud.system_energy += client.cmp_energy

            # 训练后位置更新
            client.current_eidx_connected, client.is_on_road, client.is_on_train_road = client.update_position(
                client.cmp_duration, num_select_edge
            )
            client.finish_cmp_position = client.current_position
            client.finish_cmp_eidx_connected = client.current_eidx_connected
            client.dist_veh_RSU = client.update_dist_veh_RSU()

        jcdo_input_data = []
        
        # 映射 cidx 到列表索引，以便后续赋值
        ordered_cidxs = self.cloud.cidxs_selected
        for cidx in ordered_cidxs:
            client = self.clients[cidx]
            
            # 1. 本地计算时间 (确定性部分)
            t_cmp = float(client.cmp_duration)
            
            # 2. 发射功率 (转换为 Watts)
            p_tx_dbm = float(getattr(client, "transmit_power_dBm", 23.0))
            p_tx_w = 10 ** (p_tx_dbm / 10.0) * 0.001
            
            # 3. 大尺度信道增益 (Path Loss)
            # 论文使用的是统计平均信道质量 sigma^2，而非瞬时值 |h|^2
            # 计算距离 (km)
            dist = client.dist_veh_RSU if hasattr(client, 'dist_veh_RSU') else 0.1
            # 路径损耗模型: 128.1 + 37.6 log10(d)
            f_c = 3.5  # GHz
 
            pl_db = 32.4 + 20 * math.log10(f_c) + 31.9 * math.log10(dist)
            pl = 10 ** (-pl_db / 10.0) # sigma^2
            p_tx_w *= pl
            channel_gain_avg = 0.5
            # 4. 分配的带宽 (Hz)
            # RB_bandwidth 是 kHz -> * 1000 转 Hz
            bw_hz = client.allocated_RB * self.RB_bandwidth * 1000
            
            # 5. 数据量权重 (假设均匀分布 d_m/d)
            data_ratio = 1.0 / len(ordered_cidxs)
            
            jcdo_input_data.append({
                't_comp': t_cmp,
                'p_tx': p_tx_w,
                'channel_gain': channel_gain_avg,
                'bandwidth': bw_hz,
                'data_ratio': data_ratio,
                'alpha': 1.0 # 梯度范数参数，暂设为 1
            })
        

        # =========================================================
        # PPO 决策：T_dead + per-client sparsity（云层统一决策一组车辆）
        # =========================================================
        if self.ppo_agent is not None:
            max_k = int(getattr(self.config, "num_select_vehicle", num_select_vehicle)) * num_select_edge
            state, t_comp_max, t_sum_max = self.build_ppo_state(idx_cloud_round, idx_edge_round, self.cloud.cidxs_selected, max_k=max_k)

            a_tanh, logp, v = self.ppo_agent.select_action(state)

            T_dead = self.decode_ppo_action(
                a_tanh=a_tanh,
                T_min=t_comp_max,
                T_max=t_sum_max   
            )

            self.edge_round_deadline = float(T_dead)

            self._ppo_cache = dict(state=state, act=a_tanh, logp=logp, val=v)
        else:
            self._ppo_cache = None

        s_curr = self.jcdo_solver.solve_s_given_t(T_dead, jcdo_input_data)

        M = len(self.cloud.cidxs_selected)
        loss_factor_sum = 0.0   # 用于统计 ∑(1 - r_i)

        for i, cidx in enumerate(self.cloud.cidxs_selected):
            client = self.clients[cidx]

            r_i = float(s_curr[i])                     # keep ratio
            r_i = _clip(r_i, 0.01, 1.0)

            # --------- 统计平均 (1 - r_i) ----------
            loss_factor_sum += (1.0 - r_i)

            # --------- 应用到客户端 ---------
            client.last_compress_method = "topk"
            client.last_compress_cfg = {"ratio": r_i}

        # ===== 平均稀疏损失项 =====
        avg_sparse_loss = loss_factor_sum / max(1, M)

        # -------------------------
        # 上传（每车按 allocated_RB + last_compress_ratio 决定 bits/时间）
        # -------------------------
        for edge in selected_edges:
            sel_cidxs = list(getattr(edge, "cidxs_selected", []))
            if not sel_cidxs:
                continue

            sel_clients = [self.clients[cidx] for cidx in sel_cidxs]

            # 逐车上传
            for client in sel_clients:
                assigned_RB = int(getattr(client, "allocated_RB", 1))
                assigned_RB = max(1, assigned_RB)

                lam = float(getattr(client, "uplink_break_lambda", np.random.uniform(0.0, 0.15)))
                rate_rb = float(client.compute_uplink_rate_per_rb_real(RB_unit_kHz))

                T_dead = float(getattr(self, "edge_round_deadline", 5.0))
                t_safe = float(client.get_safe_uplink_time_after_compute())
                t_comp = float(getattr(client, "cmp_duration", 0.0))

                # 截止时间剩余窗口
                t_dead_win = max(0.0, float(T_dead) - t_comp)
                t_budget = min(t_safe, t_dead_win)

                #ratio_i = float(getattr(client, "last_compress_ratio", 1.0))
                ratio_i = client.last_compress_cfg.get("ratio", 1.0)
                index_bits = int(math.ceil(math.log2(model_para_bits/32)))
                eff_ratio = ratio_i * (1.0 + index_bits / 32.0)
                size_bits = float(model_para_bits) * eff_ratio
                

                # 初始化
                client.upload_duration = 0.0
                client.upload_energy = 0.0
                client.upload_finished = False
                client.partial_uploaded_ratio = 0.0
                client.actual_uploaded_bits = 0.0
                client.planned_uploaded_bits = size_bits
                client.fail_reason = "none"

                # 无资源或无时间
                if assigned_RB <= 0 or rate_rb <= 0.0 or t_budget <= 0.0:
                    client.fail_reason = "no_resource_or_no_time"
                    client.total_duration = float(t_comp)
                    continue

                total_rate = rate_rb * assigned_RB
                upload_time_full = float(size_bits / (total_rate + 1e-9))

                # ① 先看能否在预算时间内传完
                if upload_time_full > t_budget:
                    client.upload_duration = float(upload_time_full)
                    client.upload_finished = False
                    client.partial_uploaded_ratio = float(max(0.0, min(1.0, t_budget / (upload_time_full + 1e-12))))
                    client.fail_reason = "deadline_or_cover_limit"
                else:
                    # ② 能在预算内传完：再用 exp(-λ t_up) 判中断
                    if lam > 0.0:
                        p_survive = math.exp(-lam * upload_time_full)
                        u = np.random.rand()
                    else:
                        p_survive = 1.0
                        u = 0.0

                    if u > p_survive:
                        t_break = float(np.random.exponential(scale=1.0 / lam)) if lam > 0 else 0.0
                        t_break = min(t_break, upload_time_full)
                        client.upload_duration = float(upload_time_full)
                        client.upload_finished = False
                        client.partial_uploaded_ratio = float(max(0.0, min(1.0, t_break / (upload_time_full + 1e-12))))
                        client.fail_reason = "uplink_interruption"
                    else:
                        client.upload_duration = float(upload_time_full)
                        client.upload_finished = True
                        client.partial_uploaded_ratio = 1.0
                        client.fail_reason = "none"

                # 能耗 & 实际通信量按成功时间计算
                P_tx_W = 10 ** (float(getattr(client, "transmit_power_dBm", 23.0)) / 10.0) * 0.001
                client.upload_energy = client.upload_duration * P_tx_W
                self.cloud.system_energy += client.upload_energy

                client.actual_uploaded_bits = size_bits * float(client.partial_uploaded_ratio)
                client.total_duration = float(t_comp) + float(client.upload_duration)

                print(
                    f" client {client.id}, lam={lam:.3f}, keep_ratio={ratio_i:.3f}, eff_ratio={eff_ratio}, "
                    f"t_dead={T_dead:.4f}, t_use={upload_time_full + client.cmp_duration:.4f}, "
                    f"t_cmp={client.cmp_duration:.4f}, t_upload={client.upload_duration:.4f}, "
                    f"finished={client.upload_finished}, partial={client.partial_uploaded_ratio:.3f}, "
                    f"fail={client.fail_reason}"
                )

                # 上传期间车辆移动
                client.current_eidx_connected, client.is_on_road, client.is_on_train_road = client.update_position(
                    client.upload_duration, num_select_edge
                )
                client.finish_upload_position = client.current_position
                client.finish_upload_eidx_connected = client.current_eidx_connected

                # 聚合条件
                if client.is_on_road == 1 and client.is_on_train_road == 1 and client.upload_finished:
                    client.is_aggregate = 1
                    self.episode_success_total += 1

                    tmp_edge = self.edges[client.finish_upload_eidx_connected]
                    client.send_to_edgeserver(tmp_edge)
                    tmp_edge.cidxs_aggregate.append(client.id)
                    tmp_edge.sample_aggregate.append(client.data_size_local)
                    self.cloud.cidxs_aggregate.append(client.id)

        # 本轮边缘时间：按截止时间计
        try:
            edge_round_duration = float(getattr(self, "edge_round_deadline", 5.0))
        except Exception:
            edge_round_duration = 0.0

        self.cloud.system_time += edge_round_duration

        # -------------------------
        # 边缘聚合 + 指标统计
        # -------------------------
        self.edge_succ_cnt = {}       # per-edge 成功上传车辆数
        self.edge_loss_drop = {}      # per-edge 相邻轮次 loss 减少量（prev - curr）
        self.avg_loss_drop = 0.0      # selected_edges 的平均 loss 减少量
        self.total_succ_upload = 0    # selected_edges 的总成功上传车辆数

        loss_drop_list = []
        self.edge_round_energy = 0.0
        for edge in selected_edges:
            # ---------- 1) 聚合并计算本轮 edge_loss ----------
            # 先记录 prev（若不存在，默认 None）
            prev_loss = getattr(edge, "prev_edge_loss", None)

            if edge.sample_aggregate:
                edge.aggregate()
                edge.all_trainsample_num = sum(edge.sample_aggregate)

                edge.edge_loss = 0.0
                for i, cidx in enumerate(edge.cidxs_aggregate):
                    edge.edge_loss += self.clients[cidx].local_loss * edge.sample_aggregate[i]
                edge.edge_loss /= max(1e-12, edge.all_trainsample_num)
            else:
                edge.all_trainsample_num = 0
                edge.edge_loss = 0.0

            # ---------- 2) 成功上传车辆数 ----------
            succ_cnt = int(len(getattr(edge, "cidxs_aggregate", [])))
            self.edge_succ_cnt[edge.eidx] = succ_cnt
            self.total_succ_upload += succ_cnt

            # ---------- 3) 相邻边缘轮次损失减少量 ----------
            # loss_drop = prev_loss - curr_loss；首轮或 prev 不存在时记为 0
            curr_loss = float(getattr(edge, "edge_loss", 0.0))
            if prev_loss is None:
                drop = 0.0
            else:
                drop = float(prev_loss) - curr_loss
            self.edge_loss_drop[edge.eidx] = drop
            loss_drop_list.append(drop)

            # 更新 prev_edge_loss，供下一轮计算“相邻轮次”
            edge.prev_edge_loss = curr_loss

            # ---------- (可选) 如果你还想保留能耗统计 ----------
            edge_durations = []
            edge_energy_tmp = 0.0
            for cidx in edge.cidxs_selected:
                client = self.clients[cidx]
                edge_durations.append(float(getattr(client, "total_duration", 0.0)))
                edge_energy_tmp += float(getattr(client, "cmp_energy", 0.0) + getattr(client, "upload_energy", 0.0))
            edge.edge_duration = max(edge_durations) if edge_durations else 0.0
            edge.edge_energy = edge_energy_tmp

            self.edge_round_energy += edge.edge_energy
            self.cloud.cloud_round_energy += edge.edge_energy

        # selected_edges 的平均损失减少量
        if loss_drop_list:
            self.avg_loss_drop = float(sum(loss_drop_list) / max(1, len(loss_drop_list)))
        else:
            self.avg_loss_drop = 0.0

        # -------------------------
        # 更新车辆集合（位置推进 + 新车到达）
        # -------------------------
        cloud_remain_connected = []
        for cidx in self.cloud.cidxs_connected:
            client = self.clients[cidx]
            client.aggregate_position = client.initial_position + client.velocity * edge_round_duration
            client.aggregate_position = round(client.aggregate_position, 1)
            client.current_position = client.aggregate_position

            if 0 <= client.current_position < self.max_num_edge * self.edge_spacing:
                client.eidx_aggregate = math.floor(client.aggregate_position / self.edge_spacing)
                cloud_remain_connected.append(cidx)

                client.initial_position = client.aggregate_position
                client.initial_eidx_connected = client.eidx_aggregate
                client.refresh_client()
            else:
                client.is_on_road = 0
                client.client_train_loader = None
                client.release_model()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                gc.collect()

        tmp_not_arrival_clients = []
        new_arrival_clients = []
        for cidx in self.not_arrival_clients:
            client = self.clients[cidx]
            if client.arrival_time <= self.cloud.system_time:
                client.initial_position = round(client.velocity * (self.cloud.system_time - client.arrival_time), 1)
                client.current_position = client.initial_position
                client.initial_eidx_connected = math.floor(client.current_position / self.edge_spacing)
                client.current_eidx_connected = client.initial_eidx_connected

                if 0 <= client.current_position < self.max_num_edge * self.edge_spacing:
                    client.is_on_road = 1
                    new_arrival_clients.append(cidx)
                else:
                    client.is_on_road = 0
            else:
                tmp_not_arrival_clients.append(cidx)
        self.not_arrival_clients = tmp_not_arrival_clients

        self.cloud.cidxs_connected = cloud_remain_connected + new_arrival_clients
        print(f"the clients in system are {self.cloud.cidxs_connected}")

        # 若当前无车，推进时间直到有车进入
        if not self.cloud.cidxs_connected:
            new_arrival_clients = []
            tmp_not_arrival_clients = []
            sliding_window = 1 / self.avg_lambda
            while len(new_arrival_clients) == 0:
                self.cloud.system_time += sliding_window
                if len(self.not_arrival_clients) == 0:
                    break
                for idx, cidx in enumerate(self.not_arrival_clients):
                    client = self.clients[cidx]
                    if client.arrival_time <= self.cloud.system_time:
                        client.initial_position = round(client.velocity * (self.cloud.system_time - client.arrival_time), 1)
                        client.current_position = client.initial_position
                        client.initial_eidx_connected = math.floor(client.current_position / self.edge_spacing)
                        client.current_eidx_connected = client.initial_eidx_connected
                        if 0 <= client.current_position < self.max_num_edge * self.edge_spacing:
                            client.is_on_road = 1
                            new_arrival_clients.append(cidx)
                        else:
                            client.is_on_road = 0
                    else:
                        tmp_not_arrival_clients = self.not_arrival_clients[idx:]
                        break
                self.not_arrival_clients = tmp_not_arrival_clients
            self.cloud.cidxs_connected = new_arrival_clients

        # 初始化各边缘连接车辆集合 + 累计样本量
        for eidx in range(self.max_num_edge):
            cidxs_connected = []
            for cidx in self.cloud.cidxs_connected:
                if self.clients[cidx].initial_eidx_connected == eidx:
                    cidxs_connected.append(cidx)
            self.edges[eidx].cidxs_connected = cidxs_connected
            self.cloud.cumu_edge_sample_sizes[eidx] += self.edges[eidx].all_trainsample_num

        # =========================================================
        # PPO reward（供 runner 读取）
        # =========================================================
        self.last_selected_cidxs = list(self.cloud.cidxs_selected)
        if self._ppo_cache is not None:
            # 读取配置权重
            w_gain = float(getattr(self.config, "ppo_wGain", 200.0))  # 强调增益
            w_time = float(getattr(self.config, "ppo_wT", 5.0))       # 时间权重
            w_fail = float(getattr(self.config, "ppo_wF", 20.0))      # 失败权重 (F=Failure)
            w_sparse = float(getattr(self.config, "ppo_wSparse", 0.5))# 稀疏权重 (降低)

            M = max(1, len(self.cloud.cidxs_selected))
            
            # --- 1. 增益项 (Gain) ---
            # 如果 loss 下降，给予正反馈。这能抵消时间的负反馈。
            # avg_loss_drop 可能是负的(loss上升)，这时它自然变成惩罚
            gain_score = w_gain * self.avg_loss_drop

            # --- 2. 失败项 (Failure) ---
            fail_rate = float(M - self.total_succ_upload) / M
            # 使用指数惩罚，如果失败率高，惩罚急剧增加
            fail_score = w_fail * (fail_rate ** 2) + w_fail * fail_rate

            # --- 3. 时间项 (Time) ---
            # 关键：不要只用绝对时间。
            # 假设 t_min 是这一组车理论最快时间 (build_ppo_state里算的 t_comp_max)
            # 我们惩罚的是 "超过了必要的等待时间"
            # 如果没法获取 t_min，就用绝对时间归一化
            time_score = w_time * (edge_round_duration / 5.0) # 假设5s是比较长的时间

            # --- 4. 稀疏项 (Sparsity) ---
            # 我们希望 Agent 为了赶时间可以大胆压缩，所以这个权重调低
            sparse_score = w_sparse * float(avg_sparse_loss)

            # === 总奖励 ===
            reward = gain_score - time_score - fail_score - sparse_score
            
            # 裁剪一下，防止数值不稳定
            reward = max(-10.0, min(10.0, reward))

            self.last_ppo_reward = float(reward)
        else:
            self.last_ppo_reward = None
            self.last_fail_rate = None


        
        return edge_round_duration

    # -------------------------------------------------
    # 车辆生成
    # -------------------------------------------------
    def simulate_vehicles(self):
        if self.avg_speed < 5:
            num_init_vehicle = round(self.avg_lambda / 5 * self.max_num_edge * self.edge_spacing)
        else:
            num_init_vehicle = round(self.avg_lambda / self.avg_speed * self.max_num_edge * self.edge_spacing)

        arrival_times_init = [0] * num_init_vehicle
        arrival_times_follow = self.arrival_time_generator(num_init_vehicle)
        self.arrival_times = arrival_times_init + arrival_times_follow

        self.not_arrival_clients = list(range(num_init_vehicle, self.total_num_vehicle))
        self.velocitys = self.speed_generator(self.total_num_vehicle, self.speed_mode)
        print(f"velocitys have been allocated")

        train_loaders, cloud_test_loader = get_dataloaders(self.config)
        print("data allocation have finished")
        self.test_loader = cloud_test_loader

        clients = []
        Vehicle.config = self.config
        for i in range(self.total_num_vehicle):
            clients.append(
                Vehicle(
                    id=i,
                    client_train_loader=train_loaders[i],
                    arrival_time=self.arrival_times[i],
                    velocity=self.velocitys[i],
                )
            )
            print(f"client {i} objects have been maken")
        print(f"clients objects have been maken")

        #random.seed(41)
        seed = int(getattr(self.config, "seed", 41))
        random.seed(seed)
        L = self.max_num_edge * self.edge_spacing
        initial_positions = sorted([round(random.uniform(0, L), 1) for _ in range(num_init_vehicle)], reverse=True)
        for i in range(num_init_vehicle):
            clients[i].initial_position = initial_positions[i]
            clients[i].current_position = clients[i].initial_position
            clients[i].initial_eidx_connected = math.floor(clients[i].initial_position / self.edge_spacing)
            clients[i].current_eidx_connected = clients[i].initial_eidx_connected
            clients[i].is_on_road = 1

        self.num_initial_vehicle = num_init_vehicle
        return clients

    # -------------------------------------------------
    # 速度生成
    # -------------------------------------------------
    def speed_generator(self, num_vehicle, mode):
        if mode == "equal":
            velocities = [self.avg_speed] * num_vehicle
        elif mode == "Gaussi":
            velocities = [0] * num_vehicle
            import scipy.stats as stats

            mean_velocity = self.avg_speed
            std_velocity = self.std_speed
            lower, upper = mean_velocity - 2 * std_velocity, mean_velocity + 2 * std_velocity
            x = stats.truncnorm(
                (lower - mean_velocity) / std_velocity,
                (upper - mean_velocity) / std_velocity,
                loc=mean_velocity,
                scale=std_velocity,
            )
            y = x.rvs(num_vehicle)
            velocities = [round(speed, 1) for speed in y]
            print(f"velocities init have finished ")
        else:
            raise ValueError("velocity_generator_mode is wrong")
        return velocities

    # -------------------------------------------------
    # 到达时间生成
    # -------------------------------------------------
    def arrival_time_generator(self, num_initial_vehicle):
        num_arrive = self.total_num_vehicle - num_initial_vehicle
        #seed = 41
        seed = int(getattr(self.config, "seed", 41))
        arrival_times = self.simulate_vehicle_arrival(num_arrive, seed)
        return arrival_times

    def simulate_vehicle_arrival(self, num_vehicles, seed=None):
        np.random.seed(seed)
        inter_arrival_times = np.random.exponential(1 / self.avg_lambda, num_vehicles)
        arrival_times = np.cumsum(inter_arrival_times)
        arrival_times = np.round(arrival_times, decimals=1)
        arrival_times = list(arrival_times)
        return arrival_times
