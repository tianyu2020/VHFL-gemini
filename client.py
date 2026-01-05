from models.initialize_model import initialize_model
import torch
import gc
import numpy as np
import math
import random
from collections import Counter
from torch.autograd import Variable
import copy
from scipy.stats import rayleigh

# 尝试导入 scipy 的 rayleigh；若导入失败则退回到 numpy 的实现
try:
    from scipy.stats import rayleigh as _scipy_rayleigh
    def rayleigh_rvs(scale=10):
        return _scipy_rayleigh.rvs(scale=scale)
except Exception:
    import numpy as _np
    def rayleigh_rvs(scale=10):
        return _np.random.rayleigh(scale=scale)

rng1 = random.Random()


class Vehicle:
    config = None  # 静态属性，用于共享配置

    def __init__(self, id, client_train_loader, arrival_time, velocity):
        self.id = id
        self.client_train_loader = client_train_loader
        self.num_selected = 0  # 统计被选次数

        self.state_index = 0  # 客户端状态序号 [AutoFL]

        self.arrival_time = arrival_time
        self.velocity = velocity
        self.model = None

        self.receiver_buffer = {}
        self.base_shared_state = None   # ✅本轮起点模型快照（CPU float32，用于算 Δw）

        self.max_cpu_frequency = 0
        self.cpu_frequency = 0
        self.level_cpu_frequency = 0

        self.transmit_power_dBm = round(rng1.uniform(20, 30), 1)
        self.shadow_fading = 0
        self.multipath_fading = 0
        self.channel_state = None

        self.allo_Bandwidth = 0

        self.total_iter_num = len(client_train_loader)
        self.data_size_local = self.total_iter_num * Vehicle.config.hfl.batch_size

        self.initial_position = -1
        self.current_position = -1
        self.finish_cmp_position = 0
        self.delayed_position = 0
        self.finish_upload_position = 0
        self.aggregate_position = 0

        self.dist_veh_RSU = 0

        self.initial_eidx_connected = 0
        self.current_eidx_connected = 0
        self.finish_cmp_eidx_connected = 0
        self.delayed_upload_eidx_connected = 0
        self.finish_upload_eidx_connected = 0
        self.eidx_aggregate = 0

        self.is_on_road = -1
        self.is_on_train_road = -1
        self.is_selected = 0
        self.is_aggregate = 0

        self.cloud_round = 0
        self.edge_round = 0
        self.epoch_idx = 0

        self.cmp_duration = 0
        self.upload_duration = 0
        self.delayed_upload_duration = 0
        self.total_duration = 0
        self.cmp_energy = 0
        self.upload_energy = 0

        self.local_loss = 0

        # 压缩动作（默认）
        self.last_compress_method = "none"
        self.last_compress_cfg = {}


        self.delay_slots = 0
        self.upload_interrupted = False
        self.partial_uploaded_ratio = 0.0
        self.interrupt_position = None
        self.interrupt_time_offset = None

    # -------------------------
    # 覆盖内剩余安全上传时间
    # -------------------------
    def get_safe_uplink_time_after_compute(self) -> float:
        base_pos = getattr(self, "finish_cmp_position", None)
        if base_pos is None:
            base_pos = float(getattr(self, "current_position", 0.0))
        else:
            base_pos = float(base_pos)

        v = float(getattr(self, "velocity", 0.0))
        if abs(v) <= 1e-12:
            return 1e9

        edge_spacing = float(Vehicle.config.mobility.edge_spacing)
        max_num_edge = int(Vehicle.config.mobility.max_num_edge)
        road_len = max_num_edge * edge_spacing

        if base_pos < 0.0 or base_pos >= road_len:
            return 0.0

        eidx = getattr(self, "finish_cmp_eidx_connected", None)
        if eidx is None:
            eidx = getattr(self, "current_eidx_connected", 0)
        eidx = int(eidx)
        eidx = max(0, min(eidx, max_num_edge - 1))

        cell_left = eidx * edge_spacing
        cell_right = (eidx + 1) * edge_spacing

        if v > 0:
            dist_to_exit = cell_right - base_pos
        else:
            dist_to_exit = base_pos - cell_left

        dist_to_exit = max(dist_to_exit, 0.0)
        t_safe = dist_to_exit / abs(v)
        return float(t_safe)

    # -------------------------
    # 单 RB 上行速率估计
    # -------------------------


    def compute_uplink_rate_per_rb_real(self, RB_bandwidth_kHz: float) -> float:
        if RB_bandwidth_kHz <= 0:
            return 0.0

        edge_spacing = Vehicle.config.mobility.edge_spacing
        max_num_edge = Vehicle.config.mobility.max_num_edge

        x = float(getattr(self, 'finish_cmp_position',
                          getattr(self, 'current_position', 0.0)))

        eidx = int(getattr(self, 'current_eidx_connected',
                           getattr(self, 'initial_eidx_connected', 0)))
        eidx = max(0, min(eidx, max_num_edge - 1))
        x_rsu = (eidx + 0.5) * edge_spacing
        dist_x = abs(x - x_rsu)
        dist_y = 10.0
        dist = math.sqrt(dist_x ** 2 + dist_y ** 2)
        dist = max(dist, 1.0)

        f_c = 3.5  # GHz
        # shadow = getattr(self, 'shadow_fading', 0)
        multipath = getattr(self, 'multipath_fading', 0)

        h = 32.4 + 20 * math.log10(f_c) + 31.9 * math.log10(dist) \
            + multipath

        P_tx_dBm = float(getattr(self, 'transmit_power_dBm', 23.0))
        P_rx_dBm = P_tx_dBm - h
        P_rx_W = 10 ** (P_rx_dBm / 10.0) * 0.001

        B_Hz = RB_bandwidth_kHz * 1e3
        P_N_dBm = -174.0 + 10 * math.log10(B_Hz)
        P_N_W = 10 ** (P_N_dBm / 10.0) * 0.001

        SINR = P_rx_W / (P_N_W + 1e-30)
        rate_per_rb = B_Hz * math.log2(1.0 + SINR)
        return float(max(rate_per_rb, 0.0))
    

    def compute_uplink_rate_per_rb(self, RB_bandwidth_kHz: float) -> float:
        if RB_bandwidth_kHz <= 0:
            return 0.0

        edge_spacing = Vehicle.config.mobility.edge_spacing
        max_num_edge = Vehicle.config.mobility.max_num_edge

        x = float(getattr(self, 'finish_cmp_position',
                          getattr(self, 'current_position', 0.0)))

        eidx = int(getattr(self, 'current_eidx_connected',
                           getattr(self, 'initial_eidx_connected', 0)))
        eidx = max(0, min(eidx, max_num_edge - 1))
        x_rsu = (eidx + 0.5) * edge_spacing
        dist_x = abs(x - x_rsu)
        dist_y = 10.0
        dist = math.sqrt(dist_x ** 2 + dist_y ** 2)
        dist = max(dist, 1.0)

        f_c = 3.5  # GHz
        shadow = 0
        multipath = 0

        h = 32.4 + 20 * math.log10(f_c) + 31.9 * math.log10(dist) \
            + shadow + multipath

        P_tx_dBm = float(getattr(self, 'transmit_power_dBm', 23.0))
        P_rx_dBm = P_tx_dBm - h
        P_rx_W = 10 ** (P_rx_dBm / 10.0) * 0.001

        B_Hz = RB_bandwidth_kHz * 1e3
        P_N_dBm = -174.0 + 10 * math.log10(B_Hz)
        P_N_W = 10 ** (P_N_dBm / 10.0) * 0.001

        SINR = P_rx_W / (P_N_W + 1e-30)
        rate_per_rb = B_Hz * math.log2(1.0 + SINR)
        return float(max(rate_per_rb, 0.0))

    # -------------------------
    # 客户端参数更新
    # -------------------------
    def update_client(self):
        if Vehicle.config.data.dataset == 'mnist':
            self.cpu_frequency = rng1.uniform(0.1, 1.0)
        elif Vehicle.config.data.dataset == 'fashion-mnist':
            self.cpu_frequency = 1.0
        elif Vehicle.config.data.dataset == 'cifar10':
            self.cpu_frequency = rng1.uniform(0.8, 8.0)

        self.shadow_fading = np.random.normal(0, 8.2)
        #self.multipath_fading = rayleigh_rvs(scale=10)
        # 1. 生成归一化的线性幅值 (Linear Amplitude)
        # scale=sqrt(0.5) ≈ 0.707，使得平均功率 E[r^2] = 1
        r_linear = rayleigh.rvs(scale=np.sqrt(0.5)) 

        # 2. 将线性幅值转换为 dB 增益 (dB Gain)
        # 使用 20*log10(r) 或 10*log10(r^2)
        # 添加 1e-10 防止 log(0) 报错
        fading_db = 20 * np.log10(r_linear + 1e-10)

        # 3. 赋值 (此时单位是 dB，且均值约为 -2.5dB，包含正负值)
        self.multipath_fading = fading_db

        # self.uplink_break_lambda = float(np.random.uniform(0.0, 0.15))
        self.uplink_break_lambda = float(self.velocity /20 )

    def init_model(self):
        self.model = initialize_model(Vehicle.config.data.dataset,
                                      Vehicle.config.model.model_name,
                                      Vehicle.config.device)
        try:
            if Vehicle.config.is_cuda:
                self.model = self.model.to(Vehicle.config.device)
        except Exception:
            pass

    def release_model(self):
        try:
            self.model = None
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def refresh_client(self):
        self.is_selected = 0
        self.is_aggregate = 0
        self.receiver_buffer.clear()
        self.total_duration = 0
        self.cmp_duration = 0
        self.upload_duration = 0
        self.cmp_energy = 0
        self.upload_energy = 0

        #self.last_compress_ratio = 0.25
        self.delay_slots = 0
        self.upload_interrupted = False
        self.partial_uploaded_ratio = 0.0
        self.interrupt_position = None
        self.interrupt_time_offset = None

        # ✅重要：清空本轮起点快照（下一轮重新接收）
        self.base_shared_state = None

    # -------------------------
    # 距离更新
    # -------------------------
    def update_dist_veh_RSU(self):
        edge_spacing = Vehicle.config.mobility.edge_spacing
        dist_y = 10
        dist_x = abs(self.finish_cmp_position -
                     (self.finish_cmp_eidx_connected * edge_spacing + edge_spacing / 2))
        dist_veh_RSU = np.sqrt(dist_x ** 2 + dist_y ** 2)
        return dist_veh_RSU

    def update_edge_round(self, edge_round):
        self.edge_round = edge_round

    def update_cloud_round(self, cloud_round):
        self.cloud_round = cloud_round

    # -------------------------
    # 位置信息更新
    # -------------------------
    def update_position(self, duration, num_select_edge):
        edge_spacing = Vehicle.config.mobility.edge_spacing
        self.current_position += round(self.velocity * duration, 1)
        current_eidx_connected = math.floor(self.current_position / edge_spacing)
        max_num_edge = Vehicle.config.mobility.max_num_edge
        if 0 <= self.current_position < max_num_edge * edge_spacing:
            is_on_road = 1
            if self.current_position < num_select_edge * edge_spacing:
                is_on_train_road = 1
            else:
                is_on_train_road = 0
        else:
            is_on_road = 0
            is_on_train_road = 0

        return current_eidx_connected, is_on_road, is_on_train_road

    # -------------------------
    # 本地训练
    # -------------------------
    def local_update(self, num_iter, device):
        itered_num = 0
        try:
            total_loss_tensor = torch.tensor(0.0, device=device)
        except Exception:
            total_loss_tensor = 0.0
        end = False

        try:
            self.model.to(device)
            try:
                self.model.train()
            except Exception:
                pass
            try:
                if getattr(Vehicle.config, 'is_cuda', False):
                    torch.backends.cudnn.benchmark = True
            except Exception:
                pass
        except Exception:
            pass

        for epoch_idx in range(1000):
            for data in self.client_train_loader:
                inputs, labels = data
                try:
                    inputs = inputs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                except Exception:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                loss = self.model.optimize_model(input_batch=inputs,
                                                label_batch=labels)
                try:
                    if isinstance(total_loss_tensor, torch.Tensor):
                        total_loss_tensor = total_loss_tensor + loss.detach()
                    else:
                        total_loss_tensor = total_loss_tensor + float(loss.detach())
                except Exception:
                    try:
                        total_loss_tensor = total_loss_tensor + float(loss.item())
                    except Exception:
                        pass

                itered_num += 1
                if itered_num >= num_iter:
                    end = True
                    self.epoch_idx += 1
                    try:
                        self.model.exp_lr_sheduler(epoch=self.epoch_idx)
                    except Exception:
                        pass
                    break
            if end:
                break
            self.epoch_idx += 1
            try:
                self.model.exp_lr_sheduler(epoch=self.epoch_idx)
            except Exception:
                pass
            try:
                del inputs, labels, loss
            except Exception:
                pass

        try:
            if isinstance(total_loss_tensor, torch.Tensor):
                try:
                    total_loss = total_loss_tensor.cpu().item()
                except Exception:
                    total_loss = float(total_loss_tensor.cpu())
            else:
                total_loss = float(total_loss_tensor)
        except Exception:
            total_loss = 0.0

        if self.data_size_local > 0:
            total_loss /= self.data_size_local
        else:
            total_loss = float(total_loss)

        return total_loss

    # ======================================================
    # ✅ Δw：shared 层更新量
    # ======================================================
    def get_shared_delta_state(self):
        """
        返回 shared_layers 的更新量 Δw = w_local - w_base。
        若 base_shared_state 缺失，则退化为“发送参数”（避免报错）。
        """
        local_state = self.model.shared_layers.state_dict()

        if self.base_shared_state is None:
            # 退化：没有 base，直接返回参数
            return {k: v.detach().cpu().clone().float() for k, v in local_state.items()}

        delta_state = {}
        for k, v in local_state.items():
            v_cpu = v.detach().cpu().float()
            base = self.base_shared_state.get(k, None)
            if base is None:
                delta_state[k] = v_cpu.clone()
            else:
                delta_state[k] = (v_cpu - base)
        return delta_state

    # ======================================================
    # ✅ 多压缩统一入口
    # ======================================================
    def compress_state_dict(self, state_dict, method, cfg):
        method = (method or "none").lower()
        cfg = cfg or {}

        if method == "none":
            payload = {k: v.detach().cpu().clone().float() for k, v in state_dict.items()}
            return payload, {"method":"none","payload":"delta"}

        if method in ("det_q","stoch_q"):
            num_bits = int(cfg.get("num_bits", 8))       # ✅只从 cfg 取
            stochastic = (method == "stoch_q")
            payload, meta = self.quantize_state_dict(state_dict, num_bits=num_bits, stochastic=stochastic)
            meta.update({"method":method, "payload":"delta"})
            return payload, meta

        if method in ("topk","randk"):
            ratio = float(cfg.get("ratio", 0.1))         # ✅只从 cfg 取
            if method == "topk":
                payload, meta = self.sparsify_model_state_topk(state_dict, compress_ratio=ratio)
            else:
                payload, meta = self.sparsify_model_state_randomk(state_dict, compress_ratio=ratio)
            meta.update({"method":method, "payload":"delta"})
            return payload, meta

        if method == "ternary":
            ratio = float(cfg.get("ratio", 0.1))
            payload, meta = self.sparsify_state_dict_ternary(state_dict, compress_ratio=ratio)
            meta.update({"method":"ternary", "payload":"delta"})
            return payload, meta

        if method == "sign1bit":
            payload, meta = self.quantize_state_dict_sign1bit(state_dict)
            meta.update({"method":"sign1bit", "payload":"delta"})
            return payload, meta

        # fallback
        payload = {k: v.detach().cpu().clone().float() for k, v in state_dict.items()}
        return payload, {"method":"none","payload":"delta"}

    # ======================================================
    # ✅ 量化：对任意 state_dict（Δw）量化
    # ======================================================
    def quantize_state_dict(self, state_dict, num_bits: int, stochastic: bool = False):
        q_state = {}
        scales = {}
        zeros = {}

        if num_bits >= 2:
            qmin = -(2 ** (num_bits - 1))
            qmax = (2 ** (num_bits - 1)) - 1

        for name, param in state_dict.items():
            t = param.detach().cpu().float()

            # 1-bit sign
            if num_bits == 1:
                if stochastic:
                    max_abs = t.abs().max().item() + 1e-12
                    u = torch.clamp(t / max_abs, -1.0, 1.0)
                    p = 0.5 * (1.0 + u)
                    r = torch.rand_like(p)
                    v_q = torch.where(r < p, torch.ones_like(u), -torch.ones_like(u))
                    scale = max_abs
                else:
                    v_q = torch.sign(t)
                    v_q[v_q == 0] = 1.0
                    scale = t.abs().mean().item() + 1e-12

                q_state[name] = v_q.to(torch.int8)
                scales[name] = float(scale)
                zeros[name] = 0.0
                continue

            # b>=2 symmetric uniform
            max_abs = t.abs().max().item()
            if max_abs < 1e-12:
                if num_bits <= 8:
                    q_state[name] = torch.zeros_like(t, dtype=torch.int8)
                elif num_bits <= 16:
                    q_state[name] = torch.zeros_like(t, dtype=torch.int16)
                else:
                    q_state[name] = torch.zeros_like(t, dtype=torch.int32)
                scales[name] = 1.0
                zeros[name] = 0.0
                continue

            scale = (max_abs + 1e-8) / float(qmax)
            zero_point = 0.0
            v = t / scale

            if stochastic:
                v_floor = torch.floor(v)
                v_ceil = v_floor + 1.0
                prob_ceil = v - v_floor
                rand = torch.rand_like(v)
                v_q = torch.where(rand < prob_ceil, v_ceil, v_floor)
            else:
                v_q = torch.round(v)

            v_q = torch.clamp(v_q, qmin, qmax)

            if num_bits <= 8:
                v_q = v_q.to(torch.int8)
            elif num_bits <= 16:
                v_q = v_q.to(torch.int16)
            else:
                v_q = v_q.to(torch.int32)

            q_state[name] = v_q
            scales[name] = float(scale)
            zeros[name] = float(zero_point)

        q_meta = {
            "num_bits": int(num_bits),
            "scales": scales,
            "zeros": zeros,
            "dtype": "int",
            "payload": "delta"
        }
        return q_state, q_meta

    # 兼容：原函数保留（如果你别处还调用它）
    def quantize_model_state(self, num_bits: int, stochastic: bool = False):
        state = self.model.shared_layers.state_dict()
        return self.quantize_state_dict(
            state_dict={k: v.detach().cpu().float() for k, v in state.items()},
            num_bits=num_bits,
            stochastic=stochastic
        )

    # ======================================================
    # ✅ Top-k / Rand-k（支持对 Δw 操作）
    # ======================================================
    def sparsify_model_state_topk(self, state_dict, compress_ratio):
        sparse_state = {}
        meta = {
            "compress_ratio": float(compress_ratio),
            "scheme": "topk",
            "indices": {},
            "shapes": {},
        }

        for name, param in state_dict.items():
            t = param.detach().cpu().float().view(-1)
            numel = t.numel()
            if numel == 0:
                sparse_state[name] = torch.zeros(0, dtype=torch.float32)
                meta["indices"][name] = torch.zeros(0, dtype=torch.int32)
                meta["shapes"][name] = param.shape
                continue

            k = max(1, int(math.ceil(compress_ratio * numel)))
            if k >= numel:
                idx = torch.arange(numel, dtype=torch.int32)
                values = t.clone()
            else:
                _, idx64 = torch.topk(t.abs(), k, largest=True, sorted=False)
                idx = idx64.to(torch.int32)
                values = t[idx64]

            meta["indices"][name] = idx.cpu()
            sparse_state[name] = values.cpu()
            meta["shapes"][name] = param.shape

        return sparse_state, meta

    def sparsify_model_state_randomk(self, state_dict, compress_ratio: float):
        sparse_state = {}
        meta = {
            "compress_ratio": float(compress_ratio),
            "scheme": "randk",
            "indices": {},
            "shapes": {},
        }

        for name, param in state_dict.items():
            t = param.detach().cpu().float().view(-1)
            numel = t.numel()
            if numel == 0:
                sparse_state[name] = torch.zeros(0, dtype=torch.float32)
                meta["indices"][name] = torch.zeros(0, dtype=torch.int32)
                meta["shapes"][name] = param.shape
                continue

            k = max(1, int(math.ceil(compress_ratio * numel)))
            p = k / float(numel)

            if k >= numel:
                idx = torch.arange(numel, dtype=torch.int32)
                values = t.clone()
            else:
                idx = torch.randperm(numel)[:k].to(torch.int32)
                # 发送端无偏缩放：除以 p
                values = (t[idx.long()] / p)

            sparse_state[name] = values.cpu()
            meta["indices"][name] = idx.cpu()
            meta["shapes"][name] = param.shape

        return sparse_state, meta

    # ======================================================
    # ✅ Ternary（STC 风格）：idx + sign + mu
    # ======================================================
    def sparsify_state_dict_ternary(self, state_dict, compress_ratio: float):
        payload = {}
        meta = {
            "compress_ratio": float(compress_ratio),
            "indices": {},
            "shapes": {},
            "mu": {}
        }

        for name, param in state_dict.items():
            t = param.detach().cpu().float().view(-1)
            numel = t.numel()
            meta["shapes"][name] = param.shape

            if numel == 0:
                payload[name] = torch.zeros(0, dtype=torch.int8)
                meta["indices"][name] = torch.zeros(0, dtype=torch.int32)
                meta["mu"][name] = 0.0
                continue

            k = max(1, int(math.ceil(compress_ratio * numel)))

            if k >= numel:
                idx = torch.arange(numel, dtype=torch.int32)
                vals = t
            else:
                _, idx64 = torch.topk(t.abs(), k, largest=True, sorted=False)
                idx = idx64.to(torch.int32)
                vals = t[idx64]

            abs_vals = vals.abs()
            mu = abs_vals.mean().item() if abs_vals.numel() > 0 else 0.0

            sign = torch.sign(vals)
            sign[sign == 0] = 1.0
            sign_i8 = sign.to(torch.int8)

            payload[name] = sign_i8.cpu()
            meta["indices"][name] = idx.cpu()
            meta["mu"][name] = float(mu)

        return payload, meta

    # ======================================================
    # ✅ 1-bit sign：全量 sign + mu
    # ======================================================
    def quantize_state_dict_sign1bit(self, state_dict):
        payload = {}
        meta = {"shapes": {}, "mu": {}}

        for name, param in state_dict.items():
            t = param.detach().cpu().float()
            meta["shapes"][name] = t.shape

            flat = t.view(-1)
            n = flat.numel()
            if n == 0:
                payload[name] = torch.zeros(0, dtype=torch.int8)
                meta["mu"][name] = 0.0
                continue

            mu = flat.abs().mean().item()
            if mu < 1e-12:
                payload[name] = torch.zeros_like(flat, dtype=torch.int8)
                meta["mu"][name] = 0.0
                continue

            sign = torch.sign(flat)
            sign[sign == 0] = 1.0
            payload[name] = sign.to(torch.int8).cpu()
            meta["mu"][name] = float(mu)

        return payload, meta

    # ======================================================
    # ratio -> bits 映射
    # ======================================================
    @staticmethod
    def compress_ratio_to_bits(ratio: float) -> int:
        if ratio >= 0.99:
            return 32
        elif ratio >= 0.49:
            return 16
        elif ratio >= 0.24:
            return 8
        elif ratio >= 0.124:
            return 4
        elif ratio >= 0.062:
            return 2
        else:
            return 1

    # ======================================================
    # ✅ 发送到边缘：发送 Δw（压缩或不压缩）
    # ======================================================
    def send_to_edgeserver(self, edgeserver):
        method = getattr(self, "last_compress_method", "none")
        cfg = getattr(self, "last_compress_cfg", {}) or {}

        delta_state = self.get_shared_delta_state()
        payload, meta = self.compress_state_dict(delta_state, method=method, cfg=cfg)
        
        edgeserver.receive_from_client(
            client_id=self.id,
            cshared_state_dict=payload,
            quant_meta=meta
        )

    # ======================================================
    # ✅ 接收边缘广播模型：保存 base_shared_state
    # ======================================================
    def receive_from_edgeserver(self, shared_state_dict):
        self.receiver_buffer = shared_state_dict

        # ✅保存起点模型快照（CPU float32）
        self.base_shared_state = {
            k: v.detach().cpu().clone().float()
            for k, v in shared_state_dict.items()
        }

    def sync_with_edgeserver(self):
        self.model.update_model(self.receiver_buffer)

    # -------------------------
    # 计算 / 通信时延能耗
    # -------------------------
    def function_comp_delay_and_energy(self):
        c = 10 ** (-27)
        edge_intervals = Vehicle.config.hfl.edge_intervals
        rou = Vehicle.config.model.model_complexity
        compute_delay = edge_intervals * rou * self.data_size_local / (self.cpu_frequency * (10 ** 9))
        energy = c * ((self.cpu_frequency * (10 ** 9)) ** 2) * rou * self.data_size_local * edge_intervals
        return compute_delay, energy

    def function_comm_delay_and_energy(self, model_para_size):
        transmit_power = 10 ** (self.transmit_power_dBm / 10) * 0.001
        f_c = 3.5
        h = 32.4 + 20 * math.log10(f_c) + 31.9 * math.log10(self.dist_veh_RSU) + self.shadow_fading - self.multipath_fading
        P_dBm = self.transmit_power_dBm - h
        P = 10 ** (P_dBm / 10) * 0.001
        P_N_dBm = -174 + 10 * math.log10(self.allo_Bandwidth * 0.001)
        P_N = 10 ** (P_N_dBm / 10) * 0.001
        SINR = P / P_N
        rate = self.allo_Bandwidth * (10 ** 3) * math.log2(1 + SINR)
        communicate_dalay = model_para_size / rate
        energy = communicate_dalay * transmit_power
        return communicate_dalay, energy
