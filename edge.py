import copy
import torch
from average import average_weights


class EdgeServer():
    def __init__(self, eidx, cidxs_connected, state_dict):
        self.eidx = eidx
        self.cidxs_connected = cidxs_connected
        self.cidxs_selected = []
        self.cidxs_non_selected = []
        self.cidxs_aggregate = []
        self.sample_aggregate = []          # 与 receiver_buffer 对应的样本数列表（或权重）
        self.all_trainsample_num = 0

        # ✅ receiver_buffer 现在缓存的是 “解码后的 Δw (float32)”
        self.receiver_buffer = {}

        # ✅ shared_state_dict 是“当前边缘模型参数 w”
        self.shared_state_dict = state_dict

        self.cloud_round = 0
        self.edge_round = 0

        self.edge_duration = 0
        self.edge_energy = 0
        self.edge_loss = 0
        self.prev_edge_loss = 0

        self.base_edge_state = None 


    # ------------------------------------------------------------
    # 1) 解码 / 反量化 / 解稀疏：得到 dense float32 的 payload
    #    这里 payload 可能是：Δw（推荐）或 w（兼容旧逻辑）
    # ------------------------------------------------------------
    def _dequantize_from_meta(self, cshared_state_dict, quant_meta):
        """
        根据 quant_meta 解码 / 反量化四种压缩方案：

        - quant_meta is None:   不压缩，直接返回 float32（此时既可能是 w 也可能是 Δw）
        - method == "det_q":    确定性量化 -> 反量化
        - method == "stoch_q":  随机无偏量化 -> 反量化
        - method == "topk":     Top-k 稀疏化 -> indices + values 还原 dense
        - method == "randk":    random-k 无偏稀疏化 -> indices + values 还原 dense

        返回:
            clean_state: {name: float32_tensor}
        """
        # 1) no meta -> 直接转 float32
        if quant_meta is None:
            clean_state = {}
            for name, v in cshared_state_dict.items():
                clean_state[name] = v.detach().cpu().clone().float()
            return clean_state

        method = quant_meta.get("method", None)

        # 2) 量化 det_q / stoch_q
        if method in ("det_q", "stoch_q"):
            scales = quant_meta.get("scales", {})
            zeros = quant_meta.get("zeros", {})

            clean_state = {}
            for name, qt in cshared_state_dict.items():
                qt = qt.detach().cpu().float()
                scale = float(scales[name])
                zp = float(zeros.get(name, 0.0))
                ft = (qt - zp) * scale
                clean_state[name] = ft
            return clean_state

        # 3) 稀疏化 topk / randk：idx + values -> dense
        if method in ("topk", "randk"):
            indices_meta = quant_meta.get("indices", {})
            shapes_meta = quant_meta.get("shapes", {})

            clean_state = {}
            for name, values in cshared_state_dict.items():
                values = values.detach().cpu().float()

                idx = indices_meta[name]   # 1D int
                shape = shapes_meta[name]

                if isinstance(shape, torch.Size):
                    shape_tuple = tuple(shape)
                else:
                    shape_tuple = tuple(shape)

                numel = 1
                for s in shape_tuple:
                    numel *= int(s)

                flat = torch.zeros(numel, dtype=torch.float32)
                flat[idx.long()] = values
                dense = flat.view(*shape_tuple)
                clean_state[name] = dense
            return clean_state

        elif method == "ternary":
            indices_meta = quant_meta.get("indices", {})
            shapes_meta = quant_meta.get("shapes", {})
            mu_meta = quant_meta.get("mu", {})

            clean_state = {}
            for name, sign_i8 in cshared_state_dict.items():
                sign = sign_i8.detach().cpu().float()  # ±1
                idx = indices_meta[name]
                shape = shapes_meta[name]
                mu = float(mu_meta.get(name, 0.0))

                shape_tuple = tuple(shape) if not isinstance(shape, torch.Size) else tuple(shape)
                numel = 1
                for s in shape_tuple:
                    numel *= int(s)

                flat = torch.zeros(numel, dtype=torch.float32)
                flat[idx.long()] = mu * sign
                clean_state[name] = flat.view(*shape_tuple)
            return clean_state

        elif method == "sign1bit":
            shapes_meta = quant_meta.get("shapes", {})
            mu_meta = quant_meta.get("mu", {})

            clean_state = {}
            for name, sign_i8 in cshared_state_dict.items():
                sign = sign_i8.detach().cpu().float()
                mu = float(mu_meta.get(name, 0.0))
                shape = shapes_meta[name]
                shape_tuple = tuple(shape) if not isinstance(shape, torch.Size) else tuple(shape)

                flat = mu * sign
                clean_state[name] = flat.view(*shape_tuple)
            return clean_state


        # 4) fallback
        clean_state = {}
        for name, v in cshared_state_dict.items():
            clean_state[name] = v.detach().cpu().clone().float()
        return clean_state

    # ------------------------------------------------------------
    # 2) 生命周期管理
    # ------------------------------------------------------------
    def update_edge_round(self, edge_round):
        self.edge_round = edge_round

    def update_cloud_round(self, cloud_round):
        self.cloud_round = cloud_round

    def update_cidx_non_selcted(self):
        set_a = set(self.cidxs_connected)
        set_b = set(self.cidxs_selected)
        self.cidxs_non_selected = list(set_a - set_b)

    def refresh_edgeserver(self):
        self.receiver_buffer.clear()
        self.cidxs_aggregate = []
        self.sample_aggregate = []
        self.all_trainsample_num = 0

    # ------------------------------------------------------------
    # 3) 接收客户端：现在缓存的是“Δw 的 dense float32”
    # ------------------------------------------------------------
    def receive_from_client(self, client_id, cshared_state_dict, quant_meta=None):
        """
        Vehicle 端现在发送的是 Δw（压缩后），这里解码成 dense Δw 并缓存。

        为了兼容旧版本（发送 w），我们通过 quant_meta["payload"] 判断：
        - payload == "delta"  => Δw
        - payload == "model"  => w
        - None / missing      => 默认当作 Δw（你已经改车端了）
        """
        clean_state = self._dequantize_from_meta(cshared_state_dict, quant_meta)

        payload = None
        if quant_meta is not None:
            payload = quant_meta.get("payload", None)

        # 默认：当作 delta（你已改车端）
        if payload is None:
            payload = "delta"

        self.receiver_buffer[client_id] = {
            "payload": payload,     # "delta" or "model"
            "state": clean_state
        }

    # ------------------------------------------------------------
    # 4) 聚合：聚合 Δw，然后更新边缘模型 w ← w + Δw̄
    # ------------------------------------------------------------
    def aggregate(self):
        """
        ✅新逻辑：
        - 从 receiver_buffer 取出每个客户端的 payload
        - 若 payload == "delta"：对 Δw 做加权平均得到 avg_delta
        - 用 avg_delta 更新 self.shared_state_dict（边缘模型参数）
        """
        if len(self.receiver_buffer) == 0:
            return

        # 取出所有 state
        deltas = []
        models = []
        for item in self.receiver_buffer.values():
            if item["payload"] == "model":
                models.append(item["state"])
            else:
                deltas.append(item["state"])

        # 如果仍有人发 model（兼容），就走旧的 FedAvg(model)
        if len(deltas) == 0 and len(models) > 0:
            received_dict = [d for d in models]
            self.shared_state_dict = average_weights(w=received_dict, s_num=self.sample_aggregate)
            return

        # 正常情况：聚合 Δw
        received_delta = [d for d in deltas]

        # avg_delta: {name: tensor}
        avg_delta = average_weights(w=received_delta, s_num=self.sample_aggregate)

        # ✅关键：w ← w + avg_delta
        new_state = {}
        for name, w in self.shared_state_dict.items():
            dw = avg_delta.get(name, None)
            if dw is None:
                new_state[name] = w.detach().cpu().clone()
            else:
                new_state[name] = (w.detach().cpu().float() + dw.detach().cpu().float())
        self.shared_state_dict = new_state

    # ------------------------------------------------------------
    # 5) 下发给车辆/云：发送的是边缘模型参数 w
    # ------------------------------------------------------------
    def send_to_client(self, client):
        try:
            cloned = {k: v.cpu().clone() for k, v in self.shared_state_dict.items()}
        except Exception:
            cloned = copy.deepcopy(self.shared_state_dict)
        client.receive_from_edgeserver(cloned)

    def send_to_cloudserver(self, cloud):
        # ✅计算边缘更新量 Δw_edge
        if self.base_edge_state is None:
            # 保险：如果没 base，就退化为发 model，并明确标记
            payload = "model"
            send_state = {k: v.detach().cpu().clone().float() for k, v in self.shared_state_dict.items()}
        else:
            payload = "delta"
            send_state = {}
            for k, w in self.shared_state_dict.items():
                send_state[k] = w.detach().cpu().float() - self.base_edge_state[k]

        cloud.receive_from_edge(edge_id=self.eidx,
                                eshared_state_dict=send_state,
                                meta={"payload": payload})

    def receive_from_cloudserver(self, shared_state_dict):
        self.shared_state_dict = shared_state_dict
        # ✅保存起点快照
        self.base_edge_state = {k: v.detach().cpu().clone().float()
                                for k, v in shared_state_dict.items()}
        return None

    # 你原来留空的函数先不动
    def update_cidxs_connected(self):
        pass

    def edge_aggregate(self, args):
        pass
