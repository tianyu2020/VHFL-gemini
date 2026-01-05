# from data_reader.config import *
import copy
import torch
from average import average_weights
from edge import *   # 你原来这样导入的，我保留


class CloudServer():
    def __init__(self, max_num_edge, init_global_state_dict=None):
        """
        init_global_state_dict: 初始化全局模型参数 w_global（推荐传入）
        """
        self.max_num_edge = max_num_edge
        self.id_registration = range(max_num_edge)

        self.cidxs_connected = []
        self.cidxs_selected = []
        self.cidxs_aggregate = []
        self.cumu_edge_sample_sizes = [0] * max_num_edge

        # ✅ receiver_buffer 现在缓存的是：每个 edge 发送来的 payload（Δw 或 w）
        # 格式：{edge_id: {"payload": "delta"/"model", "state": state_dict}}
        self.receiver_buffer = {}

        self.cloud_round = 0
        self.edge_round = 0
        self.system_energy = 0
        self.cloud_round_duration = 0
        self.cloud_round_energy = 0
        self.global_loss = 0
        self.system_time = 0

        # ✅ 云端维护当前全局模型参数
        self.shared_state_dict = init_global_state_dict  # w_global
        # 如果你没有传 init_global_state_dict，你必须在第一次聚合前 receive_from_edge 里补齐

    def update_edge_round(self, edge_round):
        self.edge_round = edge_round

    def update_cloud_round(self, cloud_round):
        self.cloud_round = cloud_round

    def refresh_cloudserver(self):
        self.receiver_buffer.clear()
        del self.cidxs_selected[:]
        del self.cidxs_aggregate[:]
        self.cumu_edge_sample_sizes = [0] * self.max_num_edge
        self.cloud_round_duration = 0
        self.cloud_round_energy = 0

    # ------------------------------------------------------------
    # ✅ 修改：云端接收边缘发来的“更新量 Δw_edge”
    # ------------------------------------------------------------
    def receive_from_edge(self, edge_id, eshared_state_dict, meta=None):
        """
        推荐边缘侧调用：
            cloud.receive_from_edge(edge_id, delta_dict, meta={"payload":"delta"})
        若 meta=None，则默认 payload="delta"（与你前面的改法一致）

        兼容旧逻辑：
            若 payload="model"，则视为边缘直接上传模型参数 w_edge
        """
        payload = "delta"
        if meta is not None:
            payload = meta.get("payload", payload)

        # 默认：delta
        self.receiver_buffer[edge_id] = {
            "payload": payload,
            "state": {k: v.detach().cpu().clone().float() for k, v in eshared_state_dict.items()}
        }

        # 若全局模型尚未初始化，但边缘发来的是 model，则直接用它初始化
        if self.shared_state_dict is None and payload == "model":
            self.shared_state_dict = {k: v.detach().cpu().clone().float() for k, v in eshared_state_dict.items()}

    # ------------------------------------------------------------
    # ✅ 修改：云端聚合 “Δw_edge”，更新全局模型
    # ------------------------------------------------------------
    def aggregate(self):
        """
        新逻辑：
          - 收集所有 edge 上传的 Δw_edge
          - avg_delta = weighted_average(Δw_edge)
          - w_global ← w_global + avg_delta
        兼容：
          - 如果收到的是 model（旧逻辑），则直接 FedAvg(model)
        """
        if len(self.receiver_buffer) == 0:
            return

        deltas = []
        models = []
        for item in self.receiver_buffer.values():
            if item["payload"] == "model":
                models.append(item["state"])
            else:
                deltas.append(item["state"])

        # 兼容旧逻辑：只收到 model
        if len(deltas) == 0 and len(models) > 0:
            received_dict = [d for d in models]
            self.shared_state_dict = average_weights(w=received_dict,
                                                    s_num=self.cumu_edge_sample_sizes)
            return

        # 正常情况：聚合 delta
        received_delta = [d for d in deltas]

        avg_delta = average_weights(w=received_delta,
                                    s_num=self.cumu_edge_sample_sizes)

        # 若全局模型还没初始化（理论上不该），用零初始化再加
        if self.shared_state_dict is None:
            self.shared_state_dict = {k: torch.zeros_like(v) for k, v in avg_delta.items()}

        # ✅关键更新：w_global ← w_global + avg_delta
        new_state = {}
        for name, w in self.shared_state_dict.items():
            dw = avg_delta.get(name, None)
            if dw is None:
                new_state[name] = w.detach().cpu().clone()
            else:
                new_state[name] = (w.detach().cpu().float() + dw.detach().cpu().float())
        self.shared_state_dict = new_state

    # ------------------------------------------------------------
    # ✅ 下发给边缘：发送的是全局模型参数 w_global（不是 delta）
    # ------------------------------------------------------------
    def send_to_edge(self, edge):
        try:
            cloned = {k: v.cpu().clone() for k, v in self.shared_state_dict.items()}
        except Exception:
            cloned = copy.deepcopy(self.shared_state_dict)
        edge.receive_from_cloudserver(cloned)

    def vehicle_selection(self):
        pass
