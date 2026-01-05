# fixed_scheduler.py
import os
import time


from manager import SystemManager


class FixedSchedulerHFL(SystemManager):
    def __init__(self, config,
                 num_select_edge=None,
                 num_select_vehicle=None,
                 cloud_intervals=None,
                 max_rounds=None,
                 tag: str = ""):
        super().__init__(config)

        # ============ 固定调度参数 ============
        self.num_select_edge = num_select_edge if num_select_edge is not None else 4
        self.num_select_vehicle = num_select_vehicle if num_select_vehicle is not None else 4
        self.cloud_intervals = cloud_intervals if cloud_intervals is not None else 5
        self.max_rounds = max_rounds if max_rounds is not None else 200

        # ============ 终止参数 ============
        self.target_acc = getattr(config.hfl, "target_accuracy", 0.95)

        # ============ 结果保存路径 ============
        self.results_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(self.results_dir, exist_ok=True)

        # 每个 bit 单独存文件（tag 一般用 b{bits}）
        self.tag = tag.strip()
        suffix = f"_{self.tag}" if self.tag else ""

        self.round_accu_file_path = os.path.join(self.results_dir, f"acc_curve{suffix}.csv")
        self.detail_log_path = os.path.join(self.results_dir, f"detail_log{suffix}.txt")

        # 清空旧内容
        open(self.round_accu_file_path, "w", encoding="utf-8").close()
        open(self.detail_log_path, "w", encoding="utf-8").close()

        # 运行时缓存（用于最后画图/汇总）
        self.acc_curve = []     # [(round, acc), ...]
        self.final_time = 0.0
        self.final_energy = 0.0
        self.final_comm_bits = 0.0

    def log(self, text: str):
        with open(self.detail_log_path, "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")

    def log_acc(self, round_idx: int, acc: float):
        with open(self.round_accu_file_path, "a", encoding="utf-8") as f:
            f.write(f"{round_idx},{acc}\n")



    def run(self):
        t_start = time.time()

        # 初始化系统
        self.hfl_system_init()

        for idx_round in range(1, self.max_rounds + 1):
            self.log(f"\n--- Cloud Round {idx_round} ---")

            # ✅ baseline：manager.py 已改为无 PPO 的 train_cloud_round
            self.train_cloud_round(idx_round, self.num_select_edge, self.num_select_vehicle)

            # 读取系统状态
            current_accuracy = float(getattr(self, "now_round_accuracy", 0.0))
            round_time = float(getattr(self.cloud, "cloud_round_duration", 0.0))
            round_energy = float(getattr(self.cloud, "cloud_round_energy", 0.0))

            # 写入 curve
            self.acc_curve.append((idx_round, current_accuracy))
            self.log_acc(idx_round, current_accuracy)

            self.log(
                f"Accuracy={current_accuracy:.4f}, "
                f"RoundTime={round_time:.4f}, RoundEnergy={round_energy:.4f}, "
                f"(Edges={self.num_select_edge}, Vehicles={self.num_select_vehicle})"
            )
            self.log(
                f"Accuracy={current_accuracy:.4f}, "
            )
            self.log("[EdgeRounds Summary]")

            for i in range(self.cloud_intervals):
                self.log(
                    f"EdgeRound {i}: "
                    f"T_dead={self.edge_round_deadlines[i]:.4f}, "
                    f"Duration={self.edge_round_durations[i]:.4f}, "
                    f"Energy={self.edge_round_energies[i]:.4f}, "
                    f"SuccUploads={self.total_succ_uploads[i]}, "
                    f"AvgLossDrop={self.avg_loss_drops[i]:.6f}, "
                    f"Reward={self.rewards[i]}"
                )

            # 早停
            if current_accuracy >= self.target_acc:
                if len(self.ppo_traj) > 0:
                    self.ppo_traj[-1]["done"] = 1.0
                    # 2. 获取当前 Episode 的系统总耗时
                    total_time_used = self.cloud.system_time
                    
                    # 3. 设计基于总时间的终极奖励 (Terminal Reward)
                    # 逻辑：给予一个基础通关奖励 (比如 1000)，然后减去总耗时的惩罚
                    # 这样：总时间越短，最终拿到手的奖励越多
                    
                    w_completion = 1000.0  # 通关基础分 (根据你的 reward scale 调整，建议比单步惩罚大一个量级)
                    w_global_time = 5.0    # 全局时间惩罚系数
                    
                    # 计算公式
                    terminal_reward = w_completion - (w_global_time * total_time_used)
                    
                    # 4. 将其覆盖或叠加到最后一步的 Reward 上
                    # 建议叠加：保留最后一步本身的 step reward，再加上这个终极奖励
                    prev_reward = self.ppo_traj[-1]["reward"]
                    final_reward = prev_reward + terminal_reward
                    
                    self.ppo_traj[-1]["reward"] = float(final_reward)
                self.log(f"Stop: accuracy={current_accuracy:.4f} reached target.")
                break

        # 汇总指标（总时间/总能耗/总通信量）
        self.final_time = float(getattr(self.cloud, "system_time", 0.0))
        self.final_energy = float(getattr(self.cloud, "system_energy", 0.0))

        planned_bits = float(getattr(self, "total_air_bits_planned", 0.0))
        self.final_comm_bits = planned_bits

        elapsed = time.time() - t_start
        self.log(f"\n=== Finished | wall_time={elapsed:.2f}s ===")
        self.log(
            f"system_time={self.final_time:.4f}, "
            f"system_energy={self.final_energy:.4f}, "
            f"total_air_bits_planned={planned_bits:.2f}"
            )
    
        print("✔ FixedSchedulerHFL Done (results saved to results/)")
        return {
            "acc_curve": list(self.acc_curve),
            "system_time": self.final_time,
            "system_energy": self.final_energy,
            "total_comm_bits": self.final_comm_bits,
            "acc_csv": self.round_accu_file_path,
            "log_txt": self.detail_log_path,
        }


