"""
Run baseline HFL without PPO:

- 调度使用 FixedSchedulerHFL（基于 SystemManager）
- 不使用 PPO：ppo=None
- algo_mode = "baseline"：
    * 立即上传（delay_slots = 0）
    * 不压缩（compress_ratio = 1.0）
    * 带宽在被选中的客户端之间均匀分配（由 manager.py 中 Random + 均分 RB 完成）
- 仅记录每轮准确率、时间和能耗等基本指标

Usage:
    python scripts/run_baseline.py --config path/to/config.json
"""

import os
import sys
import argparse

# 让项目根目录可被 import
here = os.path.dirname(__file__)
sys.path.insert(0, here)

from config import Config
from Algorithm.original import FixedSchedulerHFL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default=os.path.join(here, 'IOnDQN_cifar10.json'),
        help='path to config json'
    )
    parser.add_argument(
        '--max-rounds',
        type=int,
        default=None,
        help='override max global rounds for baseline (optional)'
    )
    parser.add_argument(
        '--num-select-edge',
        type=int,
        default=None,
        help='override number of selected edges (optional)'
    )
    parser.add_argument(
        '--num-select-vehicle',
        type=int,
        default=None,
        help='override number of selected vehicles per edge (optional)'
    )
    args = parser.parse_args()

    # 1. 读取配置
    cfg = Config(args.config)

    # 2. 明确声明 baseline 模式（manager.py 中会根据 algo_mode 区分 baseline / ppo）
    cfg.algo_mode = "baseline"

    # 3. 创建 FixedSchedulerHFL（继承自 SystemManager）
    #    如果命令行给了覆盖参数，就用；否则用 FixedSchedulerHFL 默认值：
    #       num_select_edge = 2
    #       num_select_vehicle = 4
    #       cloud_intervals = 3
    #       max_rounds = 200
    fixed = FixedSchedulerHFL(
        config=cfg,
        num_select_edge=args.num_select_edge,
        num_select_vehicle=args.num_select_vehicle,
        cloud_intervals=None,   # 用 config 或类默认
        max_rounds=args.max_rounds
    )

    # 4. baseline 运行：不传 PPO，ppo=None
    #    manager.py 中就会走：
    #    - Random 客户端选择
    #    - 均匀分配 RB
    #    - last_compress_ratio = 1.0, delay_slots = 0
    print("=== Running baseline HFL (no PPO, no compression, equal bandwidth) ===")
    fixed.run(ppo=None)

    print("=== Baseline run finished ===")
    print("结果文件：")
    print(f"  · per-round accuracy: {fixed.round_accu_file_path}")
    print(f"  · detail log:         {fixed.detail_log_path}")


if __name__ == '__main__':
    main()
