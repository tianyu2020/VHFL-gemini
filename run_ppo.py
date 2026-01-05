# run_ppo.py
import os
import sys
import argparse
import numpy as np
import random
import torch

here = os.path.dirname(__file__)
sys.path.insert(0, here)

from config import Config
from Algorithm.original import FixedSchedulerHFL
from Algorithm.ppo_agent import PPOAgent, PPOBuffer


def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def _fix_dim(x, dim):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == dim:
        return x
    if x.size > dim:
        return x[:dim]
    pad = np.zeros(dim - x.size, dtype=np.float32)
    return np.concatenate([x, pad], axis=0)


def _ensure_csv_header(path, header=("episode", "steps", "return")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if (not os.path.exists(path)) or os.path.getsize(path) == 0:
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")


def _append_csv(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(",".join(str(x) for x in row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=os.path.join(here, 'IOnDQN_mnist.json'))
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--steps-per-episode', type=int, default=200)

    # PPO 超参
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lam', type=float, default=0.95)
    parser.add_argument('--clip-ratio', type=float, default=0.2)
    parser.add_argument('--pi-lr', type=float, default=3e-4)
    parser.add_argument('--vf-lr', type=float, default=1e-3)
    parser.add_argument('--train-pi-iters', type=int, default=80)
    parser.add_argument('--train-v-iters', type=int, default=80)
    parser.add_argument('--target-kl', type=float, default=0.01)

    # baseline 压缩（PPO 会覆盖每车 last_compress_cfg）
    parser.add_argument('--compress-method', type=str, default='topk')
    parser.add_argument('--compress-ratio', type=float, default=0.1)

    # 早停（可选）
    parser.add_argument('--target-acc', type=float, default=None)

    # ✅ episode return 保存文件
    parser.add_argument('--ep-log', type=str,
                        default=os.path.join(here, "results", "ppo_episode_return.csv"))

    args = parser.parse_args()
    cfg = Config(args.config)

    # ===============================================================
    # obs/act 维度：对齐 manager.build_ppo_state / decode_ppo_action
    # ===============================================================
    try:
        num_select_edge = int(getattr(cfg.css, 'num_select_edge', 4))
    except Exception:
        num_select_edge = 4
    try:
        num_select_vehicle = int(getattr(cfg.css, 'num_select_vehicle', 4))
    except Exception:
        num_select_vehicle = 4

    max_k = int(num_select_edge * num_select_vehicle)
    obs_dim = int(3 * max_k) + 1
    act_dim = int(1)

    print(f"[PPO Train] obs_dim={obs_dim}, act_dim={act_dim}, max_k={max_k}")

    # PPO Agent
    rl_device = "cuda" if getattr(cfg, "is_cuda", False) else "cpu"
    agent = PPOAgent(
        obs_dim=obs_dim,
        device=rl_device,
        clip_ratio=float(args.clip_ratio),
        pi_lr=float(args.pi_lr),
        vf_lr=float(args.vf_lr),
        train_pi_iters=int(args.train_pi_iters),
        train_v_iters=int(args.train_v_iters),
        target_kl=float(args.target_kl),
        hidden_sizes=(256, 256),
        seed=0,
    )

    ckpt_dir = os.path.join(here, 'results', 'ppo_ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)

    # ✅ 确保 episode return 日志表头
    _ensure_csv_header(args.ep_log, header=("episode", "steps", "return"))

    for ep in range(1, args.episodes + 1):
        print(f"\n========== Starting PPO Episode {ep} ==========")
        current_seed = 1000 + ep  # 基础种子 + 当前 episode 索引
        
        # 1. 设置 Python 标准库、Numpy 和 PyTorch 的全局种子
        # 这样 FixedSchedulerHFL 内部调用这些库生成随机数时会受影响
        random.seed(current_seed)
        np.random.seed(current_seed)
        torch.manual_seed(current_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(current_seed)
            
        # 2. 如果你的 Config 对象中有 seed 字段，也需要更新它
        # 很多仿真环境会读取 cfg.seed 来初始化自己的 RNG
        if hasattr(cfg, 'seed'):
            cfg.seed = current_seed

        fixed = FixedSchedulerHFL(cfg, tag=f"ep{ep}")

        # baseline compression（PPO per-client 会覆盖）
        fixed.compression = {
            "method": str(args.compress_method).lower(),
            "params": {"ratio": float(args.compress_ratio)}
        }

        # ✅ 让 manager.py 能 select_action 并写 _ppo_cache / last_ppo_reward
        fixed.ppo_agent = agent

        # 运行一整个 episode（必须在 original.py 中存 self.ppo_traj）
        fixed.run()

        traj = getattr(fixed, "ppo_traj", None)
        if traj is None or len(traj) == 0:
            raise RuntimeError("fixed.ppo_traj is empty")

        # =========================================================
        # ✅ episode return（累积奖励）写入文件
        # =========================================================
        ep_return = 0.0
        for item in traj:
            ep_return += _safe_float(item.get("reward", 0.0))
        _append_csv(args.ep_log, (ep, len(traj), ep_return))
        print(f"[PPO] Episode {ep}: steps={len(traj)}, return={ep_return:.6f} | log -> {args.ep_log}")

        # =========================================================
        # ✅ 用“真实边缘轮次数”作为 PPOBuffer.size
        # =========================================================
        actual_steps = len(traj)
        print(f"[PPO] actual rollout steps = {actual_steps}")

        ppo_buf = PPOBuffer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            size=actual_steps,
            gamma=float(args.gamma),
            lam=float(args.lam),
            device=rl_device,
        )
        for i, item in enumerate(traj):
            obs = _fix_dim(item.get("state", np.zeros(obs_dim)), obs_dim)
            act = _fix_dim(item.get("act", np.zeros(act_dim)), act_dim)
            rew = _safe_float(item.get("reward", 0.0))
            val = _safe_float(item.get("val", 0.0))
            logp = _safe_float(item.get("logp", 0.0))

            if "done" in item:
                done = _safe_float(item.get("done", 0.0))
            else:
                done = 1.0 if (i == len(traj) - 1) else 0.0

            ppo_buf.store(obs, act, rew, val, logp, done)

        # PPO Update
        ppo_buf.finish_path(last_val=0.0)
        info = agent.update(ppo_buf.get())

        print(f"[PPO Train] Episode {ep} updated. "
              f"loss_pi={info.get('loss_pi', 0.0):.6f}, loss_v={info.get('loss_v', 0.0):.6f}, "
              f"kl={info.get('kl', 0.0):.6f}, ent={info.get('entropy', 0.0):.6f}, "
              f"pi_iters={info.get('pi_iters', 0)}")

        # save
        ckpt_path = os.path.join(ckpt_dir, f'ppo_ckpt_episode_{ep}.pt')
        try:
            agent.save(ckpt_path)
        except Exception:
            
            torch.save(agent.state_dict(), ckpt_path)
        print(f"[PPO Train] Saved checkpoint: {ckpt_path}")



    print('\n[PPO Train] Training finished.')


if __name__ == '__main__':
    main()
