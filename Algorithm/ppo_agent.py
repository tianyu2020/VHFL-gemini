# ppo_agent.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(sizes, act=nn.Tanh, out_act=nn.Identity):
    layers = []
    for j in range(len(sizes) - 1):
        a = act if j < len(sizes) - 2 else out_act
        layers += [nn.Linear(sizes[j], sizes[j + 1]), a()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """
    Continuous-action PPO (single scalar action):
      - state: (obs_dim,)
      - action: scalar in (-inf, inf), squashed to (0, 1) by sigmoid [修改点]
    """
    def __init__(self, obs_dim, hidden_sizes=(256, 256)):
        super().__init__()

        # -------- Policy (Actor) --------
        self.pi_body = _mlp(
            [obs_dim] + list(hidden_sizes),
            act=nn.ReLU,
            out_act=nn.ReLU
        )
        self.mu_head = nn.Linear(hidden_sizes[-1], 1)

        # [修改点 1] 初始化策略网络的输出层，使其初始输出趋向于负值
        # 这样经过 Sigmoid 后，初始动作就会很小 (接近 0)
        # 例如: bias = -3.0, sigmoid(-3.0) ≈ 0.047
        with torch.no_grad():
            self.mu_head.weight.data.mul_(0.01) # 减小权重影响
            self.mu_head.bias.data.fill_(-3.0)  # 设置负偏置

        # global log-std (scalar)
        # 初始方差可以设小一点，防止初始随机探索一下子跳到 1.0 附近
        self.log_std = nn.Parameter(torch.tensor([-0.5])) 

        # -------- Value (Critic) --------
        self.v = _mlp(
            [obs_dim] + list(hidden_sizes) + [1],
            act=nn.ReLU,
            out_act=nn.Identity
        )

    def _distribution(self, obs):
        """
        Gaussian policy before sigmoid-squash
        """
        h = self.pi_body(obs)
        mu = self.mu_head(h)                  # shape: [B, 1]
        
        # 限制方差范围，保持训练稳定性
        std = torch.exp(self.log_std).clamp(1e-3, 2.0)
        return Normal(mu, std)

    def step(self, obs):
        """
        Sample action + value (used during interaction)
        """
        with torch.no_grad():
            dist = self._distribution(obs)
            a = dist.sample()                 # pre-sigmoid action (Gaussian)
            logp = dist.log_prob(a).sum(-1)   # scalar
            v = self.v(obs).squeeze(-1)
        return a, logp, v

    def act(self, obs):
        """
        Deterministic action (for evaluation)
        """
        a, _, _ = self.step(obs)
        return a


class PPOBuffer:
    """
    PPO trajectory buffer (unchanged, supports scalar action)
    """
    def __init__(self, obs_dim, act_dim, size, gamma=0.99, lam=0.95, device="cpu"):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)

        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size
        self.device = device

    def store(self, obs, act, rew, val, logp, done):
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.done_buf[self.ptr] = done
        self.ptr += 1

    def finish_path(self, last_val=0.0):
        """
        GAE-Lambda advantage estimation
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        adv = np.zeros_like(rews[:-1], dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rews) - 1)):
            delta = rews[t] + self.gamma * vals[t + 1] - vals[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae

        self.adv_buf[path_slice] = adv
        self.ret_buf[path_slice] = adv + self.val_buf[path_slice]
        self.path_start_idx = self.ptr

    def get(self):
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        # normalize advantage
        adv_mean, adv_std = np.mean(self.adv_buf), np.std(self.adv_buf) + 1e-8
        self.adv_buf = (self.adv_buf - adv_mean) / adv_std

        data = dict(
            obs=torch.as_tensor(self.obs_buf, device=self.device),
            act=torch.as_tensor(self.act_buf, device=self.device),
            ret=torch.as_tensor(self.ret_buf, device=self.device),
            adv=torch.as_tensor(self.adv_buf, device=self.device),
            logp=torch.as_tensor(self.logp_buf, device=self.device),
        )
        return data


class PPOAgent:
    """
    PPO agent that ONLY learns deadline (single scalar action)
    """
    def __init__(
        self,
        obs_dim,
        device="cpu",
        clip_ratio=0.2,
        pi_lr=3e-4,
        vf_lr=1e-3,
        train_pi_iters=80,
        train_v_iters=80,
        target_kl=0.01,
        hidden_sizes=(256, 256),
        seed=0,
        ent_coef=0.02
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.device = device
        self.act_dim = 1
        self.ent_coef = ent_coef # 保存熵系数

        self.ac = ActorCritic(
            obs_dim=obs_dim,
            hidden_sizes=hidden_sizes
        ).to(device)

        self.clip_ratio = clip_ratio
        self.train_pi_iters = train_pi_iters
        self.train_v_iters = train_v_iters
        self.target_kl = target_kl

        self.pi_optimizer = torch.optim.Adam(
            list(self.ac.pi_body.parameters()) +
            list(self.ac.mu_head.parameters()) +
            [self.ac.log_std],
            lr=pi_lr
        )
        self.vf_optimizer = torch.optim.Adam(
            self.ac.v.parameters(),
            lr=vf_lr
        )

    def select_action(self, obs_np):
        """
        Used during environment interaction
        Returns:
          a_sigmoid : scalar in (0, 1) [修改点: 使用 sigmoid]
          logp      : scalar
          v         : scalar
        """
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        a, logp, v = self.ac.step(obs)

        # [修改点 2] 使用 Sigmoid 将 Gaussian 输出映射到 (0, 1)
        a_sigmoid = torch.sigmoid(a)

        return (
            a_sigmoid.cpu().numpy(),    # shape: (1,)
            logp.cpu().numpy(),         # scalar
            v.cpu().numpy(),            # scalar
        )

    def update(self, data):
        obs, act, ret, adv, logp_old = (
            data["obs"], data["act"], data["ret"], data["adv"], data["logp"]
        )

        # [修改点 3] Sigmoid 的反函数 (Logit)，恢复高斯分布下的原始值 pre_sigmoid
        # y = sigmoid(x) -> x = log(y / (1-y))
        # 为了数值稳定性，先将 act 截断到 (eps, 1-eps)
        eps = 1e-6
        act = torch.clamp(act, eps, 1.0 - eps)
        pre_sigmoid = torch.log(act / (1.0 - act))

        for i in range(self.train_pi_iters):
            dist = self.ac._distribution(obs)
            
            # 计算原始高斯分布下的 log_prob
            logp = dist.log_prob(pre_sigmoid).sum(-1)

            ratio = torch.exp(logp - logp_old)
            clip_adv = torch.clamp(
                ratio, 1 - self.clip_ratio, 1 + self.clip_ratio
            ) * adv

            ent = dist.entropy().mean()
            loss_pi = -(torch.min(ratio * adv, clip_adv)).mean() - self.ent_coef * ent

            kl = (logp_old - logp).mean().item()
            
            self.pi_optimizer.zero_grad()
            loss_pi.backward()
            nn.utils.clip_grad_norm_(self.ac.parameters(), 5.0)
            self.pi_optimizer.step()

            if kl > 1.5 * self.target_kl:
                break

        for _ in range(self.train_v_iters):
            v = self.ac.v(obs).squeeze(-1)
            loss_v = ((v - ret) ** 2).mean()

            self.vf_optimizer.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(self.ac.parameters(), 5.0)
            self.vf_optimizer.step()

        return {
            "loss_pi": float(loss_pi.item()),
            "loss_v": float(loss_v.item()),
            "kl": float(kl),
            "entropy": float(ent),
            "pi_iters": int(i + 1),
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.ac.state_dict(), path)

    def load(self, path, map_location=None):
        sd = torch.load(path, map_location=map_location or self.device)
        self.ac.load_state_dict(sd)