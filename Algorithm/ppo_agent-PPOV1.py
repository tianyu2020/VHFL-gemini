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
    Continuous-action PPO:
      - state: (obs_dim,)
      - action: (act_dim,) in [-1, 1] after tanh squash
    """
    def __init__(self, obs_dim, act_dim, hidden_sizes=(256, 256)):
        super().__init__()
        self.pi_body = _mlp([obs_dim] + list(hidden_sizes), act=nn.ReLU, out_act=nn.ReLU)
        self.mu_head = nn.Linear(hidden_sizes[-1], act_dim)
        # log_std as parameter (global per-dim)
        self.log_std = nn.Parameter(-0.5 * torch.ones(act_dim))

        self.v = _mlp([obs_dim] + list(hidden_sizes) + [1], act=nn.ReLU, out_act=nn.Identity)

    def _distribution(self, obs):
        h = self.pi_body(obs)
        mu = self.mu_head(h)
        std = torch.exp(self.log_std).clamp(1e-3, 2.0)
        return Normal(mu, std)

    def step(self, obs):
        with torch.no_grad():
            dist = self._distribution(obs)
            a = dist.sample()
            logp = dist.log_prob(a).sum(-1)
            v = self.v(obs).squeeze(-1)
        return a, logp, v

    def act(self, obs):
        a, _, _ = self.step(obs)
        return a

class PPOBuffer:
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
        GAE-Lambda advantage and rewards-to-go return.
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        adv = np.zeros_like(rews[:-1], dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rews) - 1)):
            delta = rews[t] + self.gamma * vals[t + 1] * (1 - 0.0) - vals[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
        self.adv_buf[path_slice] = adv
        self.ret_buf[path_slice] = adv + self.val_buf[path_slice]

        self.path_start_idx = self.ptr

    def get(self):
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        adv_mean = np.mean(self.adv_buf)
        adv_std = np.std(self.adv_buf) + 1e-8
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
    def __init__(
        self,
        obs_dim,
        act_dim,
        device="cpu",
        clip_ratio=0.2,
        pi_lr=3e-4,
        vf_lr=1e-3,
        train_pi_iters=80,
        train_v_iters=80,
        target_kl=0.01,
        hidden_sizes=(256, 256),
        seed=0,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.device = device
        self.ac = ActorCritic(obs_dim, act_dim, hidden_sizes=hidden_sizes).to(device)

        self.clip_ratio = clip_ratio
        self.train_pi_iters = train_pi_iters
        self.train_v_iters = train_v_iters
        self.target_kl = target_kl

        self.pi_optimizer = torch.optim.Adam(
            list(self.ac.pi_body.parameters()) + list(self.ac.mu_head.parameters()) + [self.ac.log_std],
            lr=pi_lr
        )
        self.vf_optimizer = torch.optim.Adam(self.ac.v.parameters(), lr=vf_lr)

    def select_action(self, obs_np):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        a, logp, v = self.ac.step(obs)
        # squash to [-1, 1] with tanh (stable bounded action)
        a_tanh = torch.tanh(a)
        return a_tanh.cpu().numpy(), logp.cpu().numpy(), v.cpu().numpy()

    def update(self, data):
        obs, act, ret, adv, logp_old = data["obs"], data["act"], data["ret"], data["adv"], data["logp"]

        # In training, act is already tanh-squashed. To compute logp, we approximate by inverse-tanh.
        # For stability, clamp.
        eps = 1e-6
        act_clamp = torch.clamp(act, -1 + eps, 1 - eps)
        pre_tanh = 0.5 * torch.log((1 + act_clamp) / (1 - act_clamp))  # atanh

        pi_info = {}
        for i in range(self.train_pi_iters):
            dist = self.ac._distribution(obs)
            logp = dist.log_prob(pre_tanh).sum(-1)

            ratio = torch.exp(logp - logp_old)
            clip_adv = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
            loss_pi = -(torch.min(ratio * adv, clip_adv)).mean()

            kl = (logp_old - logp).mean().item()
            ent = dist.entropy().sum(-1).mean().item()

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

        pi_info.update({
            "loss_pi": float(loss_pi.item()),
            "loss_v": float(loss_v.item()),
            "kl": float(kl),
            "entropy": float(ent),
            "pi_iters": int(i + 1),
        })
        return pi_info

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.ac.state_dict(), path)

    def load(self, path, map_location=None):
        sd = torch.load(path, map_location=map_location or self.device)
        self.ac.load_state_dict(sd)
