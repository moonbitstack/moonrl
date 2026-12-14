"""Generate PyTorch 2.11.0 / NumPy 2.4.4 reference values for ai/moonrl differential tests."""
import json
import numpy as np
import torch

# 1. GAE advantages & returns (T=4, gamma=0.99, lam=0.95)
rewards = [1.0, 1.0, 0.5, 1.0]
values = [0.5, 0.8, 1.2, 0.9]
dones = [False, False, False, True]
next_val = 0.0
gamma = 0.99
lam = 0.95
adv = [0.0] * 4
gae = 0.0
for t in reversed(range(4)):
    nv = 0.0 if dones[t] else (next_val if t == 3 else values[t + 1])
    mask = 0.0 if dones[t] else 1.0
    delta = rewards[t] + gamma * nv * mask - values[t]
    gae = delta + gamma * lam * mask * gae
    adv[t] = gae
returns = [adv[i] + values[i] for i in range(4)]

# 2. PPO clipped surrogate loss
logp_new = torch.tensor([-0.5, -0.8, -0.3, -1.2], dtype=torch.float64)
logp_old = torch.tensor([-0.6, -0.7, -0.5, -1.0], dtype=torch.float64)
adv_t = torch.tensor([1.2, -0.8, 0.5, -1.5], dtype=torch.float64)
ratio = torch.exp(logp_new - logp_old)
surr1 = ratio * adv_t
surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
ppo_loss = -torch.min(surr1, surr2).mean()

# 3. IQL expectile loss (tau = 0.7)
u = torch.tensor([1.0, -2.0, 0.5, -0.5], dtype=torch.float64)
tau = 0.7
weight = torch.where(u >= 0, tau, 1.0 - tau)
iql_loss = (weight * (u ** 2)).mean()

print(json.dumps({
    "gae_adv": adv,
    "gae_ret": returns,
    "ppo_loss": float(ppo_loss.item()),
    "iql_loss": float(iql_loss.item()),
}, indent=2))
