# trpo_train_building_full_log.py
import os, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.distributions import Normal
from building_extended import BuildingExtended

# ============ (0) DỮ LIỆU ============
weather_df = pd.read_csv('data/ninja_weather_46.8657_2.0898_uncorrected.csv', comment='#')
T_out_all  = weather_df['t2m'].values[:]
Solar_all  = weather_df['swgdn'].values[:]
price_df   = pd.read_csv('data/UnitedKingdom.csv')
prices_all = price_df['Price (EUR/MWhe)'].astype(float).values[:] / 1000.0  # EUR/kWh

total_hours = (len(T_out_all) // 24) * 24
T_out_all, Solar_all, prices_all = T_out_all[:total_hours], Solar_all[:total_hours], prices_all[:total_hours]
NUM_DAYS = len(T_out_all) // 24
DAY_LEN  = 24

# ============ (1) MẠNG ============ 
state_dim, action_dim = 6, 2
device = torch.device("cpu")

class PolicyNet(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(s_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.mean = nn.Linear(64, a_dim)
        self.log_std = nn.Parameter(torch.zeros(a_dim) - 0.5)
    def forward(self, x):
        z = self.fc(x)
        return self.mean(z), torch.exp(self.log_std)

class ValueNet(nn.Module):
    def __init__(self, s_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(s_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.fc(x).squeeze(-1)

policy = PolicyNet(state_dim, action_dim).to(device)
value  = ValueNet(state_dim).to(device)
value_optim = optim.Adam(value.parameters(), lr=3e-4)

# ============ (2) THAM SỐ ============
GAMMA = 0.99
DELTA = 0.02
BACKTRACK_COEFF = 0.8
BACKTRACK_ITERS = 10
CG_ITERS = 10
EPOCHS = 92
EPISODES_PER_EPOCH = 4
ENTROPY_COEF = 1e-3

# ============ (3) HÀM HỖ TRỢ ============
def flat_params(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()])

def set_params(model, new_params):
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(new_params[idx:idx+n].view_as(p))
        idx += n

def conjugate_gradient(Avp_fn, b, iters=CG_ITERS, tol=1e-10):
    x = torch.zeros_like(b)
    r, p = b.clone(), b.clone()
    rr = r @ r
    for _ in range(iters):
        Ap = Avp_fn(p)
        alpha = rr / (p @ Ap + 1e-10)
        x += alpha * p
        r -= alpha * Ap
        rr_new = r @ r
        if rr_new.sqrt() < tol: break
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x

@torch.no_grad()
def returns_from_episodes(all_rewards, ep_lengths, gamma=GAMMA, device=torch.device("cpu")):
    out = []
    idx = 0
    for L in ep_lengths:
        G = 0.0
        ep_ret = [0.0] * L
        for t in range(L - 1, -1, -1):
            G = all_rewards[idx + t] + gamma * G
            ep_ret[t] = G
        out += ep_ret
        idx += L
    return torch.tensor(out, dtype=torch.float32, device=device)

# ============ (4) LOG & MODEL ============
save_dir = "trainingsave"
os.makedirs(save_dir, exist_ok=True)
all_logs = []

# ============ (5) TRAIN ============
for epoch in range(1, EPOCHS + 1):
    batch_states, batch_actions, batch_rewards, batch_logp_old = [], [], [], []
    ep_lens, ep_returns = [], []

    for ep in range(EPISODES_PER_EPOCH):
        day_idx = ((epoch - 1) * EPISODES_PER_EPOCH + ep) % NUM_DAYS
        start, end = day_idx * 24, (day_idx + 1) * 24

        env = BuildingExtended(
            T_out=T_out_all[start:end],
            Solar=Solar_all[start:end],
            prices=prices_all[start:end],
            dynamic=True
        )

        state = np.array(env.reset(), dtype=np.float32)
        ep_rewards = []
        step = 0

        while True:
            s_t = torch.from_numpy(state).unsqueeze(0).to(device)
            mean, std = policy(s_t)
            dist = Normal(mean, std)
            a_sample = dist.sample()
            a_np = a_sample.squeeze(0).detach().cpu().numpy()
            a_np[0] = np.clip(a_np[0], 0.0, 1.0)
            a_np[1] = np.clip(a_np[1], -1.0, 1.0)

            a_clip_t = torch.from_numpy(a_np).float().unsqueeze(0).to(device)
            logp_old = dist.log_prob(a_clip_t).sum(dim=-1).item()

            next_state, reward, done = env.step(a_np)
            batch_states.append(state.copy())
            batch_actions.append(a_np.copy())
            batch_rewards.append(reward)
            batch_logp_old.append(logp_old)
            ep_rewards.append(reward)

            state = np.array(next_state, dtype=np.float32)
            step += 1
            if done:
                ep_returns.append(sum(ep_rewards))
                ep_lens.append(len(ep_rewards))
                break

    # ---- Chuẩn bị dữ liệu ----
    states   = torch.tensor(np.array(batch_states), dtype=torch.float32, device=device)
    actions  = torch.tensor(np.array(batch_actions), dtype=torch.float32, device=device)
    old_logp = torch.tensor(np.array(batch_logp_old), dtype=torch.float32, device=device)

    returns = returns_from_episodes(batch_rewards, ep_lens, GAMMA, device)
    with torch.no_grad():
        values = value(states)
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    # ---- TRPO Update ----
    mean, std = policy(states)
    dist = Normal(mean, std)
    logp_new = dist.log_prob(actions).sum(dim=-1)
    ratio = torch.exp(logp_new - old_logp)
    entropy = dist.entropy().sum(dim=-1).mean()
    surrogate = -(ratio * advantages).mean() - ENTROPY_COEF * entropy
    g = torch.autograd.grad(surrogate, policy.parameters())
    g = torch.cat([v.reshape(-1) for v in g])

    with torch.no_grad():
        old_mean, old_std = policy(states)
    old_dist = Normal(old_mean.detach(), old_std.detach())

    def hvp(v):
        mean_new, std_new = policy(states)
        new_dist = Normal(mean_new, std_new)
        kl = torch.distributions.kl_divergence(old_dist, new_dist).mean()
        grads_kl = torch.autograd.grad(kl, policy.parameters(), create_graph=True)
        flat_grad = torch.cat([t.reshape(-1) for t in grads_kl])
        kl_v = (flat_grad * v).sum()
        hv = torch.autograd.grad(kl_v, policy.parameters())
        hv = torch.cat([h.contiguous().view(-1) for h in hv])
        return hv + 0.1 * v

    step_dir = conjugate_gradient(hvp, g)
    sHs = step_dir @ hvp(step_dir)
    step_size = torch.sqrt(2 * DELTA / (sHs + 1e-10))
    full_step = step_size * step_dir

    old_params = flat_params(policy)
    accepted, kl_val = False, torch.tensor(0.0)
    for j in range(BACKTRACK_ITERS):
        new_params = old_params + (BACKTRACK_COEFF ** j) * full_step
        set_params(policy, new_params)
        mean_new, std_new = policy(states)
        new_dist = Normal(mean_new, std_new)
        new_logp = new_dist.log_prob(actions).sum(dim=-1)
        new_ratio = torch.exp(new_logp - old_logp)
        new_surrogate = -(new_ratio * advantages).mean() - ENTROPY_COEF * new_dist.entropy().sum(dim=-1).mean()
        kl_val = torch.distributions.kl_divergence(old_dist, new_dist).mean()
        if kl_val <= DELTA and new_surrogate < surrogate:
            accepted = True
            break
        else:
            set_params(policy, old_params)

    # ---- Value update ----
    v_loss = nn.MSELoss()(value(states), returns)
    value_optim.zero_grad()
    v_loss.backward()
    value_optim.step()

    # ---- Ghi log toàn bộ step ----
    for i in range(len(states)):
        s = states[i].cpu().numpy()
        all_logs.append({
            "epoch": epoch,
            "step": i,
            "T_in": s[0], "T_out": s[1], "Solar": s[2], "Price": s[3],
            "SOE": s[4], "TOD": s[5],
            "action_x": actions[i, 0].item(),
            "action_e": actions[i, 1].item(),
            "reward": batch_rewards[i],
            "return": returns[i].item(),
            "advantage": advantages[i].item(),
            "value": values[i].item(),
            "accepted": int(accepted),
            "KL": kl_val.item(),
            "Vloss": v_loss.item()
        })

    print(f"[Epoch {epoch:02d}] KL={kl_val.item():.5f} J={np.mean(ep_returns):.3f} Accepted={accepted}")

# ============ (6) LƯU ============
log_path = os.path.join(save_dir, "trpo_training_log.csv")
pd.DataFrame(all_logs).to_csv(log_path, index=False, encoding="utf-8-sig")

print(f"✅ Đã lưu toàn bộ log tại: {log_path}")
print(f"✅ Đã lưu model tại: {save_dir}/")
# LƯU MÔ HÌNH TRPO
os.makedirs(save_dir, exist_ok=True)
torch.save(policy.state_dict(), os.path.join(save_dir, "trpo_policy.pth"))
torch.save(value.state_dict(),  os.path.join(save_dir, "trpo_value.pth"))
print("💾 Đã lưu: trainingsave/trpo_policy.pth & trainingsave/trpo_value.pth")
print("✅ Hoàn tất training TRPO.")