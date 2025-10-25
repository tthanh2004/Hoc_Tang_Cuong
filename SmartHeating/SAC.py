# train_sac_building.py — log per-step chỉ các giá trị SAC
import os, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# ============== SEED & DEVICE ==============
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============== HẰNG SỐ MÔI TRƯỜNG ==============
R_IA = 0.5
C_I  = 5e7
A_w  = 0.001
TIME_STEP_SIZE = 3600
T_MIN, T_MAX = 20, 24
COMFORT_PENALTY = 10
PRICE_PENALTY   = 1
NOMINAL_HEAT_PUMP_POWER = 5000
BATTERY_CAPACITY = 10_000
BATTERY_EFF = 0.95
BATTERY_DEGRADATION_COEFF = 0.001

# ============== MÔI TRƯỜNG ==============
class BuildingExtended:
    def __init__(self, T_out, Solar, prices, dynamic=True, eval=False):
        self.eval = eval; self.dynamic = dynamic
        self.T_out  = np.asarray(T_out, dtype=float)
        self.Solar  = np.asarray(Solar, dtype=float)
        self.prices = np.asarray(prices, dtype=float)
        self.total_steps = len(self.T_out)
        self.reset()

    def heat_pump_power(self, phi_e):
        return phi_e * (0.0606 * self.ambient_temperature + 2.612)

    def step(self, action):
        x_t = np.clip(action[0], 0.0, 1.0)
        e_t = np.clip(action[1], -1.0, 1.0)
        if self.T_in >= T_MAX: x_t = 0.0

        phi_e = NOMINAL_HEAT_PUMP_POWER * x_t
        phi_heat = self.heat_pump_power(phi_e)

        delta_T = (1/(R_IA*C_I))*(self.ambient_temperature - self.T_in) \
                  + phi_heat/C_I + A_w*self.sun_power/C_I
        self.T_in += delta_T * TIME_STEP_SIZE

        energy_change = e_t * BATTERY_CAPACITY * BATTERY_EFF / 24
        self.SOE = np.clip(self.SOE + energy_change / BATTERY_CAPACITY, 0, 1)

        reward = self._reward(x_t, e_t)

        self.time += 1
        if self.dynamic and self.time < self.total_steps:
            self.ambient_temperature = self.T_out[self.time]
            self.sun_power = self.Solar[self.time]
            self.price = self.prices[self.time]
        if self.time >= self.total_steps:
            self.done = True

        TOD = self.time % 24
        state = [self.T_in, self.ambient_temperature, self.sun_power, self.price, self.SOE, TOD]
        return state, reward, self.done

    def _reward(self, x_t, e_t):
        penalty = max(0, self.T_in - T_MAX) + max(0, T_MIN - self.T_in)
        penalty *= COMFORT_PENALTY
        cost = x_t * PRICE_PENALTY * NOMINAL_HEAT_PUMP_POWER / 1000 * self.price * TIME_STEP_SIZE / 3600
        battery_penalty = abs(e_t) * BATTERY_DEGRADATION_COEFF * TIME_STEP_SIZE
        return -cost - penalty - battery_penalty

    def reset(self):
        self.T_in = 21.0; self.SOE = 0.5; self.time = 0; self.done = False
        self.ambient_temperature = self.T_out[0]
        self.sun_power = self.Solar[0]
        self.price = self.prices[0]
        TOD = self.time % 24
        return [self.T_in, self.ambient_temperature, self.sun_power, self.price, self.SOE, TOD]

# ============== REPLAY BUFFER ==============
class ReplayBuffer:
    def __init__(self, capacity=200_000):
        self.capacity = capacity; self.buffer = []; self.pos = 0
    def push(self, s,a,r,s2,d):
        if len(self.buffer) < self.capacity: self.buffer.append(None)
        self.buffer[self.pos] = (s,a,r,s2,d)
        self.pos = (self.pos + 1) % self.capacity
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s,a,r,s2,d = map(np.stack, zip(*batch))
        to_t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        return to_t(s), to_t(a), to_t(r), to_t(s2), to_t(d)
    def __len__(self): return len(self.buffer)

# ============== MẠNG ==============
LOG_SIG_MAX, LOG_SIG_MIN, EPS = 2, -20, 1e-6

def mlp(sizes, act=nn.ReLU):
    layers=[]
    for i in range(len(sizes)-1):
        layers.append(nn.Linear(sizes[i], sizes[i+1]))
        if i < len(sizes)-2: layers.append(act())
    return nn.Sequential(*layers)

class Actor(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.backbone = mlp([s_dim,256,256]).to(device)
        self.mu = nn.Linear(256,a_dim).to(device)
        self.log_std = nn.Linear(256,a_dim).to(device)
    def forward(self, s):
        h = self.backbone(s)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), LOG_SIG_MIN, LOG_SIG_MAX)
        std = log_std.exp()
        dist = Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        logp = dist.log_prob(z) - torch.log(1 - a.pow(2) + EPS)
        return a, logp.sum(-1, keepdim=True)
    def act(self, s_np):
        with torch.no_grad():
            s = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(0)
            a, _ = self.forward(s)
            return a.squeeze(0).cpu().numpy()

class Critic(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.q1 = mlp([s_dim+a_dim,256,256,1]).to(device)
        self.q2 = mlp([s_dim+a_dim,256,256,1]).to(device)
    def forward(self, s,a):
        sa = torch.cat([s,a], dim=-1)
        return self.q1(sa), self.q2(sa)

# ============== SAC CORE ==============
class SAC:
    def __init__(self, s_dim, a_dim, gamma=0.99, tau=0.005, lr=3e-4):
        self.actor = Actor(s_dim,a_dim)
        self.critic = Critic(s_dim,a_dim)
        self.critic_tgt = Critic(s_dim,a_dim)
        self.critic_tgt.load_state_dict(self.critic.state_dict())
        self.opt_actor  = torch.optim.Adam(self.actor.parameters(),  lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(a_dim)
        self.gamma, self.tau = gamma, tau

    def alpha(self): return self.log_alpha.exp()

    def update(self, buf, batch_size=256):
        """Trả về dict số liệu SAC để log."""
        if len(buf) < batch_size:
            return None
        s,a,r,s2,d = buf.sample(batch_size)
        r = r.unsqueeze(1); d = d.unsqueeze(1)

        # --- Critic update ---
        with torch.no_grad():
            a2, logp2 = self.actor.forward(s2)
            q1_t, q2_t = self.critic_tgt(s2, a2)
            target = r + (1 - d) * self.gamma * (torch.min(q1_t, q2_t) - self.alpha() * logp2)
        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(); critic_loss.backward(); self.opt_critic.step()

        # --- Actor update ---
        a_pi, logp = self.actor.forward(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        actor_loss = (self.alpha() * logp - torch.min(q1_pi, q2_pi)).mean()
        self.opt_actor.zero_grad(); actor_loss.backward(); self.opt_actor.step()

        # --- Temperature update ---
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad(); alpha_loss.backward(); self.opt_alpha.step()

        # --- Soft update target critics ---
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        # thống kê để log
        stats = {
            "alpha": float(self.alpha().item()),
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "alpha_loss": float(alpha_loss.detach().cpu().item()),
            "q1_mean": float(q1.detach().cpu().mean().item()),
            "q2_mean": float(q2.detach().cpu().mean().item()),
            "logp_mean": float(logp.detach().cpu().mean().item()),
        }
        return stats

# ============== DATA UTILS ==============
def load_or_synthesize():
    try:
        weather_df = pd.read_csv('data/ninja_weather_46.8657_2.0898_uncorrected.csv', comment='#')
        price_df   = pd.read_csv('data/UnitedKingdom.csv')
        T_full     = weather_df['t2m'].astype(float).to_numpy()
        Solar_full = weather_df['swgdn'].astype(float).to_numpy()
        Price_full = (price_df['Price (EUR/MWhe)'].astype(float).to_numpy()) / 1000.0
    except Exception as e:
        print("⚠️ Không đọc được dữ liệu thực, sinh dữ liệu giả lập. Lý do:", e)
        HOURS = 24*90; t = np.arange(HOURS)
        T_full     = 15 + 10*np.sin(2*math.pi*(t%24)/24 - 1.0)
        Solar_full = np.clip(800*np.sin(2*math.pi*((t%24)-6)/12), 0, 900)
        Price_full = 0.12 + 0.18*(((t%24)>=17) & ((t%24)<=21)) + 0.05*np.sin(2*math.pi*(t%24)/24)
    mask = (~np.isnan(T_full)) & (~np.isnan(Solar_full))
    T_full, Solar_full = T_full[mask], Solar_full[mask]
    L = min(len(T_full), len(Solar_full), len(Price_full))
    T_full, Solar_full, Price_full = T_full[:L], Solar_full[:L], Price_full[:L]
    Price_full = np.clip(Price_full, 0.0, np.percentile(Price_full, 99))
    Solar_full = np.clip(Solar_full, 0.0, 1000.0)
    return T_full, Solar_full, Price_full

def make_env_window(T_full, Solar_full, Price_full, start_idx, ep_hours):
    T_out  = T_full[start_idx:start_idx+ep_hours]
    Solar  = Solar_full[start_idx:start_idx+ep_hours]
    Price  = Price_full[start_idx:start_idx+ep_hours]
    return BuildingExtended(T_out=T_out, Solar=Solar, prices=Price, dynamic=True)

# ============== TRAIN LOOP (LOG PER-STEP, CHỈ CÁC GIÁ TRỊ SAC) ==============
def main():
    EP_HOURS = 24*7
    EPISODES = 50
    BATCH_SIZE = 256
    UPDATE_AFTER = 1000
    UPDATE_EVERY = 50
    UPDATES_PER_CALL = 1

    T_full, Solar_full, Price_full = load_or_synthesize()
    MAX_START = len(T_full) - EP_HOURS
    assert MAX_START > 0, "Dữ liệu không đủ dài cho EP_HOURS."

    agent = SAC(s_dim=6, a_dim=2)
    replay = ReplayBuffer(200_000)

    logs = []
    total_steps = 0
    last_stats = None  # lưu stats gần nhất từ update()

    for ep in range(EPISODES):
        start = np.random.randint(0, MAX_START)
        env = make_env_window(T_full, Solar_full, Price_full, start, EP_HOURS)

        s = env.reset()
        ep_ret = 0.0
        done = False

        while not done:
            a_model = agent.actor.act(s)
            action_x = float((a_model[0] + 1.0) * 0.5)
            action_e = float(np.clip(a_model[1], -1, 1))
            s2, r, done = env.step(np.array([action_x, action_e], dtype=np.float32))

            replay.push(s, a_model, r, s2, float(done))
            ep_ret += r
            total_steps += 1

            # update theo lịch
            if len(replay) >= UPDATE_AFTER and (total_steps % UPDATE_EVERY == 0):
                for _ in range(UPDATES_PER_CALL):
                    stats = agent.update(replay, batch_size=BATCH_SIZE)
                    if stats is not None:
                        last_stats = stats

            # log per-step (nếu chưa có stats ở bước này -> NaN)
            logs.append({
                "epoch": ep,
                "step": int(env.time - 1 if env.time > 0 else 0),
                "T_in": s[0], "T_out": s[1], "Solar": s[2], "Price": s[3],
                "SOE": s[4], "TOD": s[5],
                "action_x": action_x, "action_e": action_e,
                "reward": r, "return": ep_ret,
                "alpha": (np.nan if last_stats is None else last_stats["alpha"]),
                "actor_loss": (np.nan if last_stats is None else last_stats["actor_loss"]),
                "critic_loss": (np.nan if last_stats is None else last_stats["critic_loss"]),
                "alpha_loss": (np.nan if last_stats is None else last_stats["alpha_loss"]),
                "q1_mean": (np.nan if last_stats is None else last_stats["q1_mean"]),
                "q2_mean": (np.nan if last_stats is None else last_stats["q2_mean"]),
                "logp_mean": (np.nan if last_stats is None else last_stats["logp_mean"]),
            })

            s = s2

        if (ep+1) % 5 == 0:
            print(f"Episode {ep+1:3d}/{EPISODES} | Return: {ep_ret:9.2f} | alpha={agent.alpha().item():.3f}")

    # lưu CSV
    os.makedirs("trainingsave", exist_ok=True)
    cols = ["epoch","step","T_in","T_out","Solar","Price","SOE","TOD",
            "action_x","action_e","reward","return",
            "alpha","actor_loss","critic_loss","alpha_loss","q1_mean","q2_mean","logp_mean"]
    pd.DataFrame(logs, columns=cols).to_csv("trainingsave/sac_training_log.csv", index=False)
    print("✅ Đã lưu trainingsave/sac_training_log.csv")
    # LƯU ACTOR ĐỂ ĐÁNH GIÁ
    os.makedirs("trainingsave", exist_ok=True)
    torch.save(agent.actor.state_dict(), "trainingsave/sac_actor.pth")
    print("💾 Đã lưu SAC actor: trainingsave/sac_actor.pth")


if __name__ == "__main__":
    main()
