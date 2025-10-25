# ddpg_train_building.py
import os, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from building_extended import BuildingExtended  # dùng đúng môi trường của bạn

# =======================
# Cấu hình & siêu tham số
# =======================
DEVICE = torch.device("cpu")
SEED   = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

GAMMA = 0.99
TAU   = 0.005               # hệ số soft update
LR_ACTOR  = 3e-4
LR_CRITIC = 3e-4
BATCH_SIZE = 64
BUFFER_CAP  = 200_000
EPISODES    = 96            # số ngày huấn luyện (mỗi ep = 24h)
MAX_STEPS_PER_EP = 24
WARMUP_STEPS = 1000         # số bước đầu dùng hành động ngẫu nhiên
EXP_NOISE_STD = 0.15        # độ lệch chuẩn nhiễu (Gaussian)

LOG_DIR = "trainingsave"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_CSV = os.path.join(LOG_DIR, "ddpg_training_log.csv")
ACTOR_PATH = os.path.join(LOG_DIR, "actor.pth")

# ============
# ReplayBuffer
# ============
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.S  = np.zeros((capacity, 6), dtype=np.float32)
        self.A  = np.zeros((capacity, 2), dtype=np.float32)
        self.R  = np.zeros((capacity, 1), dtype=np.float32)
        self.SN = np.zeros((capacity, 6), dtype=np.float32)
        self.D  = np.zeros((capacity, 1), dtype=np.float32)

    def push(self, s, a, r, sn, d):
        self.S[self.ptr]  = s
        self.A[self.ptr]  = a
        self.R[self.ptr]  = r
        self.SN[self.ptr] = sn
        self.D[self.ptr]  = d
        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch):
        idx = np.random.randint(0, self.size, size=batch)
        S  = torch.from_numpy(self.S[idx]).to(DEVICE)
        A  = torch.from_numpy(self.A[idx]).to(DEVICE)
        R  = torch.from_numpy(self.R[idx]).to(DEVICE)
        SN = torch.from_numpy(self.SN[idx]).to(DEVICE)
        D  = torch.from_numpy(self.D[idx]).to(DEVICE)
        return S, A, R, SN, D

    def __len__(self):
        return self.size

# ============
# Actor & Critic
# ============
class Actor(nn.Module):
    """ μ(s) → a_det trong [-1,1]^2 ; sẽ map thành miền env: x∈[0,1], e∈[-1,1] """
    def __init__(self, s_dim=6, a_dim=2, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, a_dim)
        )
    def forward(self, s):
        return torch.tanh(self.net(s))  # [-1,1]^2

class Critic(nn.Module):
    """ Q(s,a) """
    def __init__(self, s_dim=6, a_dim=2, hidden=256):
        super().__init__()
        self.q = nn.Sequential(
            nn.Linear(s_dim + a_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, s, a):
        return self.q(torch.cat([s, a], dim=-1))

# =============
# DDPG Agent
# =============
class DDPG:
    def __init__(self, s_dim=6, a_dim=2):
        self.actor   = Actor(s_dim, a_dim).to(DEVICE)
        self.actor_t = Actor(s_dim, a_dim).to(DEVICE)
        self.critic  = Critic(s_dim, a_dim).to(DEVICE)
        self.critic_t= Critic(s_dim, a_dim).to(DEVICE)

        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())

        self.opt_actor  = torch.optim.Adam(self.actor.parameters(),  lr=LR_ACTOR)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

        self.replay = ReplayBuffer(BUFFER_CAP)
        self.total_steps = 0

    # ----- chỉ lưu Actor để suy luận/đánh giá -----
    def save_actor(self, path=ACTOR_PATH):
        torch.save(self.actor.state_dict(), path)

    @torch.no_grad()
    def select_action(self, state, explore=True):
        """Trả về:
           - a_policy ∈ [-1,1]^2 (đầu ra actor)
           - a_env sau khi map + noise và clip: x∈[0,1], e∈[-1,1]
        """
        s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        a_policy = self.actor(s).squeeze(0).cpu().numpy()  # [-1,1]^2

        # Map sang miền env
        x = (a_policy[0] + 1.0) / 2.0
        e = a_policy[1]

        if explore:
            noise = np.random.normal(0, EXP_NOISE_STD, size=2)
            x = x + 0.5 * noise[0]   # giảm biên độ noise cho x
            e = e + noise[1]

        x = float(np.clip(x, 0.0, 1.0))
        e = float(np.clip(e, -1.0, 1.0))
        a_env = np.array([x, e], dtype=np.float32)
        return a_policy.astype(np.float32), a_env

    def train_step(self):
        if len(self.replay) < BATCH_SIZE:
            return None, None

        S, A, R, SN, D = self.replay.sample(BATCH_SIZE)

        # ----- Critic update -----
        with torch.no_grad():
            a_next = self.actor_t(SN)
            x_next = (a_next[:, 0:1] + 1.0) / 2.0
            e_next = a_next[:, 1:2]
            a_next_mapped = torch.cat([x_next, e_next], dim=1).clamp(min=-1.0, max=1.0)
            q_next = self.critic_t(SN, a_next_mapped)
            y = R + (1.0 - D) * GAMMA * q_next

        q = self.critic(S, A)
        critic_loss = F.mse_loss(q, y)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        self.opt_critic.step()

        # ----- Actor update (maximize Q(s, μ(s))) -----
        a_det = self.actor(S)
        x_det = (a_det[:, 0:1] + 1.0) / 2.0
        e_det = a_det[:, 1:2]
        a_det_mapped = torch.cat([x_det, e_det], dim=1).clamp(min=-1.0, max=1.0)
        actor_loss = - self.critic(S, a_det_mapped).mean()

        self.opt_actor.zero_grad()
        actor_loss.backward()
        self.opt_actor.step()

        # ----- Soft update targets -----
        with torch.no_grad():
            for p, tp in zip(self.actor.parameters(), self.actor_t.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)
            for p, tp in zip(self.critic.parameters(), self.critic_t.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)

        return critic_loss.item(), actor_loss.item()

# =======================
# Tải dữ liệu (một năm)
# =======================
def load_series():
    weather_df = pd.read_csv('data/ninja_weather_46.8657_2.0898_uncorrected.csv', comment='#')
    T_out_all  = weather_df['t2m'].values[:]     # theo giờ
    Solar_all  = weather_df['swgdn'].values[:]
    price_df   = pd.read_csv('data/UnitedKingdom.csv')
    prices_all = price_df['Price (EUR/MWhe)'].astype(float).values[:] / 1000.0  # EUR/kWh

    # cắt bội số 24 để chia ngày
    total_hours = (len(T_out_all) // 24) * 24
    T_out_all   = T_out_all[:total_hours]
    Solar_all   = Solar_all[:total_hours]
    prices_all  = prices_all[:total_hours]
    num_days = len(T_out_all) // 24

    print("Len(weather) =", len(T_out_all), " Len(solar) =", len(Solar_all), " Len(price) =", len(prices_all))
    print("NUM_DAYS =", num_days)      # mong đợi 365
    assert len(T_out_all) % 24 == 0
    assert len(Solar_all)  == len(T_out_all) == len(prices_all)
    return T_out_all, Solar_all, prices_all, num_days

# =======================
# Huấn luyện
# =======================
def train_ddpg():
    T_out_all, Solar_all, prices_all, NUM_DAYS = load_series()
    agent = DDPG(s_dim=6, a_dim=2)

    print("🆕 Bắt đầu huấn luyện mới (actor-only, không checkpoint).")

    # khởi tạo file log 1 lần (ghi dần)
    if os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    columns = [
        "episode","step",
        "T_in","T_out","Solar","Price","SOE","TOD",
        "action_policy_x","action_policy_e",
        "action_env_x","action_env_e",
        "reward","critic_loss","actor_loss",
        "episode_total_reward","episode_length"
    ]
    pd.DataFrame(columns=columns).to_csv(LOG_CSV, index=False, encoding="utf-8-sig")

    for ep in range(1, EPISODES + 1):
        # lấy đúng 1 ngày 24h theo thứ tự; nếu vượt, vòng lại
        day_idx = (ep - 1) % NUM_DAYS
        s_idx = day_idx * 24
        e_idx = s_idx + 24

        env = BuildingExtended(
            T_out = T_out_all[s_idx:e_idx],
            Solar = Solar_all[s_idx:e_idx],
            prices= prices_all[s_idx:e_idx],
            dynamic=True
        )
        state = np.array(env.reset(), dtype=np.float32)
        done = False
        step = 0
        ep_reward_sum = 0.0

        while not done and step < MAX_STEPS_PER_EP:
            explore = (agent.total_steps < WARMUP_STEPS)
            a_policy, a_env = agent.select_action(state, explore=explore)

            next_state, reward, done = env.step(a_env)

            # lưu vào replay (hành động phải dùng đúng action_env đã áp vào env)
            agent.replay.push(
                state.astype(np.float32),
                a_env.astype(np.float32),
                np.array([reward], dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array([float(done)], dtype=np.float32)
            )

            c_loss, a_loss = agent.train_step()
            agent.total_steps += 1

            # ghi log 1 dòng
            row = {
                "episode": ep, "step": step,
                "T_in": env.T_in, "T_out": env.ambient_temperature,
                "Solar": env.sun_power, "Price": env.price,
                "SOE": env.SOE, "TOD": env.time % 24,
                "action_policy_x": a_policy[0],
                "action_policy_e": a_policy[1],
                "action_env_x": a_env[0],
                "action_env_e": a_env[1],
                "reward": reward,
                "critic_loss": ("" if c_loss is None else c_loss),
                "actor_loss":  ("" if a_loss is None else a_loss),
                "episode_total_reward": "",  # sẽ điền sau khi ep kết thúc
                "episode_length": ""
            }
            pd.DataFrame([row]).to_csv(LOG_CSV, mode="a", index=False, header=False, encoding="utf-8-sig")

            ep_reward_sum += reward
            state = np.array(next_state, dtype=np.float32)
            step += 1

        # Sau khi kết thúc 1 episode, ghi đè 2 cột tổng kết cho các dòng thuộc episode vừa rồi
        df = pd.read_csv(LOG_CSV)
        ep_mask = df["episode"] == ep
        df.loc[ep_mask, "episode_total_reward"] = ep_reward_sum
        df.loc[ep_mask, "episode_length"] = step
        df.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")

        # --- Lưu Actor mỗi tập ---
        agent.save_actor(ACTOR_PATH)

        print(f"[Episode {ep:03d}] steps={step:02d}  return={ep_reward_sum:8.3f}  "
              f"replay={len(agent.replay)}  updates={'yes' if len(agent.replay)>=BATCH_SIZE else 'no'}  "
              f"=> saved actor")

    # Lưu lần cuối bảo đảm an toàn
    agent.save_actor(ACTOR_PATH)
    print(f"✅ Saved single log file: {LOG_CSV}")
    print(f"💾 Saved actor to: {ACTOR_PATH}")

if __name__ == "__main__":
    train_ddpg()
