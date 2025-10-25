# SACtrainsuccess/sacdemo_policy.py
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from building_extended import BuildingExtended

STATE_DIM, ACTION_DIM = 6, 2
ACTOR_PATH  = os.path.join("trainingsave", "sac_actor.pth")
WEATHER_CSV = os.path.join("data", "ninja_weather_46.8657_2.0898_uncorrected.csv")
PRICE_CSV   = os.path.join("data", "UnitedKingdom.csv")
OUT_DIR     = "SACtrainsuccess"
OUT_CSV     = os.path.join(OUT_DIR, "policy_evaluation.csv")

# === Kiến trúc khớp đúng với lúc TRAIN (backbone, mu, log_std) ===
class Actor(nn.Module):
    def __init__(self, s_dim=STATE_DIM, a_dim=ACTION_DIM):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(s_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),   nn.ReLU(),
        )
        self.mu = nn.Linear(256, a_dim)
        self.log_std = nn.Linear(256, a_dim)  # tồn tại khi train nên phải có để load state_dict
    def forward(self, s):
        # Không dùng khi đánh giá; chỉ để tương thích kiến trúc
        h = self.backbone(s)
        mu = self.mu(h)
        a = torch.tanh(mu)  # deterministic
        return a
    @torch.no_grad()
    def act_deterministic(self, state_np):
        s = torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0)
        h = self.backbone(s)
        mu = self.mu(h)
        a = torch.tanh(mu).squeeze(0).cpu().numpy()  # [-1,1]^2
        return a

@torch.no_grad()
def select_action(actor, state_np):
    a_pol = actor.act_deterministic(state_np)       # [-1,1]^2
    x = float(np.clip((a_pol[0] + 1.0) / 2.0, 0.0, 1.0))  # map về env
    e = float(np.clip(a_pol[1], -1.0, 1.0))
    a_env = np.array([x, e], dtype=np.float32)
    return a_env, a_pol

def main():
    if not os.path.exists(ACTOR_PATH):
        raise FileNotFoundError("Thiếu trainingsave/sac_actor.pth — hãy train và lưu actor trước.")
    actor = Actor()
    actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))  # sẽ khớp key backbone/mu/log_std
    actor.eval()
    print("✅ Loaded SAC actor:", ACTOR_PATH)

    # Dữ liệu môi trường
    weather_df = pd.read_csv(WEATHER_CSV, comment="#")
    T_out_all  = weather_df["t2m"].values[:]
    Solar_all  = weather_df["swgdn"].values[:]
    price_df   = pd.read_csv(PRICE_CSV)
    prices_all = price_df["Price (EUR/MWhe)"].astype(float).values[:] / 1000.0

    env = BuildingExtended(T_out=T_out_all, Solar=Solar_all, prices=prices_all, dynamic=True)
    state = env.reset()

    # Rollout 24h & log
    records = []
    with torch.no_grad():
        for t in range(24):
            a_env, a_pol = select_action(actor, state)
            next_state, reward, done = env.step(a_env)
            records.append({
                "Hour": t+1,
                "T_in": state[0], "T_out": state[1], "Solar": state[2],
                "Price": state[3], "SOE": state[4], "TOD": state[5],
                "Action_policy_x": a_pol[0], "Action_policy_e": a_pol[1],
                "Action_env_x": a_env[0],   "Action_env_e": a_env[1],
                "Reward": reward
            })
            state = next_state
            print(f"Giờ {t+1:02d}: Act_env={a_env}, Reward={reward:.4f}")
            if done:
                break

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n✅ Mô phỏng SAC hoàn tất.")
    print(f"📊 Reward trung bình 24h: {df['Reward'].mean():.4f}")
    print(f"📁 Đã lưu file: {OUT_CSV}")

if __name__ == "__main__":
    main()
