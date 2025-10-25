# DDPGtrainsuccess/ddpgdemo_policy.py
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn

# bảo đảm import được building_extended.py ở thư mục cha
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from building_extended import BuildingExtended

STATE_DIM, ACTION_DIM = 6, 2
LOG_DIR     = "trainingsave"
ACTOR_PATH  = os.path.join(LOG_DIR, "actor.pth")
WEATHER_CSV = os.path.join("data", "ninja_weather_46.8657_2.0898_uncorrected.csv")
PRICE_CSV   = os.path.join("data", "UnitedKingdom.csv")
OUT_DIR     = "DDPGtrainsuccess"
OUT_CSV     = os.path.join(OUT_DIR, "policy_evaluation.csv")

# --- Actor khớp với training (tanh -> [-1,1]^2) ---
class Actor(nn.Module):
    def __init__(self, s_dim=STATE_DIM, a_dim=ACTION_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, a_dim)
        )
    def forward(self, s):
        return torch.tanh(self.net(s))  # [-1,1]^2

@torch.no_grad()
def select_action(actor, state_np):
    s = torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0)
    a_policy = actor(s).squeeze(0).cpu().numpy()     # [-1,1]^2
    # map đúng như khi train: x∈[0,1], e∈[-1,1]
    x = float(np.clip((a_policy[0] + 1.0) / 2.0, 0.0, 1.0))
    e = float(np.clip(a_policy[1], -1.0, 1.0))
    a_env = np.array([x, e], dtype=np.float32)
    return a_env, a_policy

def main():
    # --- load actor ---
    if not os.path.exists(ACTOR_PATH):
        raise FileNotFoundError(f"Không thấy {ACTOR_PATH} (hãy train DDPG để tạo actor.pth)")
    actor = Actor()
    actor.load_state_dict(torch.load(ACTOR_PATH, map_location="cpu"))
    actor.eval()
    print("✅ Loaded actor:", ACTOR_PATH)

    # --- dữ liệu môi trường ---
    weather_df = pd.read_csv(WEATHER_CSV, comment="#")
    T_out_all  = weather_df["t2m"].values[:]
    Solar_all  = weather_df["swgdn"].values[:]
    price_df   = pd.read_csv(PRICE_CSV)
    prices_all = price_df["Price (EUR/MWhe)"].astype(float).values[:] / 1000.0

    env = BuildingExtended(T_out=T_out_all, Solar=Solar_all, prices=prices_all, dynamic=True)
    state = env.reset()

    # --- rollout 24h & log ---
    records = []
    with torch.no_grad():
        for t in range(24):
            a_env, a_pol = select_action(actor, state)
            next_state, reward, done = env.step(a_env)

            records.append({
                "Hour": t + 1,
                "T_in": state[0], "T_out": state[1], "Solar": state[2],
                "Price": state[3], "SOE": state[4], "TOD": state[5],
                "Action_policy_x": a_pol[0], "Action_policy_e": a_pol[1],
                "Action_env_x": a_env[0],   "Action_env_e": a_env[1],
                "Reward": reward
            })

            state = next_state
            print(f"Giờ {t+1:02d}: Act_env={a_env}, Reward={reward:.4f}")
            if done: break

    os.makedirs(OUT_DIR, exist_ok=True)
    df_eval = pd.DataFrame(records)
    df_eval.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    avg_reward = float(df_eval["Reward"].mean())
    print("\n✅ Mô phỏng DDPG hoàn tất.")
    print(f"📊 Reward trung bình 24h: {avg_reward:.4f}")
    print(f"📁 Đã lưu file: {OUT_CSV}")

if __name__ == "__main__":
    main()
