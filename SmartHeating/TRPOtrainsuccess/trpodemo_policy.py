# TRPOtrainsuccess/trpodemo_policy.py
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.distributions import Normal

# bảo đảm import được môi trường
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from building_extended import BuildingExtended

STATE_DIM, ACTION_DIM = 6, 2
POLICY_PATH = os.path.join("trainingsave", "trpo_policy.pth")
VALUE_PATH  = os.path.join("trainingsave", "trpo_value.pth")
WEATHER_CSV = os.path.join("data", "ninja_weather_46.8657_2.0898_uncorrected.csv")
PRICE_CSV   = os.path.join("data", "UnitedKingdom.csv")
OUT_DIR     = "TRPOtrainsuccess"
OUT_CSV     = os.path.join(OUT_DIR, "policy_evaluation.csv")

# --- Kiến trúc giống lúc train ---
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

@torch.no_grad()
def select_action_mean(policy, state_np):
    s = torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0)
    mean, std = policy(s)
    a = mean.squeeze(0).cpu().numpy()       # dùng mean (deterministic)
    a[0] = float(np.clip(a[0], 0.0, 1.0))   # x in [0,1]
    a[1] = float(np.clip(a[1], -1.0, 1.0))  # e in [-1,1]
    return a

def main():
    if not os.path.exists(POLICY_PATH) or not os.path.exists(VALUE_PATH):
        raise FileNotFoundError("Thiếu trpo_policy.pth hoặc trpo_value.pth — hãy train TRPO trước.")

    policy = PolicyNet(STATE_DIM, ACTION_DIM)
    policy.load_state_dict(torch.load(POLICY_PATH, map_location="cpu"))
    policy.eval()

    value = ValueNet(STATE_DIM)
    value.load_state_dict(torch.load(VALUE_PATH, map_location="cpu"))
    value.eval()

    print("✅ Đã nạp TRPO policy & value.")

    weather_df = pd.read_csv(WEATHER_CSV, comment="#")
    T_out_all  = weather_df["t2m"].values[:]
    Solar_all  = weather_df["swgdn"].values[:]
    price_df   = pd.read_csv(PRICE_CSV)
    prices_all = price_df["Price (EUR/MWhe)"].astype(float).values[:] / 1000.0

    env = BuildingExtended(T_out=T_out_all, Solar=Solar_all, prices=prices_all, dynamic=True)
    state = env.reset()

    records = []
    with torch.no_grad():
        for t in range(24):
            action = select_action_mean(policy, state)
            next_state, reward, done = env.step(action)

            v_t = value(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).item()

            records.append({
                "Hour": t+1,
                "T_in": state[0], "T_out": state[1], "Solar": state[2],
                "Price": state[3], "SOE": state[4], "TOD": state[5],
                "Action_x": action[0], "Action_e": action[1],
                "Reward": reward, "Value": v_t
            })

            state = next_state
            print(f"Giờ {t+1:02d}: Act={action}, Reward={reward:.4f}, Value={v_t:.4f}")
            if done: break

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\n✅ Mô phỏng TRPO hoàn tất.")
    print(f"📊 Reward trung bình 24h: {df['Reward'].mean():.4f}")
    print(f"📈 Value trung bình 24h : {df['Value'].mean():.4f}")
    print(f"📁 Đã lưu file: {OUT_CSV}")

if __name__ == "__main__":
    main()
