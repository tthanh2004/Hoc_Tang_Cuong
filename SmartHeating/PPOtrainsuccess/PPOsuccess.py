# PPOtrainsuccess/ppodemo_value.py
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Normal

# bảo đảm import được building_extended.py ở thư mục cha
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from building_extended import BuildingExtended

# ------------------------
# Cấu hình
# ------------------------
STATE_DIM, ACTION_DIM = 6, 2
POLICY_PATH = os.path.join("trainingsave", "policy_model.pth")
VALUE_PATH  = os.path.join("trainingsave", "value_model.pth")
WEATHER_CSV = os.path.join("data", "ninja_weather_46.8657_2.0898_uncorrected.csv")
PRICE_CSV   = os.path.join("data", "UnitedKingdom.csv")
OUT_DIR     = "PPOtrainsuccess"
OUT_CSV     = os.path.join(OUT_DIR, "policy_evaluation.csv")

# ------------------------
# Mạng Policy (Gaussian)
# ------------------------
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.mean = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 1.0)

    def forward(self, x):
        x = self.fc(x)
        mean = self.mean(x)
        std = torch.exp(self.log_std) + 1e-6
        return mean, std

    @torch.no_grad()
    def get_action(self, state_np):
        state_t = torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0)
        mean, std = self.forward(state_t)
        dist = Normal(mean, std)
        action = dist.sample()
        return action.squeeze(0).cpu().numpy()

# ------------------------
# Mạng Value
# ------------------------
class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.fc(x).squeeze(-1)

# ------------------------
# Nạp mô hình đã huấn luyện
# ------------------------
policy_net = PolicyNet(STATE_DIM, ACTION_DIM)
policy_net.load_state_dict(torch.load(POLICY_PATH, map_location="cpu"))
policy_net.eval()

value_net = ValueNet(STATE_DIM)
value_net.load_state_dict(torch.load(VALUE_PATH, map_location="cpu"))
value_net.eval()

print("✅ Đã nạp policy & value từ:", POLICY_PATH, "và", VALUE_PATH)

# ------------------------
# Chuẩn bị dữ liệu môi trường
# ------------------------
weather_df = pd.read_csv(WEATHER_CSV, comment="#")
ambient_temperatures = weather_df["t2m"].values[:]
sun_powers = weather_df["swgdn"].values[:]

price_df = pd.read_csv(PRICE_CSV)
prices = price_df["Price (EUR/MWhe)"].astype(float).values[:] / 1000.0  # EUR/kWh

env = BuildingExtended(T_out=ambient_temperatures, Solar=sun_powers, prices=prices, dynamic=True)
state = env.reset()

# ------------------------
# Mô phỏng 24h & ghi log
# ------------------------
records = []
with torch.no_grad():
    for t in range(24):
        action = policy_net.get_action(state)
        # clip theo miền hành động của bạn
        action[0] = float(np.clip(action[0], 0.0, 1.0))
        action[1] = float(np.clip(action[1], -1.0, 1.0))

        next_state, reward, done = env.step(action)

        # ước lượng Value cho trạng thái hiện tại
        s_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        v_t = value_net(s_t).item()

        records.append({
            "Hour": t + 1,
            "T_in": state[0],
            "T_out": state[1],
            "Solar": state[2],
            "Price": state[3],
            "SOE": state[4],
            "TOD": state[5],
            "Action_x": action[0],
            "Action_e": action[1],
            "Reward": reward,
            "Value": v_t,          # <— giá trị từ value function
        })

        state = next_state
        print(f"Giờ {t+1:02d}: Act={action}, Reward={reward:.4f}, Value={v_t:.4f}")

        if done:
            break

# ------------------------
# Lưu CSV kết quả
# ------------------------
os.makedirs(OUT_DIR, exist_ok=True)
df_eval = pd.DataFrame(records)
df_eval.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

avg_reward = float(df_eval["Reward"].mean())
avg_value  = float(df_eval["Value"].mean())

print("\n✅ Mô phỏng hoàn tất.")
print(f"📊 Reward trung bình 24h: {avg_reward:.4f}")
print(f"📈 Value trung bình 24h : {avg_value:.4f}")
print(f"📁 Đã lưu file: {OUT_CSV}")
