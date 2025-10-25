# ========================
# Import thư viện cần thiết
# ========================
import os, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.distributions import Normal
from building_extended import BuildingExtended   # Môi trường mô phỏng tòa nhà

# ========================
# Siêu tham số (Hyperparameters)
# ========================
GAMMA = 0.95            # Hệ số chiết khấu cho phần thưởng tương lai
EPS_CLIP = 0.2          # Ngưỡng cắt của PPO (để tránh update quá mạnh)
LR = 3e-4               # Tốc độ học (learning rate)
EPOCHS = 15             # Số vòng huấn luyện (epochs)
UPDATE_EPOCHS = 5       # Số lần cập nhật trong mỗi epoch
VALUE_COEF = 0.5        # Hệ số cân bằng loss giữa Value và Policy
ENTROPY_COEF = 0.01     # Hệ số khuyến khích khám phá (entropy)
MAX_GRAD_NORM = 0.5     # Giới hạn chuẩn độ dốc để tránh nổ gradient
MINI_BATCH_SIZE = 64    # Kích thước mỗi mini-batch khi update PPO

# ========================
# Policy network (Gaussian Policy)
# ========================

class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Hai lớp ẩn fully-connected 64 neuron
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        # Lớp xuất ra trung bình (mean) của phân phối hành động
        self.mean = nn.Linear(64, action_dim)
        # Độ lệch chuẩn log (log_std) là tham số huấn luyện được
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 1.0)

    def forward(self, x):
        # Lan truyền xuôi qua mạng để lấy mean và std
        x = self.fc(x)
        mean = self.mean(x)
        std = torch.exp(self.log_std) + 1e-6  # Thêm epsilon để tránh chia 0
        return mean, std

    def get_action(self, state):
        # Hàm chọn hành động theo phân phối Gaussian
        state_t = torch.FloatTensor(state).unsqueeze(0) # Chuyển sang tensor [1,state_dim]
        mean, std = self.forward(state_t)               # Lấy tham số phân phối
        dist = Normal(mean, std)                        # Tạo phân phối chuẩn
        action = dist.sample()                          # Lấy mẫu hành động ngẫu nhiên
        log_prob = dist.log_prob(action).sum(dim=-1)    # Tính log π(a|s)
        # Trả về action và log_prob (dạng numpy)
        return action.squeeze(0).detach().numpy(), log_prob.item()

    def evaluate(self, states, actions):
        # Hàm dùng để đánh giá log_prob và entropy khi cập nhật PPO
        mean, std = self.forward(states)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)  # log π_new(a|s)
        entropy = dist.entropy().sum(dim=-1)            # Độ ngẫu nhiên của policy
        return log_probs, entropy

# ========================
# Value network (Critic)
# ========================
class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        # Mạng 3 lớp fully-connected để ước lượng giá trị V(s)
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.fc(x).squeeze(-1)   # Trả về giá trị vô hướng

# ========================
# Nạp dữ liệu thời tiết và giá điện
# ========================
weather_df = pd.read_csv('data/ninja_weather_46.8657_2.0898_uncorrected.csv', comment='#')
ambient_temperatures = weather_df['t2m'].values[:]   # Nhiệt độ ngoài trời
sun_powers = weather_df['swgdn'].values[:]           # Bức xạ mặt trời
price_df = pd.read_csv('data/UnitedKingdom.csv')
prices = price_df['Price (EUR/MWhe)'].astype(float).values[:] / 1000.0  # Đổi sang EUR/kWh

# ========================
# Khởi tạo mạng, optimizer
# ========================
state_dim, action_dim = 6, 2
policy_net = PolicyNet(state_dim, action_dim)
value_net = ValueNet(state_dim)

policy_optimizer = optim.Adam(policy_net.parameters(), lr=LR)
value_optimizer = optim.Adam(value_net.parameters(), lr=LR)

# Cố định seed để tái lập kết quả
np.random.seed(0)
torch.manual_seed(0)

# ========================
# Cấu trúc log huấn luyện
# ========================
train_log = {
    "epoch": [], "step": [],
    "T_in": [], "T_out": [], "Solar": [], "Price": [], "SOE": [], "TOD": [],
    "action_x": [], "action_e": [],
    "reward": [], "return": [], "advantage": [],
    "Lclip": [], "Lv": []
}

# ========================
# Vòng huấn luyện chính (Training Loop)
# ========================
for epoch in range(EPOCHS):
    # Tạo môi trường mô phỏng mới mỗi epoch
    env = BuildingExtended(T_out=ambient_temperatures, Solar=sun_powers, prices=prices, dynamic=True)
    state = env.reset()

    # Danh sách lưu quỹ đạo D
    states, actions, rewards, old_log_probs, dones = [], [], [], [], []

    # ------------------------
    # Thu thập dữ liệu từ môi trường (trajectory)
    # ------------------------
    for t in range(len(ambient_temperatures)):
        action, log_prob = policy_net.get_action(state)     # Lấy hành động theo policy
        action[0] = float(np.clip(action[0], 0.0, 1.0))     # Giới hạn trong [0,1]
        action[1] = float(np.clip(action[1], -1.0, 1.0))    # Giới hạn trong [-1,1]

        next_state, reward, done = env.step(action)         # Môi trường phản hồi
        # Lưu quỹ đạo (trajectory)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        old_log_probs.append(log_prob)
        dones.append(done)
        state = next_state
        if done:
            break   # Nếu kết thúc tập, dừng vòng lặp

    # ------------------------
    # Chuẩn bị batch dữ liệu
    # ------------------------
    batch_size_actual = len(rewards)
    if batch_size_actual == 0:
        print("⚠️ Không có dữ liệu trong epoch", epoch)
        continue

    # Chuyển sang tensor để huấn luyện
    states_t = torch.FloatTensor(np.array(states))
    actions_t = torch.FloatTensor(np.array(actions))
    old_log_probs_t = torch.FloatTensor(np.array(old_log_probs))

    # ------------------------
    # Tính Returns (G_t)
    # ------------------------
    returns, R = [], 0.0
    for r in reversed(rewards):     # Duyệt ngược để tính G_t = r_t + γ * G_{t+1}
        R = r + GAMMA * R
        returns.insert(0, R)
    returns_t = torch.FloatTensor(np.array(returns))

    # ------------------------
    # Tính Advantage (A_t = G_t - V(s_t))
    # ------------------------
    with torch.no_grad():
        values_t = value_net(states_t)
    advantages_t = returns_t - values_t
    # Chuẩn hóa advantage để giúp học ổn định hơn
    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std(unbiased=False) + 1e-8)

    # ------------------------
    # Cập nhật PPO (nhiều epoch + mini-batch)
    # ------------------------
    for _ in range(UPDATE_EPOCHS):
        indices = np.arange(batch_size_actual)
        np.random.shuffle(indices)

        # Chia dữ liệu thành mini-batch
        for start in range(0, batch_size_actual, MINI_BATCH_SIZE):
            end = start + MINI_BATCH_SIZE
            mb_idx = indices[start:end]

            mb_states = states_t[mb_idx]
            mb_actions = actions_t[mb_idx]
            mb_returns = returns_t[mb_idx]
            mb_advantages = advantages_t[mb_idx]
            mb_old_log_probs = old_log_probs_t[mb_idx]

            # Đánh giá lại hành động với policy mới
            log_probs_t, entropy_t = policy_net.evaluate(mb_states, mb_actions)

            # Tính tỷ lệ xác suất (r_t)
            ratios = torch.exp(log_probs_t - mb_old_log_probs)
            # Hai hàm mục tiêu (surr1, surr2)
            surr1 = ratios * mb_advantages
            surr2 = torch.clamp(ratios, 1.0 - EPS_CLIP, 1.0 + EPS_CLIP) * mb_advantages
            # Mất mát policy (được cắt clip)
            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy_t.mean()
            
            # Mất mát value (Mean Square Error giữa V(s) và G_t)
            value_loss = nn.MSELoss()(value_net(mb_states), mb_returns)

            # Cập nhật mạng policy
            policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), MAX_GRAD_NORM)
            policy_optimizer.step()

            # Cập nhật mạng value
            value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_net.parameters(), MAX_GRAD_NORM)
            value_optimizer.step()

    # ------------------------
    # Log thông tin huấn luyện
    # ------------------------
    avg_reward = np.mean(rewards)
    print(f"\n[Epoch {epoch+1}] Steps={batch_size_actual}, Avg reward={avg_reward:.4f}")
    print(f"Lclip={policy_loss.item():.6f}, Lv={value_loss.item():.6f}")

    # Ghi dữ liệu vào train_log để lưu ra file CSV sau
    for i, (s, a, r, ret, adv) in enumerate(zip(states, actions, rewards, returns, advantages_t)):
        train_log["epoch"].append(epoch)
        train_log["step"].append(i)
        train_log["T_in"].append(s[0])
        train_log["T_out"].append(s[1])
        train_log["Solar"].append(s[2])
        train_log["Price"].append(s[3])
        train_log["SOE"].append(s[4])
        train_log["TOD"].append(s[5])
        train_log["action_x"].append(a[0])
        train_log["action_e"].append(a[1])
        train_log["reward"].append(r)
        train_log["return"].append(ret)
        train_log["advantage"].append(adv.item())
        train_log["Lclip"].append(policy_loss.item())
        train_log["Lv"].append(value_loss.item())

# ========================
# Lưu mô hình và log
# ========================
os.makedirs("trainingsave", exist_ok=True)

df_log = pd.DataFrame(train_log)
df_log.to_csv("trainingsave/ppo_training_log.csv", index=False, encoding='utf-8-sig')

# Lưu trọng số của policy và value networks
torch.save(policy_net.state_dict(), "trainingsave/policy_model.pth")
torch.save(value_net.state_dict(), "trainingsave/value_model.pth")

print("\n✅ Huấn luyện PPO hoàn tất!")
print("📁 Đã lưu dữ liệu và mô hình vào thư mục: trainingsave")
