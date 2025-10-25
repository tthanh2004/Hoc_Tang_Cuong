import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Đánh giá chính sách PPO", layout="wide")

st.title("📊 So sánh chính sách PPO: Trước và Sau huấn luyện (24 giờ đầu)")

# --- Tải dữ liệu ---
train_df = pd.read_csv("trainingsave/ppo_training_log.csv").head(24)
eval_df = pd.read_csv("PPOtrainsuccess/policy_evaluation.csv").head(24)

# --- Epoch cố định (vì chỉ 1 epoch đầu 24 dòng) ---
epoch_to_view = 0
train_epoch = train_df[train_df["epoch"] == epoch_to_view]

# --- Trung bình reward & value ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Reward trung bình (huấn luyện 24h)", f"{train_epoch['reward'].mean():.3f}")
col2.metric("Reward trung bình (đánh giá 24h)", f"{eval_df['Reward'].mean():.3f}")
col3.metric("Value trung bình (huấn luyện 24h)", f"{train_epoch['return'].mean():.3f}")
col4.metric("Value trung bình (đánh giá 24h)", f"{eval_df['Value'].mean():.3f}")

# --- Biểu đồ Action, Reward, Value ---
fig1, axes1 = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
axes1[0].plot(train_epoch["step"], train_epoch["action_x"], label="Huấn luyện", color="blue")
axes1[0].plot(eval_df["Hour"], eval_df["Action_x"], label="Đánh giá", color="red", linestyle="--")
axes1[0].set_ylabel("Action_x")
axes1[0].legend(); axes1[0].grid(True)

axes1[1].plot(train_epoch["step"], train_epoch["action_e"], label="Huấn luyện", color="blue")
axes1[1].plot(eval_df["Hour"], eval_df["Action_e"], label="Đánh giá", color="red", linestyle="--")
axes1[1].set_ylabel("Action_e")
axes1[1].legend(); axes1[1].grid(True)

axes1[2].plot(train_epoch["step"], train_epoch["reward"], label="Huấn luyện", color="blue")
axes1[2].plot(eval_df["Hour"], eval_df["Reward"], label="Đánh giá", color="red", linestyle="--")
axes1[2].set_ylabel("Reward")
axes1[2].legend(); axes1[2].grid(True)

axes1[3].plot(train_epoch["step"], train_epoch["return"], label="Value (Train)", color="blue")
axes1[3].plot(eval_df["Hour"], eval_df["Value"], label="Value (Eval)", color="red", linestyle="--")
axes1[3].set_ylabel("Value")
axes1[3].set_xlabel("Thời gian (giờ)")
axes1[3].legend(); axes1[3].grid(True)

st.pyplot(fig1)

# --- Biểu đồ môi trường: T_in, T_out, Solar, Price ---
st.subheader("🌍 Biến môi trường theo thời gian")
fig2, axes2 = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

axes2[0].plot(eval_df["Hour"], eval_df["T_in"], label="T_in (°C)", color="green")
axes2[0].set_ylabel("T_in")
axes2[0].legend(); axes2[0].grid(True)

axes2[1].plot(eval_df["Hour"], eval_df["T_out"], label="T_out (°C)", color="orange")
axes2[1].set_ylabel("T_out")
axes2[1].legend(); axes2[1].grid(True)

axes2[2].plot(eval_df["Hour"], eval_df["Solar"], label="Solar (W/m²)", color="purple")
axes2[2].set_ylabel("Solar")
axes2[2].legend(); axes2[2].grid(True)

axes2[3].plot(eval_df["Hour"], eval_df["Price"], label="Price (EUR/kWh)", color="brown")
axes2[3].set_ylabel("Price")
axes2[3].set_xlabel("Thời gian (giờ)")
axes2[3].legend(); axes2[3].grid(True)

st.pyplot(fig2)

# --- Nút tải file ---
st.download_button(
    label="⬇️ Tải file kết quả đánh giá (24h)",
    data=eval_df.to_csv(index=False).encode('utf-8-sig'),
    file_name="policy_evaluation_24h.csv",
    mime="text/csv"
)
