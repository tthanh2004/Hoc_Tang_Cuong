import streamlit as st
import pandas as pd
import plotly.express as px

# ------------------------
# Config
# ------------------------
st.set_page_config(page_title="RL Training Dashboard", layout="wide")
st.title("🤖 Reinforcement Learning Dashboard for Building Control")

# ------------------------
# Sidebar: chọn thuật toán
# ------------------------
st.sidebar.header("⚙️ Cấu hình hiển thị")

algo = st.sidebar.selectbox(
    "Chọn thuật toán",
    ["PPO", "TRPO", "SAC", "DDPG"],   # ✅ thêm DDPG
    index=0
)

# ------------------------
# Load data
# ------------------------
@st.cache_data
def load_data(algo_name):
    if algo_name == "PPO":
        df = pd.read_csv("trainingsave/ppo_training_log.csv")
    elif algo_name == "TRPO":
        df = pd.read_csv("trainingsave/trpo_training_log.csv")
    elif algo_name == "SAC":
        df = pd.read_csv("trainingsave/sac_training_log.csv")
        # Chuẩn hoá numeric
        num_cols = [
            "alpha","actor_loss","critic_loss","alpha_loss",
            "q1_mean","q2_mean","logp_mean",
            "reward","return","action_x","action_e",
            "T_in","T_out","Solar","Price","SOE","TOD","step","epoch"
        ]
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "alpha" in df.columns:
            df["alpha"] = df["alpha"].ffill().bfill()
        for c in ["actor_loss","critic_loss","alpha_loss","q1_mean","q2_mean","logp_mean"]:
            if c in df.columns:
                df[c] = df[c].ffill().fillna(0.0)
    else:  # DDPG
        df = pd.read_csv("trainingsave/ddpg_training_log.csv")
        # Chuẩn hoá numeric
        num_cols = [
            "episode","step","T_in","T_out","Solar","Price","SOE","TOD",
            "action_policy_x","action_policy_e",
            "action_env_x","action_env_e",
            "reward","critic_loss","actor_loss",
            "episode_total_reward","episode_length"
        ]
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        # Điền thiếu các loss
        for c in ["critic_loss","actor_loss"]:
            if c in df.columns:
                df[c] = df[c].ffill().fillna(0.0)
        # Tổng kết episode nếu thiếu (đề phòng log chưa điền)
        if "episode_total_reward" in df.columns and df["episode_total_reward"].isna().any():
            ep_sum = df.groupby("episode")["reward"].sum()
            df["episode_total_reward"] = df["episode"].map(ep_sum)
        if "episode_length" in df.columns and df["episode_length"].isna().any():
            ep_len = df.groupby("episode")["step"].max() + 1
            df["episode_length"] = df["episode"].map(ep_len)
    return df

try:
    df = load_data(algo)
except FileNotFoundError:
    st.error(f"⚠️ Không tìm thấy file log của {algo}. Hãy chắc chắn rằng file log nằm trong thư mục trainingsave/.")
    st.stop()

# ==========================================================
# ------------------------ PPO Dashboard -------------------
# ==========================================================
if algo == "PPO":
    st.header("📘 PPO Dashboard")

    if "epoch" not in df.columns:
        st.error("Log PPO thiếu cột 'epoch'.")
        st.stop()

    epochs = sorted(df["epoch"].unique())
    selected_epoch = st.sidebar.selectbox("Chọn epoch", epochs)
    df_epoch = df[df["epoch"] == selected_epoch]

    # ----- Reward & Return -----
    col1, col2 = st.columns(2)
    with col1:
        fig_reward = px.line(df_epoch, x="step", y="reward",
                             title=f"Reward theo thời gian (Epoch {selected_epoch})",
                             markers=True)
        st.plotly_chart(fig_reward, use_container_width=True)
    with col2:
        if "return" in df_epoch.columns:
            fig_return = px.line(df_epoch, x="step", y="return",
                                 title=f"Return (Reward-to-go) (Epoch {selected_epoch})",
                                 markers=True)
            st.plotly_chart(fig_return, use_container_width=True)

    # ----- Actions -----
    st.subheader("🎮 Actions được chọn bởi agent")
    ycols_act = [c for c in ["action_x", "action_e"] if c in df_epoch.columns]
    if ycols_act:
        fig_action = px.line(df_epoch, x="step", y=ycols_act,
                             title=f"Biểu đồ hành động (Epoch {selected_epoch})")
        st.plotly_chart(fig_action, use_container_width=True)

    # ----- Temperature & SOE -----
    st.subheader("🌡️ Nhiệt độ & Trạng thái năng lượng (SOE)")
    ycols_temp = [c for c in ["T_in", "T_out"] if c in df_epoch.columns]
    if ycols_temp:
        fig_temp = px.line(df_epoch, x="step", y=ycols_temp,
                           title=f"Nhiệt độ trong/ngoài (Epoch {selected_epoch})")
        st.plotly_chart(fig_temp, use_container_width=True)
    if "SOE" in df_epoch.columns:
        fig_soe = px.line(df_epoch, x="step", y="SOE",
                          title=f"Trạng thái năng lượng lưu trữ (SOE) (Epoch {selected_epoch})")
        st.plotly_chart(fig_soe, use_container_width=True)

    # ----- Advantage -----
    if "advantage" in df_epoch.columns:
        st.subheader("📈 Advantage")
        fig_adv = px.line(df_epoch, x="step", y="advantage",
                          title=f"Advantage (Epoch {selected_epoch})")
        st.plotly_chart(fig_adv, use_container_width=True)

    # ----- Loss -----
    st.subheader("⚖️ Policy & Value Loss")
    col1, col2 = st.columns(2)
    if "Lclip" in df_epoch.columns:
        with col1:
            st.plotly_chart(px.line(df_epoch, x="step", y="Lclip",
                                    title=f"Lclip (Policy Loss) (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)
    if "Lv" in df_epoch.columns:
        with col2:
            st.plotly_chart(px.line(df_epoch, x="step", y="Lv",
                                    title=f"Lv (Value Loss) (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)

    # ----- Sidebar Summary -----
    st.sidebar.markdown("---")
    st.sidebar.metric("Số bước", len(df_epoch))
    if "reward" in df_epoch.columns:
        st.sidebar.metric("Reward TB", f"{df_epoch['reward'].mean():.3f}")
    if "return" in df_epoch.columns:
        st.sidebar.metric("Return TB", f"{df_epoch['return'].mean():.3f}")
    if "SOE" in df_epoch.columns:
        st.sidebar.metric("SOE TB", f"{df_epoch['SOE'].mean():.3f}")
    if "Lclip" in df_epoch.columns:
        st.sidebar.metric("Lclip TB", f"{df_epoch['Lclip'].mean():.4f}")
    if "Lv" in df_epoch.columns:
        st.sidebar.metric("Lv TB", f"{df_epoch['Lv'].mean():.4f}")

# ==========================================================
# ------------------------ TRPO Dashboard ------------------
# ==========================================================
elif algo == "TRPO":
    st.header("📙 TRPO Dashboard")

    if "epoch" not in df.columns:
        st.error("Log TRPO thiếu cột 'epoch'.")
        st.stop()

    epochs = sorted(df["epoch"].unique())
    selected_epoch = st.sidebar.selectbox("Chọn epoch", epochs)
    df_epoch = df[df["epoch"] == selected_epoch]

    # ----- Reward & Return -----
    col1, col2 = st.columns(2)
    with col1:
        if "reward" in df_epoch.columns:
            st.plotly_chart(px.line(df_epoch, x="step", y="reward",
                                    title=f"Reward theo thời gian (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)
    with col2:
        if "return" in df_epoch.columns:
            st.plotly_chart(px.line(df_epoch, x="step", y="return",
                                    title=f"Return (Reward-to-go) (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)

    # ----- Actions -----
    st.subheader("🎮 Actions được chọn bởi agent")
    ycols_act = [c for c in ["action_x", "action_e"] if c in df_epoch.columns]
    if ycols_act:
        st.plotly_chart(px.line(df_epoch, x="step", y=ycols_act,
                                title=f"Hành động agent (Epoch {selected_epoch})"),
                        use_container_width=True)

    # ----- Temperature & SOE -----
    st.subheader("🌡️ Nhiệt độ & Năng lượng lưu trữ")
    ycols_temp = [c for c in ["T_in", "T_out"] if c in df_epoch.columns]
    if ycols_temp:
        st.plotly_chart(px.line(df_epoch, x="step", y=ycols_temp,
                                title="Nhiệt độ trong/ngoài (T_in, T_out)"),
                        use_container_width=True)
    if "SOE" in df_epoch.columns:
        st.plotly_chart(px.line(df_epoch, x="step", y="SOE",
                                title="Trạng thái năng lượng lưu trữ (SOE)"),
                        use_container_width=True)

    # ----- Advantage -----
    if "advantage" in df_epoch.columns:
        st.subheader("📈 Advantage")
        st.plotly_chart(px.line(df_epoch, x="step", y="advantage",
                                title=f"Advantage (Epoch {selected_epoch})"),
                        use_container_width=True)

    # ----- KL & Loss -----
    st.subheader("⚖️ KL Divergence & Value Loss")
    col1, col2 = st.columns(2)
    if "KL" in df_epoch.columns:
        with col1:
            st.plotly_chart(px.line(df_epoch, x="step", y="KL",
                                    title=f"KL Divergence (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)
    if "Vloss" in df_epoch.columns:
        with col2:
            st.plotly_chart(px.line(df_epoch, x="step", y="Vloss",
                                    title=f"Value Loss (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)

    # ----- Accepted -----
    if "accepted" in df_epoch.columns:
        st.subheader("✅ Chấp nhận bước cập nhật (Accepted)")
        st.plotly_chart(px.scatter(df_epoch, x="step", y="accepted",
                                   title=f"Accepted flag (Epoch {selected_epoch})"),
                        use_container_width=True)

    # ----- Sidebar Summary -----
    st.sidebar.markdown("---")
    st.sidebar.metric("Số bước", len(df_epoch))
    if "reward" in df_epoch.columns:
        st.sidebar.metric("Reward TB", f"{df_epoch['reward'].mean():.3f}")
    if "return" in df_epoch.columns:
        st.sidebar.metric("Return TB", f"{df_epoch['return'].mean():.3f}")
    if "SOE" in df_epoch.columns:
        st.sidebar.metric("SOE TB", f"{df_epoch['SOE'].mean():.3f}")
    if "KL" in df_epoch.columns:
        st.sidebar.metric("KL TB", f"{df_epoch['KL'].mean():.6f}")
    if "Vloss" in df_epoch.columns:
        st.sidebar.metric("Vloss TB", f"{df_epoch['Vloss'].mean():.3f}")

# ==========================================================
# ------------------------ SAC Dashboard -------------------
# ==========================================================
elif algo == "SAC":
    st.header("📗 SAC Dashboard")

    if "epoch" not in df.columns:
        st.error("Log SAC không có cột 'epoch'. Kiểm tra lại file trainingsave/sac_training_log.csv.")
        st.stop()

    epochs = sorted(df["epoch"].dropna().astype(int).unique())
    selected_epoch = st.sidebar.selectbox("Chọn epoch", epochs, index=0)
    df_ep = df[df["epoch"] == selected_epoch].copy()

    # ===== Hàng 1: Reward & Return =====
    col1, col2 = st.columns(2)
    with col1:
        if "reward" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="reward",
                                    title=f"Reward theo thời gian (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)
    with col2:
        if "return" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="return",
                                    title=f"Return tích luỹ (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)

    # ===== Hàng 2: Actions & Alpha =====
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("🎮 Hành động agent")
        ycols = [c for c in ["action_x", "action_e"] if c in df_ep.columns]
        if ycols:
            st.plotly_chart(px.line(df_ep, x="step", y=ycols,
                                    title=f"Actions (Epoch {selected_epoch})"),
                            use_container_width=True)
        else:
            st.info("Không tìm thấy cột action_x/action_e trong log.")
    with col4:
        st.subheader("🧠 Hệ số Entropy (α)")
        if "alpha" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="alpha",
                                    title=f"Alpha (Entropy Coefficient) (Epoch {selected_epoch})",
                                    markers=True),
                            use_container_width=True)
        else:
            st.info("Không có cột 'alpha' trong log.")

    # ===== Hàng 3: Losses =====
    st.subheader("⚖️ Losses")
    col5, col6, col7 = st.columns(3)
    if "critic_loss" in df_ep.columns:
        with col5:
            st.plotly_chart(px.line(df_ep, x="step", y="critic_loss",
                                    title=f"Critic Loss (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)
    if "actor_loss" in df_ep.columns:
        with col6:
            st.plotly_chart(px.line(df_ep, x="step", y="actor_loss",
                                    title=f"Actor Loss (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)
    if "alpha_loss" in df_ep.columns:
        with col7:
            st.plotly_chart(px.line(df_ep, x="step", y="alpha_loss",
                                    title=f"Alpha Loss (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)

    # ===== Hàng 4: Q-values & Log Prob =====
    st.subheader("📉 Thống kê Q và log π")
    col8, col9, col10 = st.columns(3)
    if "q1_mean" in df_ep.columns:
        with col8:
            st.plotly_chart(px.line(df_ep, x="step", y="q1_mean",
                                    title=f"Q1 mean (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)
    if "q2_mean" in df_ep.columns:
        with col9:
            st.plotly_chart(px.line(df_ep, x="step", y="q2_mean",
                                    title=f"Q2 mean (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)
    if "logp_mean" in df_ep.columns:
        with col10:
            st.plotly_chart(px.line(df_ep, x="step", y="logp_mean",
                                    title=f"logπ mean (Epoch {selected_epoch})", markers=True),
                            use_container_width=True)

    # ===== Hàng 5: Environment states =====
    st.subheader("🌡️ Trạng thái môi trường")
    col11, col12 = st.columns(2)
    with col11:
        ycols_temp = [c for c in ["T_in", "T_out"] if c in df_ep.columns]
        if ycols_temp:
            st.plotly_chart(px.line(df_ep, x="step", y=ycols_temp,
                                    title=f"Nhiệt độ T_in/T_out (Epoch {selected_epoch})"),
                            use_container_width=True)
    with col12:
        if "SOE" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="SOE",
                                    title=f"SOE (Epoch {selected_epoch})"),
                            use_container_width=True)

    # ===== Tổng quan theo epoch =====
    if "reward" in df.columns and "epoch" in df.columns:
        st.subheader("🏆 Reward trung bình theo epoch")
        reward_epoch = df.groupby("epoch")["reward"].mean().reset_index()
        st.plotly_chart(px.line(reward_epoch, x="epoch", y="reward",
                                title="Reward trung bình qua các epoch", markers=True),
                        use_container_width=True)

    # ===== Sidebar summary =====
    st.sidebar.markdown("---")
    st.sidebar.metric("Số bước (epoch chọn)", len(df_ep))
    if "reward" in df_ep.columns:
        st.sidebar.metric("Reward TB", f"{df_ep['reward'].mean():.3f}")
    if "critic_loss" in df_ep.columns:
        st.sidebar.metric("Critic Loss TB", f"{df_ep['critic_loss'].mean():.5f}")
    if "actor_loss" in df_ep.columns:
        st.sidebar.metric("Actor Loss TB", f"{df_ep['actor_loss'].mean():.5f}")
    if "alpha" in df_ep.columns:
        st.sidebar.metric("Alpha TB", f"{df_ep['alpha'].mean():.4f}")

# ==========================================================
# ------------------------ DDPG Dashboard ------------------
# ==========================================================
else:  # DDPG
    st.header("📒 DDPG Dashboard")

    required_cols = ["episode", "step", "reward"]
    if not all(c in df.columns for c in required_cols):
        st.error("Log DDPG thiếu một số cột bắt buộc: 'episode', 'step', 'reward'.")
        st.stop()

    episodes = sorted(df["episode"].dropna().astype(int).unique())
    selected_ep = st.sidebar.selectbox("Chọn episode", episodes, index=0)
    df_ep = df[df["episode"] == selected_ep].copy()

    # ===== Hàng 1: Reward =====
    st.subheader("🏁 Reward theo thời gian")
    st.plotly_chart(px.line(df_ep, x="step", y="reward",
                            title=f"Reward theo step (Episode {selected_ep})",
                            markers=True),
                    use_container_width=True)

    # ===== Hàng 2: Actions =====
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎮 Actions (Policy output)")
        ycols_pol = [c for c in ["action_policy_x", "action_policy_e"] if c in df_ep.columns]
        if ycols_pol:
            st.plotly_chart(px.line(df_ep, x="step", y=ycols_pol,
                                    title=f"Policy actions (Episode {selected_ep})"),
                            use_container_width=True)
        else:
            st.info("Không có cột action_policy_x/action_policy_e trong log.")
    with col2:
        st.subheader("🛠 Actions (Áp vào môi trường)")
        ycols_env = [c for c in ["action_env_x", "action_env_e"] if c in df_ep.columns]
        if ycols_env:
            st.plotly_chart(px.line(df_ep, x="step", y=ycols_env,
                                    title=f"Env actions (Episode {selected_ep})"),
                            use_container_width=True)
        else:
            st.info("Không có cột action_env_x/action_env_e trong log.")

    # ===== Hàng 3: Losses =====
    st.subheader("⚖️ Critic & Actor Loss")
    col3, col4 = st.columns(2)
    with col3:
        if "critic_loss" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="critic_loss",
                                    title=f"Critic Loss (Episode {selected_ep})",
                                    markers=True),
                            use_container_width=True)
        else:
            st.info("Thiếu 'critic_loss' trong log.")
    with col4:
        if "actor_loss" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="actor_loss",
                                    title=f"Actor Loss (Episode {selected_ep})",
                                    markers=True),
                            use_container_width=True)
        else:
            st.info("Thiếu 'actor_loss' trong log.")

    # ===== Hàng 4: Environment states =====
    st.subheader("🌡️ Trạng thái môi trường")
    col5, col6 = st.columns(2)
    with col5:
        ycols_temp = [c for c in ["T_in", "T_out"] if c in df_ep.columns]
        if ycols_temp:
            st.plotly_chart(px.line(df_ep, x="step", y=ycols_temp,
                                    title=f"Nhiệt độ T_in/T_out (Episode {selected_ep})"),
                            use_container_width=True)
    with col6:
        if "SOE" in df_ep.columns:
            st.plotly_chart(px.line(df_ep, x="step", y="SOE",
                                    title=f"SOE (Episode {selected_ep})"),
                            use_container_width=True)

    # ===== Tổng quan theo episode =====
    st.subheader("🏆 Tổng kết theo episode")
    if "episode_total_reward" in df.columns:
        ep_sum = df.groupby("episode")["episode_total_reward"].max().reset_index()
        st.plotly_chart(px.line(ep_sum, x="episode", y="episode_total_reward",
                                title="Tổng reward mỗi episode", markers=True),
                        use_container_width=True)
    else:
        # fallback: dùng tổng reward thực tế từ log
        ep_sum = df.groupby("episode")["reward"].sum().reset_index()
        st.plotly_chart(px.line(ep_sum, x="episode", y="reward",
                                title="Tổng reward mỗi episode (tính từ log)", markers=True),
                        use_container_width=True)

    # ===== Sidebar summary =====
    st.sidebar.markdown("---")
    st.sidebar.metric("Số bước (episode chọn)", len(df_ep))
    st.sidebar.metric("Reward TB", f"{df_ep['reward'].mean():.3f}")
    if "episode_total_reward" in df_ep.columns:
        st.sidebar.metric("Tổng reward (episode)", f"{df_ep['episode_total_reward'].max():.2f}")
    if "episode_length" in df_ep.columns:
        st.sidebar.metric("Độ dài episode", f"{int(df_ep['episode_length'].max())}")
