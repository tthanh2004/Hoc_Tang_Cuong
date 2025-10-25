# compare_4_policies_streamlit.py
import os
import pandas as pd
import streamlit as st
import plotly.express as px

# ====================== CẤU HÌNH ======================
PPO_CSV  = os.path.join("PPOtrainsuccess",  "policy_evaluation.csv")
DDPG_CSV = os.path.join("DDPGtrainsuccess", "policy_evaluation.csv")
SAC_CSV  = os.path.join("SACtrainsuccess",  "policy_evaluation.csv")
TRPO_CSV = os.path.join("TRPOtrainsuccess", "policy_evaluation.csv")

# ====================== GIAO DIỆN ======================
st.set_page_config(page_title="RL Policy Comparison", layout="wide")
st.title("📈 So sánh 4 thuật toán PPO – DDPG – SAC – TRPO")

# ====================== ĐỌC FILE ======================
missing = [p for p in [PPO_CSV, DDPG_CSV, SAC_CSV, TRPO_CSV] if not os.path.exists(p)]
if missing:
    st.error("❌ Thiếu CSV: " + ", ".join(missing))
    st.stop()

dfs = {
    "PPO":  pd.read_csv(PPO_CSV),
    "DDPG": pd.read_csv(DDPG_CSV),
    "SAC":  pd.read_csv(SAC_CSV),
    "TRPO": pd.read_csv(TRPO_CSV),
}

# ====================== TỔNG HỢP ======================
def summarize(name, df):
    return {
        "Thuật toán": name,
        "Số giờ mô phỏng": int(len(df)),
        "Reward TB": float(df["Reward"].mean()),
        "Độ lệch chuẩn": float(df["Reward"].std(ddof=0)),
        "Có Value?": "✅" if "Value" in df.columns else "❌",
        "Value TB": float(df["Value"].mean()) if "Value" in df.columns else None
    }

summary = pd.DataFrame([summarize(k, v) for k, v in dfs.items()])

# ====================== HIỂN THỊ ======================
st.subheader("📊 Bảng tổng hợp thống kê 24h")
st.dataframe(summary, use_container_width=True)

# ====================== ĐỒ THỊ ======================
tab1, tab2 = st.tabs(["📈 Reward theo thời gian", "💡 Value (nếu có)"])

with tab1:
    st.markdown("### Reward trong 24 giờ")
    combined = []
    for algo, df in dfs.items():
        temp = df[["Reward"]].copy()
        temp["Hour"] = range(1, len(temp)+1)
        temp["Algorithm"] = algo
        combined.append(temp)
    combined = pd.concat(combined, ignore_index=True)
    fig = px.line(combined, x="Hour", y="Reward", color="Algorithm",
                  title="Reward theo thời gian (24h)", markers=True)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("### So sánh Value trung bình")
    value_algos = [(k, v["Value"].mean()) for k, v in dfs.items() if "Value" in v.columns]
    if value_algos:
        value_df = pd.DataFrame(value_algos, columns=["Thuật toán", "Value TB"])
        fig2 = px.bar(value_df, x="Thuật toán", y="Value TB", text_auto=True,
                      title="Giá trị Value trung bình 24h")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Không có thuật toán nào lưu Value trong CSV.")

st.markdown("---")
st.caption("💡 Dữ liệu lấy từ các file policy_evaluation.csv của từng thuật toán.")
