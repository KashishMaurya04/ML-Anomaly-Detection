import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Load data
# =========================
df = pd.read_csv("anomaly_detection_output.csv")

# =========================
# KPI SUMMARY
# =========================
total_txn = len(df)
flagged = df["anomaly_flag"].sum()
normal_pct = ((total_txn - flagged) / total_txn) * 100

print("===== ANOMALY DETECTION SUMMARY =====")
print(f"Total Transactions       : {total_txn}")
print(f"Flagged as Suspicious    : {flagged} ({flagged/total_txn*100:.2f}%)")
print(f"Normal Behavior Learned  : {normal_pct:.2f}%")
print("====================================")

# =========================
# PCA SCATTER PLOT
# =========================
plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x="pca1",
    y="pca2",
    hue="anomaly_flag",
    palette={0: "blue", 1: "red"},
    alpha=0.6
)

plt.title("Transaction Anomaly Visualization (PCA)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend(title="Transaction Type", labels=["Normal", "Suspicious"])
plt.tight_layout()
plt.savefig("pca_anomaly_plot.png")
plt.show()

# =========================
# TOP SUSPICIOUS TRANSACTIONS
# =========================
top_anomalies = df.sort_values("anomaly_score", ascending=False).head(10)

print("\n===== TOP 10 SUSPICIOUS TRANSACTIONS =====")
print(
    top_anomalies[
        ["transaction_amt", "transaction_hour", "merchant_risk", "velocity", "anomaly_score"]
    ]
)

# =========================
# BAR CHART: NORMAL vs ANOMALY
# =========================
plt.figure(figsize=(6,4))
df["anomaly_flag"].value_counts().plot(
    kind="bar",
    color=["blue", "red"]
)

plt.title("Normal vs Suspicious Transactions")
plt.xticks([0,1], ["Normal", "Suspicious"], rotation=0)
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("normal_vs_anomaly_bar.png")
plt.show()

print("\n Dashboard visuals saved as images:")
print(" - pca_anomaly_plot.png")
print(" - normal_vs_anomaly_bar.png")
