import pandas as pd
import matplotlib.pyplot as plt

# --- If you already have a CSV ---
df = pd.read_csv("metrics_log.csv")

# --- Or manually create DataFrame (example from your screenshot) ---

#df = pd.DataFrame(data)

# -------------------------------
# RMSE vs Epoch
# -------------------------------
plt.figure()
plt.plot(df["epoch"], df["train_rmse"], label="Train RMSE")
plt.plot(df["epoch"], df["test_rmse"], label="Test RMSE")

plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.title("RMSE vs Epoch")
plt.legend()

plt.savefig("rmse_vs_epoch.png")
plt.close()

# -------------------------------
# R2 vs Epoch
# -------------------------------
plt.figure()
plt.plot(df["epoch"], df["train_r2"], label="Train R2")
plt.plot(df["epoch"], df["test_r2"], label="Test R2")

plt.xlabel("Epoch")
plt.ylabel("R2 Score")
plt.title("R2 vs Epoch")
plt.legend()

plt.savefig("r2_vs_epoch.png")
plt.close()

print("Plots saved as rmse_vs_epoch.png and r2_vs_epoch.png")