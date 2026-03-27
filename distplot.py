import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
train = pd.read_csv("data/train_PE_I_clean.csv")
test = pd.read_csv("data/test_PE_I_clean.csv")

# Extract target column (assuming column name is 'conductivity')
train_vals = train.iloc[:, 1]
test_vals = test.iloc[:, 1]

# Plot histogram
plt.figure(figsize=(8, 5))

plt.hist(train_vals, bins=50, alpha=0.6, label="Train", density=True)
plt.hist(test_vals, bins=50, alpha=0.6, label="Test", density=True)

plt.xlabel("Conductivity")
plt.ylabel("Density")
plt.title("Distribution of Target Property (Conductivity)")
plt.legend()

# Save figure
plt.savefig("figs/target_distribution.png", dpi=300, bbox_inches='tight')

plt.show()