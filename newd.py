import pandas as pd
from sklearn.model_selection import train_test_split
import os

# ===== CONFIG =====
INPUT_FILE = "data/train_PE_I_clean.csv"   # original full dataset
OUTPUT_DIR = "data"
SUBSET_SIZE = 10000                  # change to 5000 if needed
TEST_SIZE = 0.2
SEED = 42

# ==================

def main():
    print("Loading dataset...")
    data = pd.read_csv(INPUT_FILE)

    print(f"Original size: {len(data)}")

    # Step 1: Fixed subset
    subset = data.sample(n=SUBSET_SIZE, random_state=SEED).reset_index(drop=True)
    print(f"Subset size: {len(subset)}")

    # Step 2: Train-test split
    train_data, test_data = train_test_split(
        subset,
        test_size=TEST_SIZE,
        random_state=SEED
    )

    print(f"Train size: {len(train_data)}")
    print(f"Test size: {len(test_data)}")

    # Step 3: Save files
    subset_file = os.path.join(OUTPUT_DIR, f"subset_{SUBSET_SIZE}.csv")
    train_file = os.path.join(OUTPUT_DIR, f"subset_{SUBSET_SIZE}_train.csv")
    test_file = os.path.join(OUTPUT_DIR, f"subset_{SUBSET_SIZE}_test.csv")

    subset.to_csv(subset_file, index=False)
    train_data.to_csv(train_file, index=False)
    test_data.to_csv(test_file, index=False)

    print("\n✅ Files saved:")
    print(subset_file)
    print(train_file)
    print(test_file)


if __name__ == "__main__":
    main()