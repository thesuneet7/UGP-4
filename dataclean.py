import pandas as pd

# Load dataset
df = pd.read_csv("data/test_PE_I.csv")

# Rename columns if needed
df.columns = ["input", "conductivity"]

# ---------- CLEAN SMILES ----------
def extract_smiles(x):
    return str(x).split('$')[0].split('|')[0]

df["smiles"] = df["input"].apply(extract_smiles)

# ---------- OPTIONAL: EXTRACT FEATURES ----------
def extract_features(x):
    x = str(x)
    
    # split by $ first
    parts = x.split('$')
    
    # remove SMILES part
    parts = parts[1:]
    
    # also split on | for remaining
    clean_parts = []
    for p in parts:
        clean_parts.extend(p.split('|'))
    
    return clean_parts

df["features_raw"] = df["input"].apply(extract_features)

# ---------- OPTIONAL: EXPAND FEATURES ----------
max_len = df["features_raw"].apply(len).max()

features_df = pd.DataFrame(
    df["features_raw"].tolist(),
    columns=[f"f_{i}" for i in range(max_len)]
)

# ---------- FINAL CLEAN DATA ----------
clean_df = pd.concat(
    [df["smiles"], df["conductivity"]],
    axis=1
)

# Save clean version
clean_df.to_csv("data/test_PE_I_clean.csv", index=False)

# Save full version with features (optional)
full_df = pd.concat(
    [df["smiles"], features_df, df["conductivity"]],
    axis=1
)

full_df.to_csv("data/test_PE_I_clean_features.csv", index=False)

print("✅ Done cleaning dataset")
print(clean_df.head())