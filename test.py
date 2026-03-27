import pandas as pd
from tqdm import tqdm

from PolymerSmilesTokenization import PolymerSmilesTokenizer

# -------- CONFIG --------
file_path = "data/train_PE_I_clean.csv"
blocksize = 512  # large just for measuring (no truncation)

# -------- LOAD DATA --------
df = pd.read_csv(file_path)
smiles_list = df["smiles"].astype(str).tolist()

# -------- LOAD TOKENIZER --------
tokenizer = PolymerSmilesTokenizer.from_pretrained("roberta-base", max_len=blocksize)

# If you used extra vocab (you did)
vocab_sup_file = "data/vocab/vocab_sup_PE_I.csv"
with open(vocab_sup_file, 'r') as f:
    vocab_sup = [line.strip() for line in f if line.strip()]
tokenizer.add_tokens(vocab_sup)

# -------- COMPUTE LENGTHS --------
lengths = []

for sm in tqdm(smiles_list):
    tokens = tokenizer.tokenize(sm)
    lengths.append(len(tokens))

# -------- STATS --------
import numpy as np

lengths = np.array(lengths)

print("\n📊 Token Length Stats:")
print("Max length:", lengths.max())
print("Mean length:", lengths.mean())
print("Median length:", np.median(lengths))

print("\nPercentiles:")
for p in [50, 75, 90, 95, 99]:
    print(f"{p}th percentile:", np.percentile(lengths, p))