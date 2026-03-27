"""
explain_attention.py
--------------------
Reads config_attention.yaml, resolves the SMILES being analysed (using the
same index + file_path lookup that Attention_vis.py uses), loads the token-
score CSV produced by Attention_vis.py, and calls Gemini to give a one-liner
chemistry explanation of the most influential atom / bond.

Usage:
    python explain_attention.py                          # uses config_attention.yaml
    python explain_attention.py --config my_config.yaml
    python explain_attention.py --top_k 8
    python explain_attention.py --no_api                 # rule-based fallback

Dependencies:
    pip install google-genai pandas pyyaml
"""

import argparse
import os
import sys
import pandas as pd
import yaml
import google.genai as genai
from google.genai import types as genai_types

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─────────────────────────────────────────────────────────────
# LOAD GEMINI API KEY FROM ENVIRONMENT OR SET MANUALLY
# ─────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "YOUR_API_KEY_HERE"
# ─────────────────────────────────────────────────────────────

# Map raw SMILES tokens → readable chemistry labels
TOKEN_LABELS = {
    "<s>":  "[CLS] start token",
    "</s>": "[SEP] end token",
    "<pad>": "padding",
    "=":    "double bond (=)",
    "#":    "triple bond (#)",
    "(":    "branch open",
    ")":    "branch close",
    "[":    "atom bracket open",
    "]":    "atom bracket close",
    ".":    "disconnected fragment (.)",
    "*":    "polymer attachment point (*)",
    "@":    "stereo center",
    "@@":   "stereo center (@@)",
    "/":    "E/Z bond (/)",
    "\\":   "E/Z bond (\\)",
    "+":    "positive charge",
    "-":    "negative charge",
    "%":    "ring closure (%)",
}

ELEMENTS = set([
    "C","N","O","S","P","F","Cl","Br","I","B","Si","Se","Te",
    "c","n","o","s","p","b",
])


def token_to_label(tok: str) -> str:
    """Convert a raw token to a human-readable chemistry label."""
    if tok in TOKEN_LABELS:
        return TOKEN_LABELS[tok]
    if tok in ELEMENTS:
        return f"{tok} atom"
    if tok.isdigit() or (tok.startswith("%") and tok[1:].isdigit()):
        return f"ring closure {tok}"
    return tok


# Special tokens that are not chemically meaningful — skip them in rankings
SPECIAL_TOKENS = {"<s>", "</s>", "<pad>", "<mask>", "<unk>"}


def aggregate_scores(df: pd.DataFrame, top_k: int):
    """
    Aggregate mean_importance across all heads for each unique token.
    Excludes special tokens (CLS, SEP, PAD) before ranking.
    Returns a sorted DataFrame with columns [token, avg_importance, heads].
    """
    agg = (
        df[~df["token"].isin(SPECIAL_TOKENS)]
        .groupby("token", as_index=False)
        .agg(
            avg_importance=("mean_importance", "mean"),
            heads=("head", lambda x: sorted(x.unique().tolist())),
        )
        .sort_values("avg_importance", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    agg["rank"] = agg.index + 1
    return agg


def build_prompt(smiles: str, top_tokens: pd.DataFrame) -> str:
    # Simple numbered list: token and its mean importance score only
    token_lines = [
        f"{int(row['rank'])}. {row['token']} (importance: {row['avg_importance']:.4f})"
        for _, row in top_tokens.iterrows()
    ]
    token_block = "\n".join(token_lines)

    prompt = (
        f"A RoBERTa model fine-tuned for polymer property prediction attended most to "
        f"these SMILES tokens in the polymer {smiles}:\n\n"
        f"{token_block}\n\n"
        f"In one sentence (under 25 words), state which atom or bond is most chemically "
        f"significant for this polymer's properties and why."
    )
    return prompt


def call_gemini(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=100,
            thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return response.text.strip()


def fallback_explanation(top_tokens: pd.DataFrame) -> str:
    """Rule-based one-liner when no API key is provided."""
    row = top_tokens.iloc[0]
    label = token_to_label(row["token"])
    return (
        f"The most influential structural feature is '{row['token']}' ({label}) "
        f"with an average attention importance of {row['avg_importance']:.4f} "
        f"across all attention heads."
    )


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_smiles(cfg: dict) -> str:
    """Mirror exactly what Attention_vis.py does to pick the SMILES."""
    if cfg.get("task") == "pretrain":
        return cfg["smiles"]
    # downstream: row at cfg['index'] (0-based, same as Attention_vis.py)
    data_path = cfg["file_path"]
    if not os.path.exists(data_path):
        print(f"[ERROR] Data file not found: {data_path}")
        sys.exit(1)
    data = pd.read_csv(data_path)
    idx = cfg["index"]          # 0-based index, matches Attention_vis.py
    smiles = str(data.values[idx, 0])
    print(f"SMILES from '{data_path}' row {idx} (0-based): {smiles}")
    return smiles


def main():
    parser = argparse.ArgumentParser(description="Explain attention head scores using Gemini.")
    parser.add_argument("--config", default="config_attention.yaml",
                        help="Path to config_attention.yaml (default: config_attention.yaml)")
    parser.add_argument("--top_k",  type=int, default=5,
                        help="Number of top tokens to surface (default: 5)")
    parser.add_argument("--no_api", action="store_true",
                        help="Skip Gemini API and use rule-based explanation instead")
    args = parser.parse_args()

    # ── Load config & resolve inputs ──────────────────────────
    cfg = load_config(args.config)
    smiles = resolve_smiles(cfg)

    # CSV is always save_path with _token_scores suffix (set by Attention_vis.py)
    csv_path = os.path.splitext(cfg["save_path"])[0] + "_token_scores.csv"
    if not os.path.exists(csv_path):
        print(f"[ERROR] Token scores CSV not found: {csv_path}")
        print("  → Run Attention_vis.py first to generate it.")
        sys.exit(1)

    # ── Load CSV ──────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")

    # ── Aggregate ─────────────────────────────────────────────
    top_tokens = aggregate_scores(df, top_k=args.top_k)
    print(f"\nTop {args.top_k} tokens (aggregated across all heads):")
    print(top_tokens[["rank", "token", "avg_importance", "heads"]].to_string(index=False))

    # ── Explain ───────────────────────────────────────────────
    use_api = not args.no_api and GEMINI_API_KEY != "YOUR_API_KEY_HERE"

    print("\n" + "─" * 60)
    if use_api:
        print("Calling Gemini for chemistry explanation...")
        try:
            prompt = build_prompt(smiles, top_tokens)
            explanation = call_gemini(prompt)
            print(f"\n💡 Explanation:\n{explanation}")
        except Exception as e:
            print(f"[WARNING] Gemini API call failed: {e}")
            print("Falling back to rule-based explanation.")
            explanation = fallback_explanation(top_tokens)
            print(f"\n💡 Explanation (rule-based):\n{explanation}")
    else:
        if GEMINI_API_KEY == "YOUR_API_KEY_HERE":
            print("[INFO] No API key set — using rule-based explanation.")
        explanation = fallback_explanation(top_tokens)
        print(f"\n💡 Explanation:\n{explanation}")
    print("─" * 60)


if __name__ == "__main__":
    main()
