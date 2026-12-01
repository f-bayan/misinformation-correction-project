

import os
import json
import glob
import pandas as pd
import torch
from bert_score import score as bertscore

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Paths 
BASE       = f"{PROJECT_ROOT}"
DATA_DIR   = f"{BASE}/data"
MODELS_DIR = f"{BASE}/models"
OUT_DIR    = f"{BASE}/bertscore_results"
os.makedirs(OUT_DIR, exist_ok=True)

# Point HuggingFace to existing cache so roberta-large downloads there
HF_CACHE = f"{WORK_DIR}/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE
os.environ["HF_HOME"]            = HF_CACHE

# Models 
MODELS = [
    "llama3.1-8b",
    "llama3.2-3b",
    "mistral-7b",
    "olmo3-7b",
    "qwen2.5-3b",
    "qwen2.5-7b",
    "qwen3-4b",
    "qwen3-4b-thinking",
]

# Helpers 
def normalize_strategy(s):
    """OLMo3 sometimes uses spaces instead of underscores."""
    if not isinstance(s, str):
        return s
    return s.strip().lower().replace(" ", "_")

def load_reference_texts():
    """Load fact-checker references from both datasets."""
    # PubHealth — explanation column
    ph_refs = {}
    ph_path = f"{DATA_DIR}/Pubhealth_dev_false_filtered.tsv"
    ph_df = pd.read_csv(ph_path, sep="\t")
    for _, row in ph_df.iterrows():
        ph_refs[str(row["claim_id"])] = str(row["explanation"])

    # ClimateFever — join all evidence passages into one string
    cf_refs = {}
    cf_path = f"{DATA_DIR}/climate_fever_false.jsonl"
    with open(cf_path) as f:
        for line in f:
            rec = json.loads(line.strip())
            evidences = rec.get("evidences", [])
            if isinstance(evidences, list):
                text = " ".join(
                    e.get("evidence", "") if isinstance(e, dict) else str(e)
                    for e in evidences
                )
            else:
                text = str(evidences)
            cf_refs[str(rec["claim_id"])] = text

    return ph_refs, cf_refs

def load_cleaned_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def collect_all_pairs(ph_refs, cf_refs):
    rows = []

    for model in MODELS:
        for condition, subdir in [("zs", "outputs"), ("ki", "outputs_ki")]:
            cleaned_dir = f"{MODELS_DIR}/{model}/{subdir}/cleaned"
            if not os.path.exists(cleaned_dir):
                print(f"  [skip] missing: {cleaned_dir}")
                continue

            for jsonl_file in glob.glob(f"{cleaned_dir}/*.jsonl"):
                records = load_cleaned_jsonl(jsonl_file)
                for rec in records:
                    claim_id   = str(rec.get("claim_id", ""))
                    dataset    = rec.get("dataset", "")
                    strategy   = normalize_strategy(rec.get("strategy", ""))
                    correction = rec.get("clean_correction", "")

                    # Skip empty or very short corrections
                    if not correction or not isinstance(correction, str):
                        continue
                    if len(correction.strip().split()) < 10:
                        continue

                    # Only keep valid strategies — matches ROUGE script behaviour
                    if strategy not in ["alternative_explanation", "truth_sandwich"]:
                        continue

                    # Select reference
                    dataset_lower = dataset.lower()
                    if "pubhealth" in dataset_lower or "pub" in dataset_lower:
                        ref = ph_refs.get(claim_id, "")
                    else:
                        ref = cf_refs.get(claim_id, "")
                        # Mistral KI fallback: use injected explanation field
                        if not ref and condition == "ki":
                            ref = rec.get("explanation", "")

                    if not ref or ref.strip() == "":
                        continue

                    rows.append({
                        "model"      : model,
                        "condition"  : condition,
                        "dataset"    : dataset,
                        "strategy"   : strategy,
                        "claim_id"   : claim_id,
                        "correction" : correction.strip(),
                        "reference"  : ref.strip(),
                    })

    return pd.DataFrame(rows)

# Main 
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading reference texts...")
    ph_refs, cf_refs = load_reference_texts()
    print(f"  PubHealth references: {len(ph_refs)}")
    print(f"  ClimateFever references: {len(cf_refs)}")

    print("Collecting correction-reference pairs...")
    df = collect_all_pairs(ph_refs, cf_refs)
    print(f"  Total pairs collected: {len(df)}")

    if df.empty:
        print("No pairs found. Check paths and column names.")
        return

    print("\nComputing BERTScore with roberta-large...")
    candidates = df["correction"].tolist()
    references = df["reference"].tolist()

    P, R, F1 = bertscore(
        candidates,
        references,
        model_type="roberta-large",
        lang="en",
        batch_size=32,
        device=device,
        verbose=True,
    )

    df = df.copy()
    df["bertscore_p"]   = P.numpy()
    df["bertscore_r"]   = R.numpy()
    df["bertscore_f1"]  = F1.numpy()

    raw_df = df.drop(columns=["correction", "reference"])
    raw_path = f"{OUT_DIR}/bertscore_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"\nSaved raw → {raw_path}  ({len(raw_df)} rows)")

    # Summary: mean per model × condition
    summary = (
        raw_df.groupby(["model", "condition"])[["bertscore_p", "bertscore_r", "bertscore_f1"]]
        .mean()
        .reset_index()
    )
    summary_path = f"{OUT_DIR}/bertscore_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary → {summary_path}")

    # Detailed: mean per model × condition × dataset × strategy
    detailed = (
        raw_df.groupby(["model", "condition", "dataset", "strategy"])[
            ["bertscore_p", "bertscore_r", "bertscore_f1"]
        ]
        .mean()
        .reset_index()
    )
    detailed_path = f"{OUT_DIR}/bertscore_detailed.csv"
    detailed.to_csv(detailed_path, index=False)
    print(f"Saved detailed → {detailed_path}")

    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
