import json, os, glob
import pandas as pd
import textstat

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR   = f"{PROJECT_ROOT}"
MODELS_DIR = f"{BASE_DIR}/models"
DATA_DIR   = f"{BASE_DIR}/data"
OUTPUT_DIR = f"{BASE_DIR}/readability_results"

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]
CONDITIONS = {"zs": "outputs/cleaned", "ki": "outputs_ki/cleaned"}
VALID_STRATEGIES = {"alternative_explanation", "truth_sandwich"}
STRATEGY_MAP = {
    "alternative explanation": "alternative_explanation",
    "truth sandwich": "truth_sandwich",
    "fact-myth-fact": "truth_sandwich",
    "Alternative Explanation": "alternative_explanation",
    "Strategy to correct the claim": None,
    None: None,
}

def load_cf_refs():
    refs = {}
    with open(f"{DATA_DIR}/climate_fever_false.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            item = json.loads(line)
            text = " ".join(e.get("evidence","") for e in item.get("evidences",[]))
            refs[str(item["claim_id"])] = text.strip()
    print(f"Loaded {len(refs)} CF refs")
    return refs

def normalize(strategy):
    if strategy in VALID_STRATEGIES: return strategy
    return STRATEGY_MAP.get(strategy, None)

def load_records(model, path):
    records = []
    for fp in sorted(glob.glob(f"{MODELS_DIR}/{model}/{path}/*.jsonl")):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: records.append(json.loads(line))
                    except: continue
    return records

def get_readability(text):
    text = (text or "").strip()
    if not text:
        return None, None
    smog = textstat.smog_index(text)
    dale = textstat.dale_chall_readability_score(text)
    return smog, dale

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cf_refs = load_cf_refs()
    all_rows = []

    for model in MODELS:
        print(f"\nModel: {model}")
        for condition, path in CONDITIONS.items():
            records = load_records(model, path)
            if not records:
                print(f"  [{condition.upper()}] no files"); continue

            scored, skipped = 0, 0
            for rec in records:
                strategy = normalize(rec.get("strategy"))
                if strategy is None: skipped += 1; continue

                correction = (rec.get("clean_correction") or "").strip()
                explanation = (rec.get("explanation") or "").strip()
                if not explanation and rec.get("dataset") == "climatefever":
                    explanation = cf_refs.get(str(rec.get("claim_id")), "")

                if not correction: skipped += 1; continue

                smog_c, dale_c = get_readability(correction)
                smog_e, dale_e = get_readability(explanation) if explanation else (None, None)

                all_rows.append({
                    "model"      : model,
                    "condition"  : condition,
                    "dataset"    : rec.get("dataset"),
                    "strategy"   : strategy,
                    "claim_id"   : rec.get("claim_id"),
                    "smog_correction"  : smog_c,
                    "dale_correction"  : dale_c,
                    "smog_explanation" : smog_e,
                    "dale_explanation" : dale_e,
                })
                scored += 1

            print(f"  [{condition.upper()}] {scored} scored | {skipped} skipped")

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{OUTPUT_DIR}/readability_raw.csv", index=False)

    # Summary: model x condition
    summary = df.groupby(["model","condition"])[
        ["smog_correction","dale_correction","smog_explanation","dale_explanation"]
    ].mean().round(4)
    summary.to_csv(f"{OUTPUT_DIR}/readability_summary.csv")

    # Detailed: model x condition x dataset x strategy
    detailed = df.groupby(["model","condition","dataset","strategy"])[
        ["smog_correction","dale_correction","smog_explanation","dale_explanation"]
    ].mean().round(4).reset_index()
    detailed.to_csv(f"{OUTPUT_DIR}/readability_detailed.csv", index=False)

    print("\n=== SUMMARY ===")
    print(summary.to_string())
    print("\n=== DETAILED ===")
    print(detailed.to_string(index=False))

if __name__ == "__main__":
    main()

