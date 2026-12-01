import os, json, csv

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE        = f"{PROJECT_ROOT}/models"
OUTPUT_FILE = f"{PROJECT_ROOT}/all_corrections.csv"

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]
DATASETS   = ["pubhealth", "climatefever"]
CONDITIONS = ["ki", "zs"]

def find_input_file(model, dataset, condition):
    folder = os.path.join(BASE, model,
                          "outputs_ki" if condition == "ki" else "outputs",
                          "cleaned")
    for name in [f"{dataset}_cleaned.jsonl", f"{dataset}_{condition}_cleaned.jsonl"]:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    return None

rows, missing = [], []

for model in MODELS:
    for dataset in DATASETS:
        for condition in CONDITIONS:
            path = find_input_file(model, dataset, condition)
            if not path:
                missing.append(f"{model}/{dataset}/{condition}")
                print(f"  [MISSING] {model} | {dataset} | {condition}")
                continue
            print(f"  Reading  {model} | {dataset} | {condition}")
            count = 0
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line: continue
                    try: item = json.loads(line)
                    except: continue
                    strategy = str(item.get("strategy","")).lower()
                    if "alternative" in strategy: strategy = "AE"
                    elif strategy in ("ts","truth_sandwich","sw"): strategy = "TS"
                    else: strategy = strategy.upper()
                    correction = item.get("clean_correction",
                                 item.get("correction", item.get("output","")))
                    explanation = item.get("explanation", item.get("gold_explanation",""))
                    rows.append({"claim_id": item.get("claim_id",""),
                                 "dataset": dataset,
                                 "claim": item.get("claim",""),
                                 "gold_explanation": explanation,
                                 "model": model,
                                 "condition": condition.upper(),
                                 "strategy": strategy,
                                 "correction": correction})
                    count += 1
            print(f"           {count} records")

with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["claim_id","dataset","claim","gold_explanation","model","condition","strategy","correction"])
    w.writeheader(); w.writerows(rows)

print(f"\nSaved {len(rows):,} rows -> {OUTPUT_FILE}")
print(f"Missing: {missing}")
