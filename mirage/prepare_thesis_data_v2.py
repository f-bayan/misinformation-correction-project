
import os
import json
import glob

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



DATA_ROOT = f"{PROJECT_ROOT}/data"

OUTPUT_DIR = f"{PROJECT_ROOT}/MIRAGE/thesis_data_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = ["pubhealth", "climatefever"]
STRATEGIES = ["ae", "ts"]

CONFIG_DIR = f"{CODE_DIR}/mirage/configs_thesis_v2"
model_keys = sorted(set(
    os.path.basename(f).replace("_ae.yaml", "").replace("_ts.yaml", "")
    for f in glob.glob(os.path.join(CONFIG_DIR, "*.yaml"))
))
print(f"Models found in configs_thesis_v2: {model_keys}")

for model_key in model_keys:
    for dataset in DATASETS:
        # Try multiple likely path patterns
        candidates = [
            os.path.join(DATA_ROOT, model_key, "ki", f"{dataset}_ki_cleaned.jsonl"),
            os.path.join(DATA_ROOT, model_key, f"{dataset}_ki_cleaned.jsonl"),
            os.path.join(DATA_ROOT, f"{model_key}_{dataset}_ki_cleaned.jsonl"),
            # flat layout used in some experiments
            os.path.join(PROJECT_ROOT, "results", model_key, "ki",
                         f"{dataset}_ki_cleaned.jsonl"),
            os.path.join(PROJECT_ROOT, "results_ki",
                         f"{model_key}_{dataset}_cleaned.jsonl"),
        ]
        input_path = None
        for c in candidates:
            if os.path.exists(c):
                input_path = c
                break

        if input_path is None:
            print(f"  [SKIP] {model_key} / {dataset}: no input file found")
            print(f"         tried: {candidates[0]}")
            continue

        print(f"\n  {model_key} / {dataset}  <-  {input_path}")

        # read JSONL
        buckets = {s: [] for s in STRATEGIES}
        total = 0
        skipped = 0

        with open(input_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                total += 1

                # extract fields 
                claim = item.get("claim", item.get("question", ""))
                explanation = item.get("explanation", item.get("gold_explanation", ""))
                output = item.get("output", item.get("correction", ""))
                claim_id = item.get("claim_id", "")
                strategy = str(item.get("strategy", "")).lower().strip()

                if strategy not in STRATEGIES:
                    skipped += 1
                    continue

                if not explanation:
                    skipped += 1
                    continue

                record = {
                    "question": claim,
                    "docs": [
                        {
                            "title": f"{dataset}_gold_explanation",
                            "text": explanation,
                        }
                    ],
                    "output": output,
                    "claim_id": claim_id,
                    "strategy": strategy,
                }
                buckets[strategy].append(record)

        print(f"    total={total}  skipped={skipped}  "
              f"ae={len(buckets['ae'])}  ts={len(buckets['ts'])}")

        for strategy, records in buckets.items():
            if not records:
                print(f"    [WARN] {strategy.upper()} has 0 records — skipping")
                continue
            out_path = os.path.join(OUTPUT_DIR,
                                    f"{model_key}_{dataset}_{strategy}.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(records, fh, ensure_ascii=False, indent=2)
            print(f"    saved {len(records):4d} records -> {out_path}")

print("\nDone. Files in", OUTPUT_DIR)
print("Check above for any [SKIP] lines and adjust DATA_ROOT or candidates[] if needed.")
