import json, glob
from collections import defaultdict

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE = f"{PROJECT_ROOT}/models"
MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]

# Load all stance records
# key: (claim_id, dataset, strategy, generation_type) → {model: stance}
records = defaultdict(dict)

for model in MODELS:
    files = glob.glob(f"{BASE}/{model}/stance_detection/*.jsonl")
    for fpath in files:
        with open(fpath) as f:
            for line in f:
                r = json.loads(line)
                key = (r["claim_id"], r["dataset"], r["strategy"], r["generation_type"])
                records[key][r["model"]] = r["stance"]

# Count unanimous errors (all 8 models non-AGAINST)
total = 0
unanimous = 0
by_dataset = defaultdict(lambda: {"total":0,"error":0})
by_condition = defaultdict(lambda: {"total":0,"error":0})
by_dataset_condition = defaultdict(lambda: {"total":0,"error":0})

for key, stances in records.items():
    if len(stances) < 8:
        continue  # skip incomplete
    claim_id, dataset, strategy, condition = key
    total += 1
    by_dataset[dataset]["total"] += 1
    by_condition[condition]["total"] += 1
    by_dataset_condition[(dataset,condition)]["total"] += 1

    if all(s != "AGAINST" for s in stances.values()):
        unanimous += 1
        by_dataset[dataset]["error"] += 1
        by_condition[condition]["error"] += 1
        by_dataset_condition[(dataset,condition)]["error"] += 1

print(f"\nTotal claim-strategy-condition combinations (all 8 models): {total}")
print(f"Unanimous errors (all 8 non-AGAINST): {unanimous} ({unanimous/total*100:.1f}%)")
print(f"\nBy dataset:")
for ds, v in sorted(by_dataset.items()):
    print(f"  {ds}: {v['error']}/{v['total']} ({v['error']/v['total']*100:.1f}%)")
print(f"\nBy condition:")
for cond, v in sorted(by_condition.items()):
    print(f"  {cond}: {v['error']}/{v['total']} ({v['error']/v['total']*100:.1f}%)")
print(f"\nBy dataset x condition:")
for (ds,cond), v in sorted(by_dataset_condition.items()):
    print(f"  {ds} {cond}: {v['error']}/{v['total']} ({v['error']/v['total']*100:.1f}%)")
