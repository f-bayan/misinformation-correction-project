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

# key: (claim_id, dataset, strategy, condition) → {model: stance}
records = defaultdict(dict)

for model in MODELS:
    files = glob.glob(f"{BASE}/{model}/stance_detection/*.jsonl")
    for fpath in files:
        with open(fpath) as f:
            for line in f:
                r = json.loads(line)
                key = (r["claim_id"], r["dataset"], r["strategy"], r["generation_type"])
                records[key][r["model"]] = r["stance"]

# Count where all 8 models are non-AGAINST
unanimous = 0
ph_errors = 0
cf_errors = 0
neutral_count = 0
favor_count = 0

for key, stances in records.items():
    if len(stances) < 8:
        continue
    claim_id, dataset, strategy, condition = key
    if all(s != "AGAINST" for s in stances.values()):
        unanimous += 1
        if dataset == "pubhealth":
            ph_errors += 1
        else:
            cf_errors += 1
        for s in stances.values():
            if s == "NEUTRAL":
                neutral_count += 1
            elif s == "FAVOR":
                favor_count += 1

print(f"Unanimous errors (all 8 non-AGAINST): {unanimous}")
print(f"PubHealth: {ph_errors}")
print(f"ClimateFever: {cf_errors}")
print(f"Total NEUTRAL labels within those: {neutral_count}")
print(f"Total FAVOR labels within those: {favor_count}")
print(f"NEUTRAL + FAVOR = {neutral_count + favor_count} (should be {unanimous*8})")
