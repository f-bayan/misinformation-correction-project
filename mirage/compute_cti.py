"""
Compute CTI utilization rate per job from MIRAGE thesis_output_v2 results.
CTI utilization = fraction of output tokens where CTI score > mean + 1*std
"""

import json, glob, os, re
import numpy as np

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


OUTPUT_DIR = f"{PROJECT_ROOT}/MIRAGE/thesis_output_v2"
SAVE_PATH  = f"{PROJECT_ROOT}/MIRAGE/cti_results_v2.json"

results = []

job_dirs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "mir_v2_*")))
print(f"Found {len(job_dirs)} job directories\n")

for job_dir in job_dirs:
    job_name = os.path.basename(job_dir)
    m = re.match(r"mir_v2_(.+)_(pubhealth|climatefever)_(ae|ts)$", job_name)
    if not m:
        print(f"  [SKIP] could not parse: {job_name}")
        continue
    model_key, dataset, strategy = m.group(1), m.group(2), m.group(3)

    json_files = glob.glob(os.path.join(job_dir, "internal_res", "*.json"))
    if not json_files:
        print(f"  [WARN] no json files: {job_name}")
        continue

    claim_rates = []
    for fpath in json_files:
        try:
            with open(fpath) as f:
                d = json.load(f)
            scores = np.array(d["cti_scores"], dtype=float)
            if len(scores) == 0:
                continue
            threshold = scores.mean() + scores.std()
            rate = float((scores > threshold).mean())
            claim_rates.append(rate)
        except Exception as e:
            print(f"  [ERR] {fpath}: {e}")

    if not claim_rates:
        print(f"  [WARN] no valid claims: {job_name}")
        continue

    avg_rate = float(np.mean(claim_rates))
    results.append({
        "model": model_key,
        "dataset": dataset,
        "strategy": strategy,
        "n_claims": len(claim_rates),
        "cti_utilization": round(avg_rate, 4)
    })
    print(f"  {model_key:25s} {dataset:15s} {strategy}  n={len(claim_rates):4d}  CTI={avg_rate:.4f}")

with open(SAVE_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved {len(results)} rows -> {SAVE_PATH}")
