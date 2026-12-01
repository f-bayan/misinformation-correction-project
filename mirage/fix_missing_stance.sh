#!/bin/bash
#SBATCH --job-name=fix_stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:10:00
#SBATCH --mem=16G
#SBATCH --output=fix_stance_%j.out
#SBATCH --error=fix_stance_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

export HF_HOME=${WORK_DIR}/hf_cache
export HF_HUB_OFFLINE=1

source ${WORK_DIR}/venv/bin/activate

python3 - << 'PYEOF'
import json
import os
from pathlib import Path
from transformers import pipeline

BASE = Path(os.environ["PROJECT_ROOT"])

cleaned_path = BASE / "models" / "qwen3-4b-thinking" / "outputs" / "cleaned"
correction = None
claim = None
for fpath in sorted(cleaned_path.glob("*.jsonl")):
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if str(r["claim_id"]) == "1431" and r["dataset"] == "climatefever" and r["strategy"] == "alternative_explanation":
                correction = r["clean_correction"]
                claim = r["claim"]
                break

print(f"Claim: {claim}")
print(f"Correction: {correction[:200]}")

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0)
candidate_labels = ["AGAINST", "NEUTRAL", "FAVOR"]
result = classifier(correction, candidate_labels, hypothesis_template="This text is {} the claim: " + claim)

scores = {label: score for label, score in zip(result["labels"], result["scores"])}
stance = result["labels"][0]

record = {
    "claim_id": "1431",
    "dataset": "climatefever",
    "strategy": "alternative_explanation",
    "generation_type": "zs",
    "model": "qwen3-4b-thinking",
    "claim": claim,
    "correction": correction,
    "stance": stance,
    "against_prob": round(scores.get("AGAINST", 0), 4),
    "neutral_prob": round(scores.get("NEUTRAL", 0), 4),
    "favor_prob": round(scores.get("FAVOR", 0), 4),
}

print(f"\nStance: {stance}")
print(f"Scores: {scores}")

stance_dir = BASE / "models" / "qwen3-4b-thinking" / "stance_detection"
output_files = sorted(stance_dir.glob("*.jsonl"))
print(f"\nAppending to: {output_files[0]}")
with open(output_files[0], "a") as f:
    f.write(json.dumps(record) + "\n")

print("Done - record added.")
PYEOF
