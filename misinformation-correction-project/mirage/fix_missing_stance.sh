#!/bin/bash
#SBATCH --job-name=fix_stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:10:00
#SBATCH --mem=16G
#SBATCH --output=/scratch/s6207529/fix_stance_%j.out
#SBATCH --error=/scratch/s6207529/fix_stance_%j.err

export HF_HOME=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1

source /scratch/s6207529/venv/bin/activate

python3 - << 'PYEOF'
import json
from pathlib import Path
from transformers import pipeline

BASE = Path("/scratch/s6207529/Thesis_Project_Final")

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
