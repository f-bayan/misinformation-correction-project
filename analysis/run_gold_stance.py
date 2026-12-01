import json
import os
import csv
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR = f"{PROJECT_ROOT}"
BART_PATH = "facebook/bart-large-mnli"
OUTPUT_DIR = f"{BASE_DIR}/error_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading BART-MNLI...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BART_PATH, local_files_only=False)
model = AutoModelForSequenceClassification.from_pretrained(BART_PATH, local_files_only=False)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()
print(f"Model loaded on {device}!", flush=True)

nli_labels = ["contradiction", "neutral", "entailment"]
stance_map = {"contradiction": "AGAINST", "neutral": "NEUTRAL", "entailment": "FAVOR"}

def detect_stance(correction, claim):
    inputs = tokenizer(correction, claim, return_tensors="pt",
                      truncation=True, max_length=512).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = logits.softmax(dim=1)[0].tolist()
    pred_label = nli_labels[int(torch.argmax(logits).item())]
    return {
        "stance": stance_map[pred_label],
        "against_prob": round(probs[0], 4),
        "neutral_prob": round(probs[1], 4),
        "favor_prob": round(probs[2], 4)
    }

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = f"{OUTPUT_DIR}/gold_stance_{timestamp}.jsonl"

results = []

# PubHealth 
pubhealth_file = f"{BASE_DIR}/data/Pubhealth_dev_false_filtered.tsv"
print(f"\nProcessing pubhealth from {pubhealth_file}...", flush=True)
with open(pubhealth_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    rows = list(reader)

print(f"  {len(rows)} records", flush=True)
for i, r in enumerate(rows):
    if i % 100 == 0:
        print(f"  {i+1}/{len(rows)}", flush=True)
    claim = r.get("claim", "").strip()
    explanation = r.get("explanation", "").strip()
    if not claim or not explanation:
        continue
    result = detect_stance(explanation, claim)
    results.append({
        "claim_id": r.get("claim_id", "").strip(),
        "dataset": "pubhealth",
        "strategy": "gold",
        "generation_type": "gold",
        "model": "gold",
        "claim": claim,
        "correction": explanation,
        "stance": result["stance"],
        "against_prob": result["against_prob"],
        "neutral_prob": result["neutral_prob"],
        "favor_prob": result["favor_prob"]
    })

# ClimateFever 
climate_file = f"{BASE_DIR}/data/climate_fever_false.jsonl"
print(f"\nProcessing climatefever from {climate_file}...", flush=True)
climate_records = [json.loads(l) for l in open(climate_file)]
print(f"  {len(climate_records)} records", flush=True)

for i, r in enumerate(climate_records):
    if i % 100 == 0:
        print(f"  {i+1}/{len(climate_records)}", flush=True)
    claim = r.get("claim", "").strip()
    evidences = r.get("evidences", [])
    if not claim or not evidences:
        continue
    # Concatenate all evidence passages as the gold explanation
    gold_text = " ".join(
        e.get("evidence", e) if isinstance(e, dict) else str(e)
        for e in evidences
    ).strip()
    if not gold_text:
        continue
    result = detect_stance(gold_text, claim)
    results.append({
        "claim_id": str(r.get("claim_id", "")),
        "dataset": "climatefever",
        "strategy": "gold",
        "generation_type": "gold",
        "model": "gold",
        "claim": claim,
        "correction": gold_text,
        "stance": result["stance"],
        "against_prob": result["against_prob"],
        "neutral_prob": result["neutral_prob"],
        "favor_prob": result["favor_prob"]
    })

with open(output_file, "w") as f:
    for rec in results:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"\nTotal records: {len(results)}", flush=True)
print(f"Saved -> {output_file}", flush=True)
print("\nDone!", flush=True)
