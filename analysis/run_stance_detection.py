import json
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "llama3.1-8b"
GEN_TYPE = sys.argv[2] if len(sys.argv) > 2 else "zs"

BASE_DIR = f"{PROJECT_ROOT}"
BART_PATH = "facebook/bart-large-mnli"

if GEN_TYPE == "zs":
    INPUT_DIR = f"{BASE_DIR}/models/{MODEL_NAME}/outputs/cleaned"
else:
    INPUT_DIR = f"{BASE_DIR}/models/{MODEL_NAME}/outputs_ki/cleaned"

OUTPUT_DIR = f"{BASE_DIR}/models/{MODEL_NAME}/stance_detection"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Model: {MODEL_NAME} | Generation: {GEN_TYPE}", flush=True)
print(f"Input: {INPUT_DIR}", flush=True)

# Load BART-MNLI
print("Loading BART-MNLI...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BART_PATH, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(BART_PATH, local_files_only=True)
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

for dataset in ["pubhealth", "climatefever"]:
    input_file = f"{INPUT_DIR}/{dataset}_cleaned.jsonl"
    if not os.path.exists(input_file):
        print(f"WARNING: {input_file} not found, skipping.", flush=True)
        continue

    output_file = f"{OUTPUT_DIR}/{dataset}_{GEN_TYPE}_stance_{timestamp}.jsonl"
    records = [json.loads(l) for l in open(input_file)]
    print(f"\nProcessing {dataset}: {len(records)} records...", flush=True)

    with open(output_file, "w") as f:
        for i, r in enumerate(records):
            if i % 100 == 0:
                print(f"  {i+1}/{len(records)}", flush=True)
            claim = r.get("claim", "")
            correction = r.get("clean_correction", r.get("correction", ""))
            if not claim or not correction:
                continue
            result = detect_stance(correction, claim)
            out = {
                "claim_id": r.get("claim_id", ""),
                "dataset": dataset,
                "strategy": r.get("strategy", ""),
                "generation_type": GEN_TYPE,
                "model": MODEL_NAME,
                "claim": claim,
                "correction": correction,
                "stance": result["stance"],
                "against_prob": result["against_prob"],
                "neutral_prob": result["neutral_prob"],
                "favor_prob": result["favor_prob"]
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Saved -> {output_file}", flush=True)

print("\nDone!", flush=True)
