import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "/scratch/s6207529/hf_cache/models--facebook--bart-large-mnli/snapshots/d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"

print("Loading Tokenizer and BART-MNLI Model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()
print(f"Model loaded on {device}!", flush=True)

# NLI labels for BART-MNLI: 0=contradiction, 1=neutral, 2=entailment
nli_labels = ["contradiction", "neutral", "entailment"]
stance_map = {"contradiction": "AGAINST", "neutral": "NEUTRAL", "entailment": "FAVOR"}

records = []
with open("/scratch/s6207529/Thesis_Project_Final/models/llama3.1-8b/outputs/cleaned/pubhealth_cleaned.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 5: break
        records.append(json.loads(line))

print("\n--- Starting Stance Detection ---", flush=True)
for r in records:
    claim = r.get("claim", "")
    correction = r.get("clean_correction", "")
    strategy = r.get("strategy", "")

    # Premise = correction, Hypothesis = false claim
    inputs = tokenizer(correction, claim, return_tensors="pt",
                       truncation=True, max_length=512).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = logits.softmax(dim=1)[0].tolist()

    pred_label = nli_labels[int(torch.argmax(logits).item())]
    stance = stance_map[pred_label]

    print(f"\nStrategy : {strategy}")
    print(f"Claim     : {claim[:80]}...")
    print(f"Correction: {correction[:80]}...")
    print(f"Stance    : {stance}")
    print(f"Scores    -> AGAINST: {probs[0]*100:.1f}% | NEUTRAL: {probs[1]*100:.1f}% | FAVOR: {probs[2]*100:.1f}%")

print("\nDone!", flush=True)
