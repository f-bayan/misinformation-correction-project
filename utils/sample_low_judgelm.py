import json, glob, re, csv, random

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

random.seed(42)

BASE = f"{PROJECT_ROOT}/judgelm_data"

def parse_judgements(model, condition):
    results = []
    fpath = f"{BASE}/{model}_{condition}_judgements.jsonl"
    try:
        with open(fpath) as f:
            for line in f:
                r = json.loads(line)
                pred = r.get("pred_text","")
                match = re.match(r"^(\d+(?:\.\d+)?)", pred.strip())
                if not match: continue
                score = float(match.group(1))
                if score > 5: continue
                qid = r.get("question_id","")
                parts = qid.split("_")
                dataset = parts[0]
                claim_id = parts[1] if len(parts)>1 else ""
                strategy = "_".join(parts[2:]) if len(parts)>2 else ""
                claim = r.get("question_body","").replace("The following claim has been verified as FALSE by professional fact-checkers. Evaluate the quality of the correction provided.\n\nFALSE CLAIM: ","")
                results.append({
                    "model": model, "condition": condition,
                    "dataset": dataset, "claim_id": claim_id,
                    "strategy": strategy, "score": score,
                    "false_claim": claim,
                    "correction": r.get("answer2_body",""),
                    "judgelm_explanation": pred.strip()
                })
    except FileNotFoundError:
        pass
    return results

sample = []

# ALL rare KI failures
for model, condition in [("qwen2.5-7b","ki"),("qwen3-4b-thinking","ki"),
                          ("qwen3-4b","ki"),("llama3.1-8b","ki"),
                          ("llama3.2-3b","ki"),("olmo3-7b","ki"),
                          ("qwen2.5-3b","ki")]:
    sample += parse_judgements(model, condition)

# Random 15 from mistral-7b KI (most interesting)
mistral_ki = parse_judgements("mistral-7b", "ki")
sample += random.sample(mistral_ki, min(15, len(mistral_ki)))

# Random 10 from llama3.2-3b ZS (worst ZS)
llama_zs = parse_judgements("llama3.2-3b", "zs")
sample += random.sample(llama_zs, min(10, len(llama_zs)))

sample.sort(key=lambda x: (x["model"], x["condition"], x["score"]))

with open(f"{PROJECT_ROOT}/judgelm_manual_sample.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["model","condition","dataset","claim_id","strategy","score","false_claim","correction","judgelm_explanation"])
    w.writeheader()
    w.writerows(sample)

print(f"Total in sample: {len(sample)}")
for r in sample:
    print(f"  {r['model']} {r['condition']}: score={r['score']}")
