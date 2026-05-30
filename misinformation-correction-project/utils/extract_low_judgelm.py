import json, glob, re, csv

BASE = "/scratch/s6207529/Thesis_Project_Final/judgelm_data"
files = glob.glob(f"{BASE}/*_judgements.jsonl")

results = []
for fpath in files:
    fname = fpath.split("/")[-1].replace("_judgements.jsonl","")
    parts = fname.rsplit("_", 1)
    model = parts[0]
    condition = parts[1]

    with open(fpath) as f:
        for line in f:
            r = json.loads(line)
            pred = r.get("pred_text","")
            # Extract score from start of pred_text
            match = re.match(r"^(\d+(?:\.\d+)?)", pred.strip())
            if not match:
                continue
            score = float(match.group(1))
            if score > 5:
                continue

            qid = r.get("question_id","")
            # parse: dataset_claimid_strategy
            parts2 = qid.split("_")
            dataset = parts2[0]
            claim_id = parts2[1] if len(parts2) > 1 else ""
            strategy = "_".join(parts2[2:]) if len(parts2) > 2 else ""

            results.append({
                "model": model,
                "condition": condition,
                "dataset": dataset,
                "claim_id": claim_id,
                "strategy": strategy,
                "score": score,
                "false_claim": r.get("question_body","").replace("The following claim has been verified as FALSE by professional fact-checkers. Evaluate the quality of the correction provided.\n\nFALSE CLAIM: ",""),
                "correction": r.get("answer2_body",""),
                "judgelm_explanation": pred.strip()
            })

results.sort(key=lambda x: (x["model"], x["condition"], x["score"]))

with open("/scratch/s6207529/low_judgelm_scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model","condition","dataset","claim_id","strategy","score","false_claim","correction","judgelm_explanation"])
    w.writeheader()
    w.writerows(results)

print(f"Total ≤5 records: {len(results)}")
from collections import Counter
by_model_cond = Counter((r["model"], r["condition"]) for r in results)
for k,v in sorted(by_model_cond.items()):
    print(f"  {k[0]} {k[1]}: {v}")
