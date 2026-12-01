import json, glob, os
import pandas as pd

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PAIRWISE_DIR = f"{PROJECT_ROOT}/pairwise_data"
OUTPUT_DIR   = f"{PROJECT_ROOT}/pairwise_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]

def parse_score(pred_text):
    try:
        line = (pred_text or "").split("\n")[0].strip()
        parts = line.split()
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
        return None, None
    except:
        return None, None

rows = []

# ZS vs KI 
print("Parsing ZS vs KI...")
for model in MODELS:
    fp = f"{PAIRWISE_DIR}/{model}_zs_vs_ki_judgements.jsonl"
    if not os.path.exists(fp):
        print(f"  Missing: {fp}")
        continue

    counts = {"zs_wins":0,"ki_wins":0,"ties":0,"invalid":0,"total":0}
    with open(fp) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                r = json.loads(line)
                score1, score2 = parse_score(r.get("pred_text",""))
                a1_id = r.get("answer1_model_id","")
                a2_id = r.get("answer2_model_id","")
                counts["total"] += 1

                if score1 is None or score2 is None:
                    counts["invalid"] += 1
                    continue

                if score1 > score2:
                    actual_winner = a1_id
                elif score2 > score1:
                    actual_winner = a2_id
                else:
                    counts["ties"] += 1
                    continue

                if actual_winner.endswith("_zs"):
                    counts["zs_wins"] += 1
                elif actual_winner.endswith("_ki"):
                    counts["ki_wins"] += 1

            except Exception as e:
                print(f"  Error: {e}")
                counts["invalid"] += 1
                continue

    valid = counts["total"] - counts["invalid"]
    ki_rate = counts["ki_wins"] / valid * 100 if valid > 0 else 0

    rows.append({
        "comparison" : "ZS_vs_KI",
        "model"      : model,
        "total"      : counts["total"],
        "ki_wins"    : counts["ki_wins"],
        "zs_wins"    : counts["zs_wins"],
        "ties"       : counts["ties"],
        "invalid"    : counts["invalid"],
        "ki_win_rate": round(ki_rate, 1),
        "zs_win_rate": round(counts["zs_wins"]/valid*100 if valid>0 else 0, 1),
    })
    print(f"  {model}: KI={counts['ki_wins']} ZS={counts['zs_wins']} Ties={counts['ties']} Invalid={counts['invalid']} | KI win rate={ki_rate:.1f}%")

# AE vs TS 
print("\nParsing AE vs TS...")
for model in MODELS:
    for cond in ["zs","ki"]:
        fp = f"{PAIRWISE_DIR}/{model}_{cond}_ae_vs_ts_judgements.jsonl"
        if not os.path.exists(fp):
            print(f"  Missing: {fp}")
            continue

        counts = {"ae_wins":0,"ts_wins":0,"ties":0,"invalid":0,"total":0}
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line)
                    score1, score2 = parse_score(r.get("pred_text",""))
                    a1_id = r.get("answer1_model_id","")
                    a2_id = r.get("answer2_model_id","")
                    counts["total"] += 1

                    if score1 is None or score2 is None:
                        counts["invalid"] += 1
                        continue

                    if score1 > score2:
                        actual_winner = a1_id
                    elif score2 > score1:
                        actual_winner = a2_id
                    else:
                        counts["ties"] += 1
                        continue

                    # Fix: use endswith to avoid partial match issues
                    if actual_winner.endswith("_ae"):
                        counts["ae_wins"] += 1
                    elif actual_winner.endswith("_ts"):
                        counts["ts_wins"] += 1

                except Exception as e:
                    print(f"  Error: {e}")
                    counts["invalid"] += 1
                    continue

        valid = counts["total"] - counts["invalid"]
        ts_rate = counts["ts_wins"] / valid * 100 if valid > 0 else 0
        ae_rate = counts["ae_wins"] / valid * 100 if valid > 0 else 0

        rows.append({
            "comparison" : f"AE_vs_TS_{cond.upper()}",
            "model"      : model,
            "total"      : counts["total"],
            "ae_wins"    : counts["ae_wins"],
            "ts_wins"    : counts["ts_wins"],
            "ties"       : counts["ties"],
            "invalid"    : counts["invalid"],
            "ts_win_rate": round(ts_rate, 1),
            "ae_win_rate": round(ae_rate, 1),
        })
        print(f"  {model} {cond}: TS={counts['ts_wins']} AE={counts['ae_wins']} Ties={counts['ties']} Invalid={counts['invalid']} | TS rate={ts_rate:.1f}%")

# Save
df = pd.DataFrame(rows)
df.to_csv(f"{OUTPUT_DIR}/pairwise_summary.csv", index=False)
print(f"\nSaved to {OUTPUT_DIR}/pairwise_summary.csv")

print("\n=== ZS vs KI SUMMARY ===")
zs_ki = df[df["comparison"]=="ZS_vs_KI"][
    ["model","ki_wins","zs_wins","ties","invalid","ki_win_rate"]
]
print(zs_ki.to_string(index=False))

print("\n=== AE vs TS SUMMARY (ZS condition) ===")
ae_ts_zs = df[df["comparison"]=="AE_vs_TS_ZS"][
    ["model","ae_wins","ts_wins","ties","invalid","ts_win_rate"]
]
print(ae_ts_zs.to_string(index=False))

print("\n=== AE vs TS SUMMARY (KI condition) ===")
ae_ts_ki = df[df["comparison"]=="AE_vs_TS_KI"][
    ["model","ae_wins","ts_wins","ties","invalid","ts_win_rate"]
]
print(ae_ts_ki.to_string(index=False))
