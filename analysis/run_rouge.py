#!/usr/bin/env python3
import json, os, glob, pandas as pd
from rouge_score import rouge_scorer

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR   = f"{PROJECT_ROOT}"
MODELS_DIR = f"{BASE_DIR}/models"
OUTPUT_DIR = f"{BASE_DIR}/rouge_results"

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]
CONDITIONS = {"zs": "outputs/cleaned", "ki": "outputs_ki/cleaned"}

def load_records(model, path):
    records = []
    for fp in sorted(glob.glob(f"{MODELS_DIR}/{model}/{path}/*.jsonl")):
        with open(fp, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: records.append(json.loads(line))
                    except: continue
    return records

def score_records(records, scorer):
    results, skipped = [], 0
    for rec in records:
        pred = (rec.get("clean_correction") or "").strip()
        ref  = (rec.get("explanation")      or "").strip()
        if not pred or not ref:
            skipped += 1
            continue
        s = scorer.score(ref, pred)
        results.append({
            "claim_id": rec.get("claim_id"),
            "dataset":  rec.get("dataset"),
            "strategy": rec.get("strategy"),
            "rouge1":   round(s["rouge1"].fmeasure, 4),
            "rouge2":   round(s["rouge2"].fmeasure, 4),
            "rougeL":   round(s["rougeL"].fmeasure, 4),
        })
    return results, skipped

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
    all_rows = []

    for model in MODELS:
        print(f"\nModel: {model}")
        for condition, path in CONDITIONS.items():
            records = load_records(model, path)
            if not records:
                print(f"  [{condition.upper()}] no files found"); continue
            scores, skipped = score_records(records, scorer)
            for s in scores:
                s["model"] = model; s["condition"] = condition
                all_rows.append(s)
            print(f"  [{condition.upper()}] {len(scores)} scored | {skipped} skipped")

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{OUTPUT_DIR}/rouge_raw.csv", index=False)

    summary = df.groupby(["model","condition"])[["rouge1","rouge2","rougeL"]].mean().round(4)
    summary.to_csv(f"{OUTPUT_DIR}/rouge_summary.csv")

    detailed = df.groupby(["model","condition","dataset","strategy"])[["rouge1","rouge2","rougeL"]].mean().round(4).reset_index()
    detailed.to_csv(f"{OUTPUT_DIR}/rouge_detailed.csv", index=False)

    print("\n=== SUMMARY ===")
    print(summary.to_string())
    print("\n=== DETAILED ===")
    print(detailed.to_string(index=False))

if __name__ == "__main__":
    main()
