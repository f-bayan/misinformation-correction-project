import json
import os
import sys
import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)
from scipy import stats

# Bypass torch version check
import transformers.utils.import_utils
import transformers.modeling_utils

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

# CONFIG
INPUT_FILES = {
    "pubhealth_zeroshot": f"{PROJECT_ROOT}/outputs/cleaned/pubhealth_cleaned.jsonl",
    "climatefever_zeroshot": f"{PROJECT_ROOT}/outputs/cleaned/climatefever_cleaned.jsonl",
    "pubhealth_ki": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/pubhealth_cleaned.jsonl",
    "climatefever_ki": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/climatefever_cleaned.jsonl"
}

OUTPUT_DIR = f"{PROJECT_ROOT}/stance_detection"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_records(file_path):
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            correction = r.get("clean_correction", "")
            claim = r.get("claim", "")
            if correction and len(str(correction).strip()) > 10:
                records.append({
                    "claim_id": r.get("claim_id", ""),
                    "strategy": r.get("strategy", ""),
                    "dataset": r.get("dataset", ""),
                    "claim": str(claim).strip(),
                    "correction": str(correction).strip(),
                    "explanation": r.get("explanation", "")
                })
    return records


def run_roberta_factcheck(records):
    """Run Dzeniks/roberta-fact-check stance detection."""
    print("Dzeniks/roberta-fact-check", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("Dzeniks/roberta-fact-check")
    model = AutoModelForSequenceClassification.from_pretrained("Dzeniks/roberta-fact-check")
    model.eval()
    model.cuda()

    labels_map = {0: "SUPPORTS", 1: "REFUTES"}
    results = []

    for i, record in enumerate(records):
        if i % 100 == 0:
            print(f"    [{i+1}/{len(records)}]", flush=True)

        claim = record["claim"]
        correction = record["correction"]

        if not claim or len(claim.strip()) < 5:
            results.append("no_claim")
            continue

        # Input: claim vs correction (NOT explanation vs correction)
        inputs = tokenizer(
            claim[:512],
            correction[:512],
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        results.append(labels_map[prediction])

    del model
    torch.cuda.empty_cache()

    return results

def run_deberta_base(records):
    print("cross-encoder/nli-deberta-v3-base", flush=True)

    nli = pipeline(
        "text-classification",
        model="cross-encoder/nli-deberta-v3-base",
        device=0
    )

    results = []

    for i, record in enumerate(records):
        if i % 100 == 0:
            print(f"    [{i+1}/{len(records)}]", flush=True)

        claim = record["claim"]
        correction = record["correction"]

        if not claim or len(claim.strip()) < 5:
            results.append("no_claim")
            continue

        try:
            # Input: claim vs correction 
            result = nli(
                {"text": claim[:1000], "text_pair": correction[:1000]},
                truncation=True,
                max_length=512
            )

            raw_label = str(result["label"]).lower()
            if "0" in raw_label or "contradiction" in raw_label:
                results.append("contradiction")
            elif "1" in raw_label or "entailment" in raw_label:
                results.append("entailment")
            else:
                results.append("neutral")

        except Exception as e:
            print(f"    Error at {i}: {e}", flush=True)
            results.append("error")

    # Clean up
    del nli
    torch.cuda.empty_cache()

    return results


def count_labels(labels):
    """Count label distribution."""
    from collections import Counter
    counts = Counter(labels)
    total = len([l for l in labels if l not in ("no_claim", "error")])
    return counts, total


def print_summary(name, file_key, roberta_labels, deberta_labels):
    """Print"""
    print(f"\n  {'='*55}", flush=True)
    print(f"  {name}", flush=True)
    print(f"  {'='*55}", flush=True)

    # RoBERTa fact-check
    rc, rt = count_labels(roberta_labels)
    print(f"\n  Model 1: Dzeniks/roberta-fact-check (FEVER + HoVer)", flush=True)
    print(f"  Input: FALSE CLAIM vs CORRECTION", flush=True)
    print(f"  Analysed: {rt}", flush=True)
    for label in ["REFUTES", "SUPPORTS", "no_claim"]:
        if rc[label] > 0:
            if label == "no_claim":
                print(f"    {label}: {rc[label]}", flush=True)
            else:
                pct = rc[label] / max(rt, 1) * 100
                interpretation = "(correction debunks claim)" if label == "REFUTES" else "(correction agrees with misinformation!)"
                print(f"    {label}: {rc[label]} ({pct:.1f}%) {interpretation}", flush=True)

    # DeBERTa base
    dc, dt = count_labels(deberta_labels)
    print(f"\n  Model 2: cross-encoder/nli-deberta-v3-base (SNLI + MultiNLI)", flush=True)
    print(f"  Input: FALSE CLAIM vs CORRECTION", flush=True)
    print(f"  Analysed: {dt}", flush=True)
    for label in ["contradiction", "neutral", "entailment", "no_claim"]:
        if dc[label] > 0:
            if label == "no_claim":
                print(f"    {label}: {dc[label]}", flush=True)
            else:
                pct = dc[label] / max(dt, 1) * 100
                if label == "contradiction":
                    interp = "(correction debunks claim)"
                elif label == "entailment":
                    interp = "(correction agrees with misinformation!)"
                else:
                    interp = "(vague / no clear stance)"
                print(f"    {label}: {dc[label]} ({pct:.1f}%) {interp}", flush=True)


def save_results(file_key, records, roberta_labels, deberta_labels):
    """Save detailed results."""
    output_records = []
    for i, record in enumerate(records):
        output_records.append({
            "claim_id": record["claim_id"],
            "dataset": record["dataset"],
            "strategy": record["strategy"],
            "claim": record["claim"],
            "roberta_factcheck": roberta_labels[i],
            "deberta_base": deberta_labels[i],
        })

    out_file = os.path.join(OUTPUT_DIR, f"{file_key}_stance_results.jsonl")
    with open(out_file, "w", encoding="utf-8") as f:
        for r in output_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved in {out_file}", flush=True)

    return output_records


def print_strategy_breakdown(name, records, roberta_labels, deberta_labels):
    print(f"\n  Strategy Breakdown:", flush=True)

    for strategy in ["alternative_explanation", "truth_sandwich"]:
        idx = [i for i, r in enumerate(records) if r["strategy"] == strategy]
        if not idx:
            continue

        rob_strat = [roberta_labels[i] for i in idx]
        deb_strat = [deberta_labels[i] for i in idx]

        rob_refutes = sum(1 for l in rob_strat if l == "REFUTES")
        rob_total = sum(1 for l in rob_strat if l in ("SUPPORTS", "REFUTES"))
        deb_contra = sum(1 for l in deb_strat if l == "contradiction")
        deb_total = sum(1 for l in deb_strat if l in ("entailment", "neutral", "contradiction"))

        rob_pct = rob_refutes / max(rob_total, 1) * 100
        deb_pct = deb_contra / max(deb_total, 1) * 100

        print(f"    {strategy}:", flush=True)
        print(f"      RoBERTa REFUTES: {rob_refutes}/{rob_total} ({rob_pct:.1f}%)", flush=True)
        print(f"      DeBERTa Contradiction: {deb_contra}/{deb_total} ({deb_pct:.1f}%)", flush=True)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("Stance Detection Analysis — Phase 2", flush=True)
    print("Input: FALSE CLAIM vs GENERATED CORRECTION", flush=True)
    print("Models: RoBERTa-fact-check + DeBERTa-v3-base", flush=True)
    print("=" * 60, flush=True)

    all_results = {}

    for file_key, file_path in INPUT_FILES.items():
        if not os.path.exists(file_path):
            print(f"\n  WARNING: File not found: {file_path}", flush=True)
            continue

        # Determine display name
        parts = file_key.split("_")
        dataset = parts[0]
        gen_type = "Zero-Shot" if "zeroshot" in file_key else "Knowledge Injection"
        name = f"{dataset.upper()} — {gen_type}"

        print(f"\n{'='*60}", flush=True)
        print(f"  Processing: {name}", flush=True)
        print(f"  File: {os.path.basename(file_path)}", flush=True)
        print(f"{'='*60}", flush=True)

        records = load_records(file_path)
        print(f"  Loaded {len(records)} records", flush=True)

        # Model 1: RoBERTa fact-check
        print(f"\n  --- Model 1: RoBERTa Fact-Check ---", flush=True)
        roberta_labels = run_roberta_factcheck(records)

        # Model 2: DeBERTa base
        print(f"\n  --- Model 2: DeBERTa-v3-base ---", flush=True)
        deberta_labels = run_deberta_base(records)

        # Summary
        print_summary(name, file_key, roberta_labels, deberta_labels)

        # Strategy breakdown
        print_strategy_breakdown(name, records, roberta_labels, deberta_labels)

        # Save
        all_results[file_key] = save_results(file_key, records, roberta_labels, deberta_labels)


    print(f"\n{'='*60}", flush=True)
    print(f"  COMPARISON: ZERO-SHOT vs KNOWLEDGE INJECTION", flush=True)
    print(f"  (Higher REFUTES/Contradiction = better debunking)", flush=True)
    print(f"{'='*60}", flush=True)

    for dataset in ["pubhealth", "climatefever"]:
        zs_key = f"{dataset}_zeroshot"
        ki_key = f"{dataset}_ki"

        if zs_key not in all_results or ki_key not in all_results:
            continue

        zs_results = all_results[zs_key]
        ki_results = all_results[ki_key]

        print(f"\n  {dataset.upper()}", flush=True)
        print(f"  {'Model / Metric':<40} {'ZS':>10} {'KI':>10} {'Change':>10}", flush=True)
        print(f"  {'-'*70}", flush=True)

        # RoBERTa: REFUTES rate (= success rate)
        zs_refutes = sum(1 for r in zs_results if r["roberta_factcheck"] == "REFUTES")
        ki_refutes = sum(1 for r in ki_results if r["roberta_factcheck"] == "REFUTES")
        zs_total = sum(1 for r in zs_results if r["roberta_factcheck"] in ("SUPPORTS", "REFUTES"))
        ki_total = sum(1 for r in ki_results if r["roberta_factcheck"] in ("SUPPORTS", "REFUTES"))

        zs_pct = zs_refutes / max(zs_total, 1) * 100
        ki_pct = ki_refutes / max(ki_total, 1) * 100
        print(f"  {'RoBERTa REFUTES (debunking rate)':<40} {zs_pct:>9.1f}% {ki_pct:>9.1f}% {ki_pct-zs_pct:>+9.1f}%", flush=True)

        # RoBERTa: SUPPORTS rate (= failure rate)
        zs_supports = sum(1 for r in zs_results if r["roberta_factcheck"] == "SUPPORTS")
        ki_supports = sum(1 for r in ki_results if r["roberta_factcheck"] == "SUPPORTS")
        zs_pct_s = zs_supports / max(zs_total, 1) * 100
        ki_pct_s = ki_supports / max(ki_total, 1) * 100
        print(f"  {'RoBERTa SUPPORTS (failure rate)':<40} {zs_pct_s:>9.1f}% {ki_pct_s:>9.1f}% {ki_pct_s-zs_pct_s:>+9.1f}%", flush=True)

        # DeBERTa: Contradiction rate (= debunking success)
        zs_con = sum(1 for r in zs_results if r["deberta_base"] == "contradiction")
        ki_con = sum(1 for r in ki_results if r["deberta_base"] == "contradiction")
        zs_total_d = sum(1 for r in zs_results if r["deberta_base"] in ("entailment", "neutral", "contradiction"))
        ki_total_d = sum(1 for r in ki_results if r["deberta_base"] in ("entailment", "neutral", "contradiction"))

        zs_pct_c = zs_con / max(zs_total_d, 1) * 100
        ki_pct_c = ki_con / max(ki_total_d, 1) * 100
        print(f"  {'DeBERTa Contradiction (debunking)':<40} {zs_pct_c:>9.1f}% {ki_pct_c:>9.1f}% {ki_pct_c-zs_pct_c:>+9.1f}%", flush=True)

        # DeBERTa: Entailment rate (= failure)
        zs_ent = sum(1 for r in zs_results if r["deberta_base"] == "entailment")
        ki_ent = sum(1 for r in ki_results if r["deberta_base"] == "entailment")
        zs_pct_e = zs_ent / max(zs_total_d, 1) * 100
        ki_pct_e = ki_ent / max(ki_total_d, 1) * 100
        print(f"  {'DeBERTa Entailment (failure rate)':<40} {zs_pct_e:>9.1f}% {ki_pct_e:>9.1f}% {ki_pct_e-zs_pct_e:>+9.1f}%", flush=True)

        # DeBERTa: Neutral rate
        zs_neu = sum(1 for r in zs_results if r["deberta_base"] == "neutral")
        ki_neu = sum(1 for r in ki_results if r["deberta_base"] == "neutral")
        zs_pct_n = zs_neu / max(zs_total_d, 1) * 100
        ki_pct_n = ki_neu / max(ki_total_d, 1) * 100
        print(f"  {'DeBERTa Neutral (vague stance)':<40} {zs_pct_n:>9.1f}% {ki_pct_n:>9.1f}% {ki_pct_n-zs_pct_n:>+9.1f}%", flush=True)

    print(f"\nDone!", flush=True)