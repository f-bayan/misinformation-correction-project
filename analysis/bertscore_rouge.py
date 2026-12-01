import transformers.utils.import_utils
import transformers.modeling_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None
import json
import os
import sys
import numpy as np
from scipy import stats

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



ZERO_SHOT_FILES = {
    "pubhealth": f"{PROJECT_ROOT}/outputs/cleaned/pubhealth_cleaned.jsonl",
    "climatefever": f"{PROJECT_ROOT}/outputs/cleaned/climatefever_cleaned.jsonl"
}

# Knowledge injection cleaned outputs
KI_FILES = {
    "pubhealth": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/pubhealth_cleaned.jsonl",
    "climatefever": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/climatefever_cleaned.jsonl"
}

OUTPUT_DIR = f"{PROJECT_ROOT}/similarity_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LOAD DATA
def load_records(file_path):
    """Load JSONL records into a dict keyed by (claim_id, strategy)."""
    records = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            key = (str(r.get("claim_id", "")), r.get("strategy", ""))
            correction = r.get("clean_correction", "")
            explanation = r.get("explanation", "")
            if correction and len(correction.strip()) > 10:
                records[key] = {
                    "claim_id": r.get("claim_id", ""),
                    "strategy": r.get("strategy", ""),
                    "dataset": r.get("dataset", ""),
                    "claim": r.get("claim", ""),
                    "correction": correction.strip(),
                    "explanation": explanation.strip() if explanation else ""
                }
    return records

# COMPUTE METRICS
def compute_bertscore(corrections, explanations):
    """Compute BERTScore between corrections and explanations."""
    from bert_score import score as bert_score
    
    print("  Computing BERTScore...", flush=True)
    P, R, F1 = bert_score(
        corrections,
        explanations,
        model_type="roberta-large",
        lang="en",
        verbose=False,
        device="cuda"
    )
    return {
        "precision": [p.item() for p in P],
        "recall": [r.item() for r in R],
        "f1": [f.item() for f in F1]
    }


def compute_rouge(corrections, explanations):
    """Compute ROUGE-L between corrections and explanations."""
    from rouge_score import rouge_scorer
    
    print("  Computing ROUGE-L...", flush=True)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    
    results = {"precision": [], "recall": [], "fmeasure": []}
    for corr, expl in zip(corrections, explanations):
        scores = scorer.score(expl, corr)  # reference=explanation, hypothesis=correction
        results["precision"].append(scores["rougeL"].precision)
        results["recall"].append(scores["rougeL"].recall)
        results["fmeasure"].append(scores["rougeL"].fmeasure)
    
    return results

# MAIN ANALYSIS
def analyse_dataset(dataset_name, zs_file, ki_file):
    """Run full analysis for one dataset."""
    print(f"\n{'='*60}", flush=True)
    print(f"  DATASET: {dataset_name.upper()}", flush=True)
    print(f"{'='*60}", flush=True)
    
    # Load records
    zs_records = load_records(zs_file)
    ki_records = load_records(ki_file)
    
    print(f"  Zero-shot records: {len(zs_records)}", flush=True)
    print(f"  Knowledge injection records: {len(ki_records)}", flush=True)
    
    # Find matching keys (same claim_id + strategy in both)
    common_keys = set(zs_records.keys()) & set(ki_records.keys())
    print(f"  Common keys (matched pairs): {len(common_keys)}", flush=True)
    
    # Prepare paired data
    zs_corrections = []
    ki_corrections = []
    explanations = []
    strategies = []
    claim_ids = []
    
    for key in sorted(common_keys):
        zs_r = zs_records[key]
        ki_r = ki_records[key]
        explanation = zs_r["explanation"]
        
        # Skip if no explanation
        if not explanation or len(explanation.strip()) < 10:
            continue
        
        zs_corrections.append(zs_r["correction"])
        ki_corrections.append(ki_r["correction"])
        explanations.append(explanation)
        strategies.append(zs_r["strategy"])
        claim_ids.append(zs_r["claim_id"])
    
    print(f"  Pairs with valid explanations: {len(zs_corrections)}", flush=True)
    
    if len(zs_corrections) == 0:
        print("  WARNING: No valid pairs found!", flush=True)
        return None
    
    # BERTScore: correction vs explanation
    print(f"\n BERTScore: Correction vs Explanation", flush=True)
    
    zs_bert = compute_bertscore(zs_corrections, explanations)
    ki_bert = compute_bertscore(ki_corrections, explanations)
    
    zs_bert_mean = np.mean(zs_bert["f1"])
    ki_bert_mean = np.mean(ki_bert["f1"])
    t_bert, p_bert = stats.ttest_rel(zs_bert["f1"], ki_bert["f1"])
    
    print(f"  Zero-shot BERTScore F1:          {zs_bert_mean:.4f}", flush=True)
    print(f"  Knowledge Injection BERTScore F1: {ki_bert_mean:.4f}", flush=True)
    print(f"  Difference:                       {ki_bert_mean - zs_bert_mean:+.4f}", flush=True)
    print(f"  Paired t-test: t={t_bert:.4f}, p={p_bert:.6f} {'(significant)' if p_bert < 0.05 else '(not significant)'}", flush=True)
    
    # ROUGE-L: correction vs explanation
    print(f"\nROUGE-L: Correction vs Explanation", flush=True)
    
    zs_rouge = compute_rouge(zs_corrections, explanations)
    ki_rouge = compute_rouge(ki_corrections, explanations)
    
    zs_rouge_mean = np.mean(zs_rouge["fmeasure"])
    ki_rouge_mean = np.mean(ki_rouge["fmeasure"])
    t_rouge, p_rouge = stats.ttest_rel(zs_rouge["fmeasure"], ki_rouge["fmeasure"])
    
    print(f"  Zero-shot ROUGE-L F:              {zs_rouge_mean:.4f}", flush=True)
    print(f"  Knowledge Injection ROUGE-L F:    {ki_rouge_mean:.4f}", flush=True)
    print(f"  Difference:                       {ki_rouge_mean - zs_rouge_mean:+.4f}", flush=True)
    print(f"  Paired t-test: t={t_rouge:.4f}, p={p_rouge:.6f} {'(significant)' if p_rouge < 0.05 else '(not significant)'}", flush=True)
    
    # BERTScore: zero-shot vs knowledge injection (direct comparison)
    print(f"\nBERTScore: Zero-Shot vs Knowledge Injection (direct", flush=True)
    
    zs_vs_ki_bert = compute_bertscore(zs_corrections, ki_corrections)
    zs_vs_ki_mean = np.mean(zs_vs_ki_bert["f1"])
    
    print(f"  BERTScore F1 (ZS vs KI):         {zs_vs_ki_mean:.4f}", flush=True)
    print(f"  (Higher = more similar between the two generation methods)", flush=True)
    
    # Strategy breakdown 
    print(f"\nStrategy Breakdown", flush=True)
    
    for strat in ["alternative_explanation", "truth_sandwich"]:
        strat_idx = [i for i, s in enumerate(strategies) if s == strat]
        if not strat_idx:
            continue
        
        zs_bert_strat = np.mean([zs_bert["f1"][i] for i in strat_idx])
        ki_bert_strat = np.mean([ki_bert["f1"][i] for i in strat_idx])
        zs_rouge_strat = np.mean([zs_rouge["fmeasure"][i] for i in strat_idx])
        ki_rouge_strat = np.mean([ki_rouge["fmeasure"][i] for i in strat_idx])
        
        print(f"\n  {strat}:", flush=True)
        print(f"    BERTScore F1:  ZS={zs_bert_strat:.4f}  KI={ki_bert_strat:.4f}  diff={ki_bert_strat-zs_bert_strat:+.4f}", flush=True)
        print(f"    ROUGE-L F:     ZS={zs_rouge_strat:.4f}  KI={ki_rouge_strat:.4f}  diff={ki_rouge_strat-zs_rouge_strat:+.4f}", flush=True)
    
    results = []
    for i in range(len(zs_corrections)):
        results.append({
            "dataset": dataset_name,
            "claim_id": claim_ids[i],
            "strategy": strategies[i],
            "zs_bertscore_f1": round(zs_bert["f1"][i], 4),
            "ki_bertscore_f1": round(ki_bert["f1"][i], 4),
            "zs_vs_ki_bertscore_f1": round(zs_vs_ki_bert["f1"][i], 4),
            "zs_rouge_l": round(zs_rouge["fmeasure"][i], 4),
            "ki_rouge_l": round(ki_rouge["fmeasure"][i], 4),
            "bertscore_diff": round(ki_bert["f1"][i] - zs_bert["f1"][i], 4),
            "rouge_diff": round(ki_rouge["fmeasure"][i] - zs_rouge["fmeasure"][i], 4)
        })
    
    out_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_similarity_results.jsonl")
    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  Saved {len(results)} detailed results -> {out_file}", flush=True)
    
    return {
        "dataset": dataset_name,
        "n_pairs": len(zs_corrections),
        "zs_bertscore_f1": round(zs_bert_mean, 4),
        "ki_bertscore_f1": round(ki_bert_mean, 4),
        "bertscore_diff": round(ki_bert_mean - zs_bert_mean, 4),
        "bertscore_p": round(p_bert, 6),
        "zs_rouge_l": round(zs_rouge_mean, 4),
        "ki_rouge_l": round(ki_rouge_mean, 4),
        "rouge_diff": round(ki_rouge_mean - zs_rouge_mean, 4),
        "rouge_p": round(p_rouge, 6),
        "zs_vs_ki_bertscore": round(zs_vs_ki_mean, 4)
    }


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("BERTScore + ROUGE-L Comparison", flush=True)
    print("Zero-Shot vs Knowledge Injection", flush=True)
    print("=" * 60, flush=True)
    
    all_summaries = []
    
    for dataset_name in ["pubhealth", "climatefever"]:
        zs_file = ZERO_SHOT_FILES[dataset_name]
        ki_file = KI_FILES[dataset_name]
        
        if not os.path.exists(zs_file):
            print(f"\n  WARNING: Zero-shot file not found: {zs_file}", flush=True)
            continue
        if not os.path.exists(ki_file):
            print(f"\n  WARNING: KI file not found: {ki_file}", flush=True)
            continue
        
        summary = analyse_dataset(dataset_name, zs_file, ki_file)
        if summary:
            all_summaries.append(summary)
    
    print(f"\n{'='*60}", flush=True)
    print(f"  FINAL SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  {'Dataset':<15} {'Metric':<12} {'Zero-Shot':>10} {'Knowl.Inj.':>12} {'Diff':>8} {'p-value':>10} {'Sig':>5}", flush=True)
    print(f"  {'-'*72}", flush=True)
    
    for s in all_summaries:
        bert_sig = "YES" if s["bertscore_p"] < 0.05 else "no"
        rouge_sig = "YES" if s["rouge_p"] < 0.05 else "no"
        print(f"  {s['dataset']:<15} {'BERTScore':.<12} {s['zs_bertscore_f1']:>10.4f} {s['ki_bertscore_f1']:>12.4f} {s['bertscore_diff']:>+8.4f} {s['bertscore_p']:>10.6f} {bert_sig:>5}", flush=True)
        print(f"  {'':<15} {'ROUGE-L':.<12} {s['zs_rouge_l']:>10.4f} {s['ki_rouge_l']:>12.4f} {s['rouge_diff']:>+8.4f} {s['rouge_p']:>10.6f} {rouge_sig:>5}", flush=True)
        print(f"  {'':<15} {'ZS vs KI':.<12} {s['zs_vs_ki_bertscore']:>10.4f}", flush=True)
    
    # Save summary
    summary_file = os.path.join(OUTPUT_DIR, "similarity_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n  Summary saved -> {summary_file}", flush=True)
    
    print(f"\nDone!", flush=True)