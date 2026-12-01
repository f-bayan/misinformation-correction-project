import json, glob, os, random
import pandas as pd

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR   = f"{PROJECT_ROOT}"
MODELS_DIR = f"{BASE_DIR}/models"
DATA_DIR   = f"{BASE_DIR}/data"
OUTPUT_DIR = f"{BASE_DIR}"

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]
CONDITIONS = {"zs": "outputs/cleaned", "ki": "outputs_ki/cleaned"}
VALID_STRATEGIES = {"alternative_explanation", "truth_sandwich"}
STRATEGY_MAP = {
    "alternative explanation": "alternative_explanation",
    "truth sandwich": "truth_sandwich",
    "fact-myth-fact": "truth_sandwich",
    "Alternative Explanation": "alternative_explanation",
    "Strategy to correct the claim": None,
    None: None,
}

def normalize(strategy):
    if strategy in VALID_STRATEGIES: return strategy
    return STRATEGY_MAP.get(strategy, None)

# Load all corrections
print("Loading all corrections...")
all_corrections = []
for model in MODELS:
    for condition, path in CONDITIONS.items():
        for fp in sorted(glob.glob(f"{MODELS_DIR}/{model}/{path}/*.jsonl")):
            with open(fp) as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        r = json.loads(line)
                        strategy = normalize(r.get("strategy"))
                        if strategy is None: continue
                        correction = (r.get("clean_correction") or "").strip()
                        if not correction: continue
                        all_corrections.append({
                            "model"     : model,
                            "condition" : condition,
                            "dataset"   : r.get("dataset"),
                            "strategy"  : strategy,
                            "claim_id"  : str(r.get("claim_id")),
                            "claim"     : (r.get("claim") or "").strip(),
                            "correction": correction,
                            "explanation": (r.get("explanation") or "").strip(),
                        })
                    except: continue

df_all = pd.DataFrame(all_corrections)
print(f"  Total corrections loaded: {len(df_all)}")

# Sample 5 claim_ids from each dataset
random.seed(42)

# Get claim_ids that appear in ALL models and BOTH conditions
ph_ids = df_all[df_all["dataset"]=="pubhealth"]["claim_id"].value_counts()
cf_ids = df_all[df_all["dataset"]=="climatefever"]["claim_id"].value_counts()

# Pick IDs that have full coverage (appear in most conditions)
ph_candidates = ph_ids[ph_ids >= 20].index.tolist()
cf_candidates = cf_ids[cf_ids >= 20].index.tolist()

sample_ph = random.sample(ph_candidates, min(5, len(ph_candidates)))
sample_cf = random.sample(cf_candidates, min(5, len(cf_candidates)))

print(f"  Sampled PubHealth IDs: {sample_ph}")
print(f"  Sampled ClimateFever IDs: {sample_cf}")

sampled_ids = sample_ph + sample_cf
df_sample = df_all[df_all["claim_id"].isin(sampled_ids)].copy()
print(f"  Sample rows: {len(df_sample)}")

print("Loading JudgeLM scores...")
judgelm_rows = []
for model in MODELS:
    for condition in ["zs", "ki"]:
        fp = f"{BASE_DIR}/judgelm_data/{model}_{condition}_judgements.jsonl"
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line)
                    score_text = (r.get("pred_text") or "").split("\n")[0].strip()
                    try: score = float(score_text)
                    except: score = None
                    judgelm_rows.append({
                        "model"     : model,
                        "condition" : condition,
                        "claim_id"  : str(r.get("question_id","")).split("_")[0],
                        "strategy"  : normalize("_".join(str(r.get("question_id","")).split("_")[1:])) if "_" in str(r.get("question_id","")) else None,
                        "judgelm_score": score,
                    })
                except: continue

df_judgelm = pd.DataFrame(judgelm_rows)
print(f"  JudgeLM rows: {len(df_judgelm)}")

print("Loading ROUGE scores...")
rouge_path = f"{BASE_DIR}/rouge_results/rouge_raw_fixed.csv"
if os.path.exists(rouge_path):
    df_rouge = pd.read_csv(rouge_path)
    df_rouge["claim_id"] = df_rouge["claim_id"].astype(str)
else:
    df_rouge = pd.DataFrame()
    print("  WARNING: ROUGE file not found")

print("Loading Readability scores...")
read_path = f"{BASE_DIR}/readability_results/readability_raw.csv"
if os.path.exists(read_path):
    df_read = pd.read_csv(read_path)
    df_read["claim_id"] = df_read["claim_id"].astype(str)
else:
    df_read = pd.DataFrame()
    print("  WARNING: Readability file not found")

print("Loading UD Profiling scores...")
ud_path = f"{BASE_DIR}/ud_profiling_results/ud_raw.csv"
if os.path.exists(ud_path):
    df_ud = pd.read_csv(ud_path)
    df_ud["claim_id"] = df_ud["claim_id"].astype(str)
    # Keep only key UD features
    ud_keep = ["model","condition","dataset","strategy","claim_id",
               "corr_n_tokens","corr_avg_sent_len","corr_avg_tree_depth",
               "corr_subord_ratio","corr_ttr"]
    df_ud = df_ud[[c for c in ud_keep if c in df_ud.columns]]
else:
    df_ud = pd.DataFrame()
    print("  WARNING: UD Profiling file not found")

print("Loading Stance scores...")
stance_rows = []
for model in MODELS:
    stance_dir = f"{MODELS_DIR}/{model}/stance_detection"
    if not os.path.exists(stance_dir): continue
    for fp in glob.glob(f"{stance_dir}/*.jsonl"):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line)
                    # Determine condition from filename
                    fname = os.path.basename(fp)
                    condition = "ki" if "ki" in fname or "injection" in fname else "zs"
                    stance_rows.append({
                        "model"           : model,
                        "condition"       : condition,
                        "claim_id"        : str(r.get("claim_id","")),
                        "strategy"        : normalize(r.get("strategy")),
                        "stance_label"    : r.get("stance_label"),
                        "score_against"   : r.get("score_contradiction") or r.get("score_against"),
                        "score_favor"     : r.get("score_entailment") or r.get("score_favor"),
                        "score_neutral"   : r.get("score_neutral"),
                    })
                except: continue

df_stance = pd.DataFrame(stance_rows)
print(f"  Stance rows: {len(df_stance)}")

# Merge everything 
print("Merging all scores...")
merge_keys = ["model","condition","dataset","strategy","claim_id"]

df_out = df_sample.copy()

# Merge ROUGE
if not df_rouge.empty:
    df_rouge_m = df_rouge[merge_keys + ["rouge1","rouge2","rougeL"]].copy()
    df_out = df_out.merge(df_rouge_m, on=merge_keys, how="left")

# Merge Readability
if not df_read.empty:
    df_read_m = df_read[merge_keys + ["smog_correction","dale_correction"]].copy()
    df_out = df_out.merge(df_read_m, on=merge_keys, how="left")

# Merge UD Profiling
if not df_ud.empty:
    ud_merge_keys = [k for k in merge_keys if k in df_ud.columns]
    df_out = df_out.merge(df_ud, on=ud_merge_keys, how="left")

# Merge Stance
if not df_stance.empty:
    stance_keys = ["model","condition","claim_id","strategy"]
    df_stance_m = df_stance[stance_keys + ["stance_label",
                 "score_against","score_favor","score_neutral"]].copy()
    df_stance_m = df_stance_m.drop_duplicates(subset=stance_keys)
    df_out = df_out.merge(df_stance_m, on=stance_keys, how="left")# Merge JudgeLM
if not df_judgelm.empty:
    jlm_keys = ["model","condition","claim_id","strategy"]
    df_judgelm_m = df_judgelm[jlm_keys + ["judgelm_score"]].drop_duplicates(subset=jlm_keys)
    df_out = df_out.merge(df_judgelm_m, on=jlm_keys, how="left")

out_path = f"{OUTPUT_DIR}/qualitative_sample.csv"
df_out.to_csv(out_path, index=False)
print(f"\nSaved {len(df_out)} rows to {out_path}")
print(f"Columns: {list(df_out.columns)}")
print("\nSample claim IDs used:")
for cid in sampled_ids:
    sample_row = df_out[df_out["claim_id"]==cid].iloc[0] if len(df_out[df_out["claim_id"]==cid]) > 0 else None
    if sample_row is not None:
        print(f"  [{sample_row['dataset']}] ID={cid}: {sample_row['claim'][:80]}...")

