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
OUTPUT_DIR = f"{BASE_DIR}"

MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]
VALID_STRATEGIES = {"alternative_explanation","truth_sandwich"}
STRATEGY_MAP = {
    "alternative explanation":"alternative_explanation",
    "truth sandwich":"truth_sandwich",
    "fact-myth-fact":"truth_sandwich",
    "Alternative Explanation":"alternative_explanation",
    "Strategy to correct the claim":None, None:None,
}

def normalize(s):
    if s in VALID_STRATEGIES: return s
    return STRATEGY_MAP.get(s, None)

print("Loading corrections...")
rows = []
for model in MODELS:
    for cond, path in [("zs","outputs/cleaned"),("ki","outputs_ki/cleaned")]:
        for fp in sorted(glob.glob(f"{MODELS_DIR}/{model}/{path}/*.jsonl")):
            with open(fp) as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        r = json.loads(line)
                        strat = normalize(r.get("strategy"))
                        if strat is None: continue
                        corr = (r.get("clean_correction") or "").strip()
                        if not corr: continue
                        rows.append({
                            "model"      : model,
                            "condition"  : cond,
                            "dataset"    : r.get("dataset"),
                            "strategy"   : strat,
                            "claim_id"   : str(r.get("claim_id")),
                            "claim"      : (r.get("claim") or "").strip(),
                            "correction" : corr,
                            "explanation": (r.get("explanation") or "").strip(),
                        })
                    except: continue
df_corr = pd.DataFrame(rows)
# Deduplicate: keep first record per model+condition+dataset+strategy+claim_id
df_corr = df_corr.drop_duplicates(subset=["model","condition","dataset","strategy","claim_id"], keep="first")
print(f"  Loaded {len(df_corr)} corrections (after dedup)")

# Sample claim IDs
random.seed(42)
ph_ids = df_corr[df_corr["dataset"]=="pubhealth"]["claim_id"].value_counts()
cf_ids = df_corr[df_corr["dataset"]=="climatefever"]["claim_id"].value_counts()
sample_ph = random.sample(ph_ids[ph_ids>=20].index.tolist(), 5)
sample_cf = random.sample(cf_ids[cf_ids>=20].index.tolist(), 5)
sampled_ids = sample_ph + sample_cf
print(f"  PubHealth IDs: {sample_ph}")
print(f"  ClimateFever IDs: {sample_cf}")
df_corr = df_corr[df_corr["claim_id"].isin(sampled_ids)].copy()

# Load JudgeLM scores 
print("Loading JudgeLM...")
jlm_rows = []
for model in MODELS:
    for cond in ["zs","ki"]:
        fp = f"{BASE_DIR}/judgelm_data/{model}_{cond}_judgements.jsonl"
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line)
                    qid = str(r.get("question_id",""))
                    parts = qid.split("_")
                    # format: dataset_claimid_strategy (strategy may have underscores)
                    dataset = parts[0]
                    claim_id = parts[1]
                    strategy = "_".join(parts[2:])
                    strategy = normalize(strategy)
                    if strategy is None: continue
                    try: score = float((r.get("pred_text") or "").split("\n")[0].strip())
                    except: score = None
                    jlm_rows.append({
                        "model":model,"condition":cond,
                        "dataset":dataset,"claim_id":claim_id,
                        "strategy":strategy,"judgelm_score":score
                    })
                except: continue
df_jlm = pd.DataFrame(jlm_rows)
print(f"  Loaded {len(df_jlm)} JudgeLM scores")

# Load Stance scores 
print("Loading Stance...")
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
                    strat = normalize(r.get("strategy"))
                    if strat is None: continue
                    stance_rows.append({
                        "model"       : r.get("model", model),
                        "condition"   : r.get("generation_type"),
                        "dataset"     : r.get("dataset"),
                        "claim_id"    : str(r.get("claim_id")),
                        "strategy"    : strat,
                        "stance"      : r.get("stance"),
                        "against_prob": r.get("against_prob"),
                        "neutral_prob": r.get("neutral_prob"),
                        "favor_prob"  : r.get("favor_prob"),
                    })
                except: continue
df_stance = pd.DataFrame(stance_rows)
print(f"  Loaded {len(df_stance)} stance scores")

# Load ROUGE 
print("Loading ROUGE...")
df_rouge = pd.read_csv(f"{BASE_DIR}/rouge_results/rouge_raw_fixed.csv")
df_rouge["claim_id"] = df_rouge["claim_id"].astype(str)

# Load Readability
print("Loading Readability...")
df_read = pd.read_csv(f"{BASE_DIR}/readability_results/readability_raw.csv")
df_read["claim_id"] = df_read["claim_id"].astype(str)

# Merge all scores into corrections 
print("Merging scores...")
keys = ["model","condition","dataset","strategy","claim_id"]

df = df_corr.copy()

df = df.merge(df_jlm[keys+["judgelm_score"]], on=keys, how="left")
df = df.merge(df_stance[keys+["stance","against_prob","neutral_prob","favor_prob"]].drop_duplicates(subset=keys), on=keys, how="left")
df = df.merge(df_rouge[keys+["rouge1","rouge2","rougeL"]].drop_duplicates(subset=keys), on=keys, how="left")
df = df.merge(df_read[keys+["smog_correction","dale_correction"]].drop_duplicates(subset=keys), on=keys, how="left")

print("Pivoting ZS/KI into same row...")

# Split ZS and KI
df_zs = df[df["condition"]=="zs"].drop(columns=["condition"])
df_ki = df[df["condition"]=="ki"].drop(columns=["condition"])

# Columns to pivot
score_cols = ["correction","judgelm_score","stance","against_prob",
              "neutral_prob","favor_prob","rouge1","rouge2","rougeL",
              "smog_correction","dale_correction"]

# Rename columns with prefix
df_zs = df_zs.rename(columns={c:f"zs_{c}" for c in score_cols})
df_ki = df_ki.rename(columns={c:f"ki_{c}" for c in score_cols})

# Common keys for joining
join_keys = ["model","dataset","strategy","claim_id"]

# Keep claim and explanation from ZS (or KI if ZS missing)
meta_cols = ["model","dataset","strategy","claim_id","claim","explanation"]
df_meta = df_zs[meta_cols].fillna("").drop_duplicates(subset=join_keys)
df_meta_ki = df_ki[meta_cols].fillna("").drop_duplicates(subset=join_keys)
df_meta = df_meta.merge(df_meta_ki, on=join_keys, suffixes=("","_ki"), how="outer")
df_meta["claim"] = df_meta["claim"].where(df_meta["claim"]!="", df_meta.get("claim_ki",""))
df_meta["explanation"] = df_meta["explanation"].where(df_meta["explanation"]!="", df_meta.get("explanation_ki",""))
df_meta = df_meta[meta_cols].drop_duplicates(subset=join_keys)

df_pivot = df_zs[join_keys + [f"zs_{c}" for c in score_cols]].merge(
           df_ki[join_keys + [f"ki_{c}" for c in score_cols]],
           on=join_keys, how="outer")
df_pivot = df_meta.merge(df_pivot, on=join_keys, how="right")

# Reorder columns nicely
col_order = meta_cols + \
    ["zs_correction","ki_correction"] + \
    ["zs_judgelm_score","ki_judgelm_score"] + \
    ["zs_stance","ki_stance"] + \
    ["zs_against_prob","ki_against_prob"] + \
    ["zs_rouge2","ki_rouge2"] + \
    ["zs_smog_correction","ki_smog_correction"] + \
    ["zs_dale_correction","ki_dale_correction"]

df_pivot = df_pivot[[c for c in col_order if c in df_pivot.columns]]
df_pivot = df_pivot.sort_values(["dataset","claim_id","model","strategy"])

out_path = f"{OUTPUT_DIR}/qualitative_sample_v2.csv"
df_pivot.to_csv(out_path, index=False)
print(f"\nSaved {len(df_pivot)} rows to {out_path}")
print(f"Columns: {list(df_pivot.columns)}")
print(f"\nSample:")
print(df_pivot[["model","dataset","claim_id","strategy","zs_judgelm_score","ki_judgelm_score","zs_stance","ki_stance"]].head(10).to_string())
