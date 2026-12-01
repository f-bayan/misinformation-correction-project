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
OUTPUT_DIR = f"{BASE_DIR}/pairwise_data"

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

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(42)

# Load all corrections 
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
                            "model"     : model,
                            "condition" : cond,
                            "dataset"   : r.get("dataset"),
                            "strategy"  : strat,
                            "claim_id"  : str(r.get("claim_id")),
                            "claim"     : (r.get("claim") or "").strip(),
                            "correction": corr,
                        })
                    except Exception as e:
                        print(f"Error parsing line in {fp}: {e}")
                        continue

df = pd.DataFrame(rows)
# Fix 1: deduplicate on IDs only (not claim text)
df = df.drop_duplicates(subset=["model","condition","dataset","strategy","claim_id"])
print(f"  Loaded {len(df)} corrections")

def make_question_body(claim, comparison_type):
    if comparison_type == "zs_vs_ki":
        return (f"The following claim has been verified as FALSE by professional fact-checkers. "
                f"Compare the two corrections and evaluate which one better addresses the false claim.\n\n"
                f"FALSE CLAIM: {claim}")
    else:
        return (f"The following claim has been verified as FALSE by professional fact-checkers. "
                f"Compare the two correction strategies and evaluate which one is more effective.\n\n"
                f"FALSE CLAIM: {claim}")

def make_pairs(df_a, df_b, merge_keys, label_a, label_b,
               model, comparison_type, suffix_a, suffix_b):
    """
    Fix 3: Position bias mitigation.
    For 50% of pairs: answer1=A, answer2=B
    For 50% of pairs: answer1=B, answer2=A (swapped)
    The 'swapped' field tracks which pairs were swapped for scoring.
    """
    merged = df_a.merge(df_b, on=merge_keys, suffixes=(suffix_a, suffix_b))

    claim_col = f"claim{suffix_a}"

    samples = []
    for idx, (_, row) in enumerate(merged.iterrows()):
        claim = row.get(claim_col, row.get("claim",""))
        corr_a = row[f"correction{suffix_a}"]
        corr_b = row[f"correction{suffix_b}"]
        qid = f"{row['dataset']}_{row['claim_id']}_{row.get('strategy', row.get(f'strategy{suffix_a}',''))}"

        swapped = (idx % 2 == 1)
        if not swapped:
            a1_body, a2_body = corr_a, corr_b
            a1_id,   a2_id   = label_a, label_b
        else:
            a1_body, a2_body = corr_b, corr_a
            a1_id,   a2_id   = label_b, label_a

        samples.append({
            "question_id"      : qid,
            "score"            : [{}, {}],
            "question_body"    : make_question_body(claim, comparison_type),
            "answer1_body"     : a1_body,
            "answer2_body"     : a2_body,
            "answer1_model_id" : a1_id,
            "answer2_model_id" : a2_id,
            "answer1_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
            "answer2_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
        })
    return samples

total_pairs = 0

# ZS vs KI 
print("\nCreating ZS vs KI pairs...")
df_zs = df[df["condition"]=="zs"].copy()
df_ki = df[df["condition"]=="ki"].copy()

id_keys = ["model","dataset","strategy","claim_id"]

df_zs_ki = df_zs.merge(df_ki, on=id_keys, suffixes=("_zs","_ki"))
print(f"  Matched pairs: {len(df_zs_ki)}")

for model in MODELS:
    df_m = df_zs_ki[df_zs_ki["model"]==model].copy()
    samples = make_pairs(
        df_a=df_m.rename(columns={"correction_zs":"correction_A","claim_zs":"claim_A"}),
        df_b=df_m.rename(columns={"correction_ki":"correction_B","claim_ki":"claim_B"}),
        merge_keys=[], label_a=f"{model}_zs", label_b=f"{model}_ki",
        model=model, comparison_type="zs_vs_ki",
        suffix_a="_A", suffix_b="_B"
    ) if False else []

    samples = []
    for idx, (_, row) in enumerate(df_m.iterrows()):
        claim = row.get("claim_zs", row.get("claim_ki",""))
        corr_zs = row["correction_zs"]
        corr_ki = row["correction_ki"]
        qid = f"{row['dataset']}_{row['claim_id']}_{row['strategy']}"
        swapped = (idx % 2 == 1)
        if not swapped:
            a1, a2, id1, id2 = corr_zs, corr_ki, f"{model}_zs", f"{model}_ki"
        else:
            a1, a2, id1, id2 = corr_ki, corr_zs, f"{model}_ki", f"{model}_zs"
        samples.append({
            "question_id"      : qid,
            "score"            : [{}, {}],
            "question_body"    : make_question_body(claim, "zs_vs_ki"),
            "answer1_body"     : a1,
            "answer2_body"     : a2,
            "answer1_model_id" : id1,
            "answer2_model_id" : id2,
            "answer1_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
            "answer2_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
        })

    out_path = f"{OUTPUT_DIR}/{model}_zs_vs_ki_samples.jsonl"
    with open(out_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"  {model}: {len(samples)} pairs")
    total_pairs += len(samples)

# AE vs TS 
print("\nCreating AE vs TS pairs...")
df_ae = df[df["strategy"]=="alternative_explanation"].copy()
df_ts = df[df["strategy"]=="truth_sandwich"].copy()

id_keys2 = ["model","condition","dataset","claim_id"]
df_ae_ts = df_ae.merge(df_ts, on=id_keys2, suffixes=("_ae","_ts"))
print(f"  Matched pairs: {len(df_ae_ts)}")

for model in MODELS:
    for cond in ["zs","ki"]:
        df_m = df_ae_ts[(df_ae_ts["model"]==model) & (df_ae_ts["condition"]==cond)].copy()
        samples = []
        for idx, (_, row) in enumerate(df_m.iterrows()):
            claim = row.get("claim_ae", row.get("claim_ts",""))
            corr_ae = row["correction_ae"]
            corr_ts = row["correction_ts"]
            qid = f"{row['dataset']}_{row['claim_id']}_{cond}"
            swapped = (idx % 2 == 1)
            if not swapped:
                a1, a2, id1, id2 = corr_ae, corr_ts, f"{model}_ae", f"{model}_ts"
            else:
                a1, a2, id1, id2 = corr_ts, corr_ae, f"{model}_ts", f"{model}_ae"
            samples.append({
                "question_id"      : qid,
                "score"            : [{}, {}],
                "question_body"    : make_question_body(claim, "ae_vs_ts"),
                "answer1_body"     : a1,
                "answer2_body"     : a2,
                "answer1_model_id" : id1,
                "answer2_model_id" : id2,
                "answer1_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
                "answer2_metadata" : {"decoding_method":"top_p_sampling","swapped":swapped},
            })
        out_path = f"{OUTPUT_DIR}/{model}_{cond}_ae_vs_ts_samples.jsonl"
        with open(out_path, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
        print(f"  {model} {cond}: {len(samples)} pairs")
        total_pairs += len(samples)

print(f"\nTotal pairs created: {total_pairs}")
print(f"Saved to: {OUTPUT_DIR}/")
