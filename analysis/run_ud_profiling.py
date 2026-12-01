import json, os, glob
import pandas as pd
import numpy as np
import spacy
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR   = f"{PROJECT_ROOT}"
MODELS_DIR = f"{BASE_DIR}/models"
DATA_DIR   = f"{BASE_DIR}/data"
OUTPUT_DIR = f"{BASE_DIR}/ud_profiling_results"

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

def load_cf_refs():
    refs = {}
    with open(f"{DATA_DIR}/climate_fever_false.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            item = json.loads(line)
            text = " ".join(e.get("evidence","") for e in item.get("evidences",[]))
            refs[str(item["claim_id"])] = text.strip()
    print(f"Loaded {len(refs)} CF refs")
    return refs

def load_records(model, path):
    records = []
    for fp in sorted(glob.glob(f"{MODELS_DIR}/{model}/{path}/*.jsonl")):
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: records.append(json.loads(line))
                    except: continue
    return records

def get_token_depth(token):
    depth = 0
    t = token
    while t.dep_ != "ROOT" and depth < 50:
        t = t.head
        depth += 1
    return depth

def extract_features(text, nlp):
    text = (text or "").strip()
    if not text:
        return None

    doc = nlp(text)
    sentences = list(doc.sents)
    n_sents = len(sentences)
    if n_sents == 0:
        return None

    tokens = [t for t in doc if not t.is_space]
    n_tokens = len(tokens)
    if n_tokens == 0:
        return None

    # Raw text
    avg_sent_len = n_tokens / n_sents

    # Lexical diversity
    words = [t.lower_ for t in tokens if t.is_alpha]
    ttr = len(set(words)) / len(words) if words else 0

    # Link length per token
    link_lens = [abs(t.i - t.head.i) for t in tokens if t.dep_ != "ROOT"]
    avg_link_len = np.mean(link_lens) if link_lens else 0
    max_link_len = np.max(link_lens) if link_lens else 0

    # Tree depth per sentence
    sent_depths = []
    for sent in sentences:
        sent_toks = list(sent)
        depths = [get_token_depth(t) for t in sent_toks]
        sent_depths.append(max(depths) if depths else 0)
    avg_tree_depth = np.mean(sent_depths)
    max_tree_depth = np.max(sent_depths)

    # POS ratios
    pos_counts = {}
    for t in tokens:
        pos_counts[t.pos_] = pos_counts.get(t.pos_, 0) + 1
    noun_ratio  = (pos_counts.get("NOUN",0) + pos_counts.get("PROPN",0)) / n_tokens
    verb_ratio  = (pos_counts.get("VERB",0) + pos_counts.get("AUX",0))   / n_tokens
    adj_ratio   = pos_counts.get("ADJ",0)  / n_tokens
    adv_ratio   = pos_counts.get("ADV",0)  / n_tokens

    # Subordination
    subord_deps = {"advcl","relcl","ccomp","xcomp","acl"}
    subord_count = sum(1 for t in tokens if t.dep_ in subord_deps)
    subord_ratio = subord_count / n_sents

    return {
        "n_tokens"      : n_tokens,
        "n_sentences"   : n_sents,
        "avg_sent_len"  : round(avg_sent_len, 4),
        "ttr"           : round(ttr, 4),
        "avg_link_len"  : round(avg_link_len, 4),
        "max_link_len"  : round(max_link_len, 4),
        "avg_tree_depth": round(avg_tree_depth, 4),
        "max_tree_depth": round(max_tree_depth, 4),
        "noun_ratio"    : round(noun_ratio, 4),
        "verb_ratio"    : round(verb_ratio, 4),
        "adj_ratio"     : round(adj_ratio, 4),
        "adv_ratio"     : round(adv_ratio, 4),
        "subord_ratio"  : round(subord_ratio, 4),
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    print("Loading CF refs...")
    cf_refs = load_cf_refs()

    all_rows = []
    FEATURE_COLS = ["n_tokens","n_sentences","avg_sent_len","ttr",
                    "avg_link_len","max_link_len","avg_tree_depth",
                    "max_tree_depth","noun_ratio","verb_ratio",
                    "adj_ratio","adv_ratio","subord_ratio"]

    for model in MODELS:
        print(f"\nModel: {model}")
        for condition, path in CONDITIONS.items():
            records = load_records(model, path)
            if not records:
                print(f"  [{condition.upper()}] no files"); continue

            scored, skipped = 0, 0
            for rec in records:
                strategy = normalize(rec.get("strategy"))
                if strategy is None: skipped += 1; continue

                correction  = (rec.get("clean_correction") or "").strip()
                explanation = (rec.get("explanation") or "").strip()
                if not explanation and rec.get("dataset") == "climatefever":
                    explanation = cf_refs.get(str(rec.get("claim_id")), "")

                if not correction: skipped += 1; continue

                feats_c = extract_features(correction, nlp)
                feats_e = extract_features(explanation, nlp) if explanation else None

                if feats_c is None: skipped += 1; continue

                row = {
                    "model"    : model,
                    "condition": condition,
                    "dataset"  : rec.get("dataset"),
                    "strategy" : strategy,
                    "claim_id" : rec.get("claim_id"),
                }
                for k, v in feats_c.items():
                    row[f"corr_{k}"] = v
                if feats_e:
                    for k, v in feats_e.items():
                        row[f"expl_{k}"] = v
                else:
                    for k in FEATURE_COLS:
                        row[f"expl_{k}"] = None

                all_rows.append(row)
                scored += 1

            print(f"  [{condition.upper()}] {scored} scored | {skipped} skipped")

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{OUTPUT_DIR}/ud_raw.csv", index=False)
    print(f"\nRaw features saved: {len(df)} rows")

    # Summary: model x condition
    corr_cols = [f"corr_{c}" for c in FEATURE_COLS]
    summary = df.groupby(["model","condition"])[corr_cols].mean().round(4)
    summary.to_csv(f"{OUTPUT_DIR}/ud_summary.csv")

    # PCA on correction features
    print("\nRunning PCA...")
    pca_df = df[["model","condition","dataset","strategy"] + corr_cols].dropna()
    X = pca_df[corr_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=5)
    components = pca.fit_transform(X_scaled)

    pca_result = pca_df[["model","condition","dataset","strategy"]].copy()
    for i in range(5):
        pca_result[f"PC{i+1}"] = components[:,i].round(4)
    pca_result.to_csv(f"{OUTPUT_DIR}/ud_pca.csv", index=False)

    # Explained variance
    for i in range(5):
        print(f"  PC{i+1} explained variance: {pca.explained_variance_ratio_[i]:.4f}")
    print(f"  Total explained: {sum(pca.explained_variance_ratio_):.4f}")

    # Feature loadings
    loadings = pd.DataFrame(
        pca.components_.T,
        index=[c.replace("corr_","") for c in corr_cols],
        columns=[f"PC{i+1}" for i in range(5)]
    ).round(4)
    loadings.to_csv(f"{OUTPUT_DIR}/ud_pca_loadings.csv")
    print("\nPCA loadings:")
    print(loadings.to_string())

    print("\n=== SUMMARY (correction features) ===")
    print(summary.to_string())

if __name__ == "__main__":
    main()
