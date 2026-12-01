import json
import os
import sys
import numpy as np
import pandas as pd
import stanza
from collections import Counter, defaultdict
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy import stats

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# CONFIG
INPUT_FILES = {
    "pubhealth_zeroshot": f"{PROJECT_ROOT}/outputs/cleaned/pubhealth_cleaned.jsonl",
    "climatefever_zeroshot": f"{PROJECT_ROOT}/outputs/cleaned/climatefever_cleaned.jsonl",
    "pubhealth_ki": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/pubhealth_cleaned.jsonl",
    "climatefever_ki": f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/climatefever_cleaned.jsonl"
}

OUTPUT_DIR = f"{PROJECT_ROOT}/ud_profiling"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# All UPOS tags in Universal Dependencies
UPOS_TAGS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"
]

# 37 Universal dependency relations
DEPREL_TYPES = [
    "acl", "advcl", "advmod", "amod", "appos", "aux", "case", "cc",
    "ccomp", "clf", "compound", "conj", "cop", "csubj", "dep", "det",
    "discourse", "dislocated", "expl", "fixed", "flat", "goeswith",
    "iobj", "list", "mark", "nmod", "nsubj", "nummod", "obj", "obl",
    "orphan", "parataxis", "punct", "reparandum", "root", "vocative", "xcomp"
]

# Subordinate clause dependency relations (as defined in UD)
SUBORDINATE_DEPRELS = ["csubj", "ccomp", "xcomp", "advcl", "acl"]


def load_records(file_path):
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            correction = r.get("clean_correction", "")
            if correction and len(str(correction).strip()) > 10:
                records.append({
                    "claim_id": str(r.get("claim_id", "")),
                    "strategy": r.get("strategy", ""),
                    "dataset": r.get("dataset", ""),
                    "correction": str(correction).strip()
                })
    return records



def extract_all_features(doc):
    """
    Extract 130+ features from a stanza-processed document,
    following the Profiling-UD framework (Brunato et al., 2020).
    """
    features = {}

    # Collect all words, tags, deprels across sentences
    all_words = []
    all_upos = []
    all_deprel = []
    all_morph_feats = []  # list of full morph feature strings per word
    sentence_lengths = []
    tree_depths = []

    # Per-sentence data for detailed analysis
    sentence_data = []

    for sent in doc.sentences:
        words = sent.words
        sent_len = len(words)
        sentence_lengths.append(sent_len)

        sent_upos = []
        sent_deprel = []
        sent_morph = []
        sent_words_info = []

        for word in words:
            upos = word.upos if word.upos else "X"
            deprel = word.deprel if word.deprel else "dep"
            # Use base deprel (strip subtypes like nsubj:pass -> nsubj)
            base_deprel = deprel.split(":")[0] if ":" in deprel else deprel

            all_words.append(word)
            all_upos.append(upos)
            all_deprel.append(base_deprel)
            sent_upos.append(upos)
            sent_deprel.append(base_deprel)

            morph = word.feats if word.feats else ""
            all_morph_feats.append(morph)
            sent_morph.append(morph)

            sent_words_info.append({
                "id": word.id,
                "text": word.text,
                "lemma": word.lemma if word.lemma else word.text,
                "upos": upos,
                "deprel": deprel,
                "base_deprel": base_deprel,
                "head": word.head,
                "feats": morph
            })

        # Compute tree depth for this sentence
        depth = compute_tree_depth(sent)
        tree_depths.append(depth)

        sentence_data.append({
            "words": sent_words_info,
            "length": sent_len,
            "upos": sent_upos,
            "deprel": sent_deprel,
            "morph": sent_morph,
            "tree_depth": depth
        })

    total_words = len(all_words)
    total_tokens = sum(1 for w in all_words if w.upos != "PUNCT")
    total_sents = len(doc.sentences)

    if total_words == 0 or total_sents == 0:
        return None


    features["doc_length_tokens"] = total_words
    features["doc_length_sentences"] = total_sents
    features["avg_sentence_length"] = np.mean(sentence_lengths)
    features["std_sentence_length"] = np.std(sentence_lengths) if len(sentence_lengths) > 1 else 0
    features["max_sentence_length"] = max(sentence_lengths)
    features["min_sentence_length"] = min(sentence_lengths)

    # Word length (avg characters per word, excluding punctuation)
    word_chars = [len(w.text) for w in all_words if w.upos != "PUNCT"]
    features["avg_word_length"] = np.mean(word_chars) if word_chars else 0


    lemmas = [w.lemma.lower() if w.lemma else w.text.lower()
              for w in all_words if w.upos != "PUNCT"]

    features["ttr_full"] = len(set(lemmas)) / len(lemmas) if lemmas else 0

    # TTR for first 100 tokens (as in Profiling-UD)
    if len(lemmas) >= 100:
        features["ttr_100"] = len(set(lemmas[:100])) / 100
    else:
        features["ttr_100"] = features["ttr_full"]

    # TTR for first 200 tokens
    if len(lemmas) >= 200:
        features["ttr_200"] = len(set(lemmas[:200])) / 200
    else:
        features["ttr_200"] = features["ttr_full"]

 
    # 3a. Distribution of 17 UPOS tags
    upos_counts = Counter(all_upos)
    for tag in UPOS_TAGS:
        features[f"upos_pct_{tag}"] = upos_counts.get(tag, 0) / total_words

    # 3b. Lexical density (content words / total words)
    content_words = sum(upos_counts.get(t, 0) for t in ["NOUN", "VERB", "ADJ", "ADV"])
    features["lexical_density"] = content_words / total_words

    # 3c. Inflectional morphology for verbs and auxiliaries
    # Parse morphological features for VERB and AUX only
    verb_aux_morph = []
    for w in all_words:
        if w.upos in ("VERB", "AUX") and w.feats:
            verb_aux_morph.extend(w.feats.split("|"))

    verb_aux_count = upos_counts.get("VERB", 0) + upos_counts.get("AUX", 0)
    verb_morph_counts = Counter(verb_aux_morph)

    # Mood distributions
    for mood in ["Mood=Ind", "Mood=Imp", "Mood=Sub", "Mood=Cnd"]:
        features[f"verb_{mood}"] = verb_morph_counts.get(mood, 0) / max(verb_aux_count, 1)

    # Number distributions for verbs
    for num in ["Number=Sing", "Number=Plur"]:
        features[f"verb_{num}"] = verb_morph_counts.get(num, 0) / max(verb_aux_count, 1)

    # Person distributions for verbs
    for person in ["Person=1", "Person=2", "Person=3"]:
        features[f"verb_{person}"] = verb_morph_counts.get(person, 0) / max(verb_aux_count, 1)

    # Tense distributions for verbs
    for tense in ["Tense=Past", "Tense=Pres", "Tense=Fut"]:
        features[f"verb_{tense}"] = verb_morph_counts.get(tense, 0) / max(verb_aux_count, 1)

    # VerbForm distributions
    for vf in ["VerbForm=Fin", "VerbForm=Inf", "VerbForm=Part", "VerbForm=Ger", "VerbForm=Conv"]:
        features[f"verb_{vf}"] = verb_morph_counts.get(vf, 0) / max(verb_aux_count, 1)

    # Voice distributions
    for voice in ["Voice=Pass", "Voice=Act"]:
        features[f"verb_{voice}"] = verb_morph_counts.get(voice, 0) / max(verb_aux_count, 1)

    
    verbal_heads_per_sent = []
    verbal_roots_count = 0
    total_roots = 0
    verb_arities = []

    for sdata in sentence_data:
        words = sdata["words"]
        verbal_heads = 0
        for w in words:
            # Count verbal heads (VERB or AUX that is a head of something)
            if w["upos"] in ("VERB", "AUX"):
                # Count dependents (excluding punct and cop)
                dependents = [w2 for w2 in words
                              if w2["head"] == w["id"]
                              and w2["base_deprel"] not in ("punct", "cop")]
                arity = len(dependents)
                verb_arities.append(arity)
                verbal_heads += 1

            # Count roots
            if w["head"] == 0:
                total_roots += 1
                if w["upos"] in ("VERB", "AUX"):
                    verbal_roots_count += 1

        verbal_heads_per_sent.append(verbal_heads)

    # Avg verbal heads per sentence (= avg propositions per sentence)
    features["avg_verbal_heads_per_sent"] = np.mean(verbal_heads_per_sent) if verbal_heads_per_sent else 0

    # Percentage of verbal roots
    features["pct_verbal_roots"] = verbal_roots_count / max(total_roots, 1)

    # Verb arity (average)
    features["avg_verb_arity"] = np.mean(verb_arities) if verb_arities else 0

    # Distribution of verb arity (0 through 6+)
    arity_counts = Counter(verb_arities)
    total_verbs_with_arity = len(verb_arities)
    for a in range(7):  # arity 0 through 6+
        if a < 6:
            features[f"verb_arity_{a}"] = arity_counts.get(a, 0) / max(total_verbs_with_arity, 1)
        else:
            # 6+ grouped
            count_6plus = sum(v for k, v in arity_counts.items() if k >= 6)
            features[f"verb_arity_6plus"] = count_6plus / max(total_verbs_with_arity, 1)

  
    # 5a. Average and max tree depth
    features["avg_tree_depth"] = np.mean(tree_depths) if tree_depths else 0
    features["max_tree_depth"] = max(tree_depths) if tree_depths else 0

    # 5b. Average clause length (tokens per clause)
    # Number of clauses = number of verbal/copular heads
    total_clausal_heads = sum(verbal_heads_per_sent)
    if total_clausal_heads > 0:
        features["avg_clause_length"] = total_words / total_clausal_heads
    else:
        features["avg_clause_length"] = total_words

    # 5c. Dependency link length
    all_dep_lengths = []
    max_dep_lengths_per_sent = []

    for sdata in sentence_data:
        words = sdata["words"]
        sent_dep_lengths = []
        for w in words:
            if w["base_deprel"] == "punct":
                continue
            if w["head"] == 0:
                continue
            # Distance = |position of word - position of head|
            dep_length = abs(w["id"] - w["head"])
            sent_dep_lengths.append(dep_length)
            all_dep_lengths.append(dep_length)

        if sent_dep_lengths:
            max_dep_lengths_per_sent.append(max(sent_dep_lengths))

    features["avg_dep_link_length"] = np.mean(all_dep_lengths) if all_dep_lengths else 0
    features["avg_max_dep_link_length"] = np.mean(max_dep_lengths_per_sent) if max_dep_lengths_per_sent else 0

    # 5d. Depth of embedded complement chains governed by nominal head
    nominal_chain_depths = []
    for sdata in sentence_data:
        words = sdata["words"]
        # Find nominal heads (NOUN, PROPN)
        for w in words:
            if w["upos"] in ("NOUN", "PROPN"):
                depth = compute_nominal_chain_depth(w, words)
                if depth > 0:
                    nominal_chain_depths.append(depth)

    features["avg_nominal_chain_depth"] = np.mean(nominal_chain_depths) if nominal_chain_depths else 0
    features["max_nominal_chain_depth"] = max(nominal_chain_depths) if nominal_chain_depths else 0

    # Distribution of nominal chains by depth
    nc_counts = Counter(nominal_chain_depths)
    for d in range(1, 5):
        features[f"nominal_chain_depth_{d}"] = nc_counts.get(d, 0) / max(len(nominal_chain_depths), 1)

    # 5e. Word order phenomena: pre/post-verbal subjects and objects
    preverbal_subj = 0
    postverbal_subj = 0
    preverbal_obj = 0
    postverbal_obj = 0

    for sdata in sentence_data:
        words = sdata["words"]
        for w in words:
            if w["base_deprel"] == "nsubj" and w["upos"] in ("NOUN", "PROPN", "PRON"):
                # Find the verb head
                head_word = next((h for h in words if h["id"] == w["head"]), None)
                if head_word and head_word["upos"] in ("VERB", "AUX"):
                    if w["id"] < head_word["id"]:
                        preverbal_subj += 1
                    else:
                        postverbal_subj += 1

            if w["base_deprel"] == "obj" and w["upos"] in ("NOUN", "PROPN", "PRON"):
                head_word = next((h for h in words if h["id"] == w["head"]), None)
                if head_word and head_word["upos"] in ("VERB", "AUX"):
                    if w["id"] < head_word["id"]:
                        preverbal_obj += 1
                    else:
                        postverbal_obj += 1

    total_subj = preverbal_subj + postverbal_subj
    total_obj = preverbal_obj + postverbal_obj

    features["pct_preverbal_subj"] = preverbal_subj / max(total_subj, 1)
    features["pct_postverbal_subj"] = postverbal_subj / max(total_subj, 1)
    features["pct_preverbal_obj"] = preverbal_obj / max(total_obj, 1)
    features["pct_postverbal_obj"] = postverbal_obj / max(total_obj, 1)

   
    deprel_counts = Counter(all_deprel)
    for dep in DEPREL_TYPES:
        features[f"deprel_pct_{dep}"] = deprel_counts.get(dep, 0) / total_words

    main_clauses = 0
    subordinate_clauses = 0
    preverbal_subordinates = 0
    postverbal_subordinates = 0
    subordinate_chain_depths = []

    for sdata in sentence_data:
        words = sdata["words"]
        # Count main clauses (roots that are verbs)
        for w in words:
            if w["head"] == 0 and w["upos"] in ("VERB", "AUX"):
                main_clauses += 1

        # Count subordinate clauses
        for w in words:
            if w["base_deprel"] in SUBORDINATE_DEPRELS and w["upos"] in ("VERB", "AUX"):
                subordinate_clauses += 1

                # Position relative to verbal head
                head_word = next((h for h in words if h["id"] == w["head"]), None)
                if head_word:
                    if w["id"] < head_word["id"]:
                        preverbal_subordinates += 1
                    else:
                        postverbal_subordinates += 1

                # Subordinate chain depth
                chain_depth = compute_subordinate_chain_depth(w, words)
                subordinate_chain_depths.append(chain_depth)

    total_clauses = main_clauses + subordinate_clauses
    features["pct_main_clauses"] = main_clauses / max(total_clauses, 1)
    features["pct_subordinate_clauses"] = subordinate_clauses / max(total_clauses, 1)
    features["subordination_ratio"] = subordinate_clauses / max(main_clauses, 1)

    total_sub = preverbal_subordinates + postverbal_subordinates
    features["pct_preverbal_subordinate"] = preverbal_subordinates / max(total_sub, 1)
    features["pct_postverbal_subordinate"] = postverbal_subordinates / max(total_sub, 1)

    features["avg_subordinate_chain_depth"] = np.mean(subordinate_chain_depths) if subordinate_chain_depths else 0
    features["max_subordinate_chain_depth"] = max(subordinate_chain_depths) if subordinate_chain_depths else 0

    # Distribution of subordinate chains by depth
    sc_counts = Counter(subordinate_chain_depths)
    for d in range(1, 5):
        features[f"subordinate_chain_depth_{d}"] = sc_counts.get(d, 0) / max(len(subordinate_chain_depths), 1)

    # Noun-verb ratio
    features["noun_verb_ratio"] = (upos_counts.get("NOUN", 0) + 1) / (upos_counts.get("VERB", 0) + 1)

    # Content-function word ratio
    function_words = sum(upos_counts.get(t, 0) for t in ["ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"])
    features["content_function_ratio"] = (content_words + 1) / (function_words + 1)

    # Passive ratio
    features["passive_ratio"] = verb_morph_counts.get("Voice=Pass", 0) / max(verb_aux_count, 1)

    # Coordination ratio (conj per sentence)
    features["coordination_ratio"] = deprel_counts.get("conj", 0) / max(total_sents, 1)

    # Avg subordinate clauses per sentence
    features["avg_subordinates_per_sent"] = subordinate_clauses / max(total_sents, 1)

    return features


def compute_tree_depth(sent):
    """Compute the maximum depth of the dependency tree."""
    children = defaultdict(list)
    root_id = None
    for word in sent.words:
        if word.head == 0:
            root_id = word.id
        else:
            children[word.head].append(word.id)

    if root_id is None:
        return 0

    max_depth = 0
    queue = [(root_id, 0)]
    while queue:
        node_id, depth = queue.pop(0)
        max_depth = max(max_depth, depth)
        for child_id in children.get(node_id, []):
            queue.append((child_id, depth + 1))

    return max_depth


def compute_nominal_chain_depth(nominal_word, all_words):
    """
    Compute depth of embedded complement chains governed by a nominal head.
    Includes prepositional complements (nmod) and adjectival/nominal modifiers.
    """
    depth = 0
    # Find dependents that are nmod, amod, or appos
    dependents = [w for w in all_words
                  if w["head"] == nominal_word["id"]
                  and w["base_deprel"] in ("nmod", "amod", "appos")]

    if not dependents:
        return 0

    # Find the deepest chain
    for dep in dependents:
        if dep["base_deprel"] == "nmod" and dep["upos"] in ("NOUN", "PROPN"):
            sub_depth = 1 + compute_nominal_chain_depth(dep, all_words)
            depth = max(depth, sub_depth)
        else:
            depth = max(depth, 1)

    return depth


def compute_subordinate_chain_depth(sub_word, all_words):
    """
    Compute depth of recursively embedded subordinate clauses.
    """
    depth = 1
    # Find subordinate dependents of this subordinate clause
    sub_deps = [w for w in all_words
                if w["head"] == sub_word["id"]
                and w["base_deprel"] in SUBORDINATE_DEPRELS
                and w["upos"] in ("VERB", "AUX")]

    if sub_deps:
        max_sub_depth = max(compute_subordinate_chain_depth(d, all_words) for d in sub_deps)
        depth += max_sub_depth

    return depth


def run_pca(df, feature_columns, n_components=10):
    """Run PCA on the feature matrix."""
    print(f"\n  Running PCA on {len(feature_columns)} features...", flush=True)

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_columns].fillna(0))

    # Run PCA
    n_comp = min(n_components, len(feature_columns), len(df))
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X)

    # Print explained variance
    print(f"\n  PCA Results ({pca.n_components_} components):", flush=True)
    print(f"  {'Component':<12} {'Variance %':>12} {'Cumulative %':>14}", flush=True)
    print(f"  {'-'*38}", flush=True)
    cumulative = 0
    for i, var in enumerate(pca.explained_variance_ratio_):
        cumulative += var
        print(f"  PC{i+1:<9} {var*100:>11.2f}% {cumulative*100:>13.2f}%", flush=True)

    # Print top features per component
    print(f"\n  Top 5 features per component:", flush=True)
    for i in range(min(5, pca.n_components_)):
        loadings = pca.components_[i]
        top_idx = np.argsort(np.abs(loadings))[-5:][::-1]
        print(f"\n  PC{i+1} ({pca.explained_variance_ratio_[i]*100:.1f}%):", flush=True)
        for idx in top_idx:
            print(f"    {feature_columns[idx]:<40} {loadings[idx]:>+.4f}", flush=True)

    # Add PCA scores to dataframe
    for i in range(pca.n_components_):
        df[f"PC{i+1}"] = X_pca[:, i]

    return pca, scaler


def compare_groups(df, group_col, group1_val, group2_val, pc_columns):
    g1 = df[df[group_col] == group1_val]
    g2 = df[df[group_col] == group2_val]

    if len(g1) == 0 or len(g2) == 0:
        print(f"  WARNING: One of the groups is empty", flush=True)
        return

    print(f"\n  {'Dimension':<12} {group1_val:>15} {group2_val:>15} {'p-value':>10} {'Sig':>5}", flush=True)
    print(f"  {'-'*57}", flush=True)

    for pc in pc_columns:
        t, p = stats.ttest_ind(g1[pc].dropna(), g2[pc].dropna())
        sig = "YES" if p < 0.05 else "no"
        print(f"  {pc:<12} {g1[pc].mean():>15.4f} {g2[pc].mean():>15.4f} {p:>10.4f} {sig:>5}", flush=True)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("UD Profiling + PCA Analysis — Phase 2", flush=True)
    print("Based on: Brunato et al. (2020) Profiling-UD, LREC 2020", flush=True)
    print("=" * 60, flush=True)

    # Download stanza English model
    print("\nDownloading stanza English model...", flush=True)
    stanza.download("en", processors="tokenize,pos,lemma,depparse", verbose=False)

    # Initialize pipeline
    print("Initializing stanza pipeline...", flush=True)
    nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", verbose=False)

    # Process all files
    all_rows = []

    for file_key, file_path in INPUT_FILES.items():
        if not os.path.exists(file_path):
            print(f"\n  WARNING: File not found: {file_path}", flush=True)
            continue

        parts = file_key.split("_")
        dataset = parts[0]
        gen_type = "zeroshot" if "zeroshot" in file_key else "ki"

        print(f"\n{'='*60}", flush=True)
        print(f"  Processing: {file_key}", flush=True)
        print(f"{'='*60}", flush=True)

        records = load_records(file_path)
        print(f"  Loaded {len(records)} records", flush=True)

        for i, record in enumerate(records):
            if (i + 1) % 100 == 0:
                print(f"    [{i+1}/{len(records)}]", flush=True)

            try:
                doc = nlp(record["correction"])
                features = extract_all_features(doc)

                if features:
                    features["claim_id"] = record["claim_id"]
                    features["strategy"] = record["strategy"]
                    features["dataset"] = dataset
                    features["generation_type"] = gen_type
                    features["file_key"] = file_key
                    all_rows.append(features)

            except Exception as e:
                print(f"    Error at {i}: {e}", flush=True)

    # Create DataFrame
    df = pd.DataFrame(all_rows)
    print(f"\nTotal records processed: {len(df)}", flush=True)

    # Identify feature columns (exclude metadata)
    metadata_cols = ["claim_id", "strategy", "dataset", "generation_type", "file_key"]
    feature_columns = [c for c in df.columns if c not in metadata_cols]
    print(f"Total features extracted: {len(feature_columns)}", flush=True)

    # Save raw features
    raw_file = os.path.join(OUTPUT_DIR, "ud_features_all.csv")
    df.to_csv(raw_file, index=False)
    print(f"Saved raw features -> {raw_file}", flush=True)

    # PCA 
    print(f"\n{'='*60}", flush=True)
    print(f"  PCA ANALYSIS", flush=True)
    print(f"{'='*60}", flush=True)

    pca, scaler = run_pca(df, feature_columns, n_components=10)

    pc_columns = [c for c in df.columns if c.startswith("PC")]

    print(f"\n{'='*60}", flush=True)
    print(f"  COMPARISON: ZERO-SHOT vs KNOWLEDGE INJECTION", flush=True)
    print(f"{'='*60}", flush=True)
    compare_groups(df, "generation_type", "zeroshot", "ki", pc_columns)

    print(f"\n{'='*60}", flush=True)
    print(f"  COMPARISON: ALTERNATIVE EXPLANATION vs TRUTH SANDWICH", flush=True)
    print(f"{'='*60}", flush=True)
    compare_groups(df, "strategy", "alternative_explanation", "truth_sandwich", pc_columns)

    # Per dataset comparisons
    for dataset in ["pubhealth", "climatefever"]:
        subset = df[df["dataset"] == dataset]

        print(f"\n{'='*60}", flush=True)
        print(f"  {dataset.upper()} — Zero-Shot vs Knowledge Injection", flush=True)
        print(f"{'='*60}", flush=True)
        compare_groups(subset, "generation_type", "zeroshot", "ki", pc_columns)

        print(f"\n{'='*60}", flush=True)
        print(f"  {dataset.upper()} — Strategy Comparison", flush=True)
        print(f"{'='*60}", flush=True)
        compare_groups(subset, "strategy", "alternative_explanation", "truth_sandwich", pc_columns)

    # Save PCA results
    pca_file = os.path.join(OUTPUT_DIR, "ud_features_with_pca.csv")
    df.to_csv(pca_file, index=False)
    print(f"\nSaved PCA results -> {pca_file}", flush=True)

    # Save PCA summary
    pca_summary = {
        "n_features": len(feature_columns),
        "n_components": int(pca.n_components_),
        "explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_.tolist()],
        "cumulative_variance": [round(float(sum(pca.explained_variance_ratio_[:i+1])), 4) for i in range(pca.n_components_)],
        "feature_names": feature_columns,
        "feature_categories": {
            "1_raw_text": [c for c in feature_columns if c.startswith(("doc_", "avg_sentence", "std_sentence", "max_sentence", "min_sentence", "avg_word_length"))],
            "2_lexical_variety": [c for c in feature_columns if c.startswith("ttr_")],
            "3_morphosyntax": [c for c in feature_columns if c.startswith(("upos_", "lexical_density", "verb_Mood", "verb_Number", "verb_Person", "verb_Tense", "verb_VerbForm", "verb_Voice"))],
            "4_verbal_predicate": [c for c in feature_columns if c.startswith(("avg_verbal", "pct_verbal", "avg_verb_arity", "verb_arity_"))],
            "5_tree_structure": [c for c in feature_columns if c.startswith(("avg_tree", "max_tree", "avg_clause", "avg_dep", "avg_max_dep", "avg_nominal", "max_nominal", "nominal_chain", "pct_pre", "pct_post"))],
            "6_syntactic_relations": [c for c in feature_columns if c.startswith("deprel_")],
            "7_subordination": [c for c in feature_columns if c.startswith(("pct_main", "pct_subordinate", "subordination_ratio", "pct_preverbal_sub", "pct_postverbal_sub", "avg_subordinate", "max_subordinate", "subordinate_chain"))],
        },
        "top_features_per_component": {}
    }

    for i in range(min(5, pca.n_components_)):
        loadings = pca.components_[i]
        top_idx = np.argsort(np.abs(loadings))[-10:][::-1]
        pca_summary["top_features_per_component"][f"PC{i+1}"] = [
            {"feature": feature_columns[idx], "loading": round(float(loadings[idx]), 4)}
            for idx in top_idx
        ]

    summary_file = os.path.join(OUTPUT_DIR, "pca_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(pca_summary, f, indent=2)
    print(f"Saved PCA summary -> {summary_file}", flush=True)

    # Print feature count per category
    print(f"\n{'='*60}", flush=True)
    print(f"  FEATURES BY CATEGORY (Profiling-UD)", flush=True)
    print(f"{'='*60}", flush=True)
    for cat_name, cat_features in pca_summary["feature_categories"].items():
        print(f"  {cat_name}: {len(cat_features)} features", flush=True)
    remaining = len(feature_columns) - sum(len(v) for v in pca_summary["feature_categories"].values())
    if remaining > 0:
        print(f"  derived_features: {remaining} features", flush=True)
    print(f"  TOTAL: {len(feature_columns)} features", flush=True)

    print(f"\nDone!", flush=True)