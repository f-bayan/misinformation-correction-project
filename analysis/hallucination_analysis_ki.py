import json
import re
import os
from transformers import pipeline

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# CONFIG
INPUT_FILES = [
    f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/pubhealth_cleaned.jsonl",
    f"{PROJECT_ROOT}/outputs_knowledge_injection/cleaned/climatefever_cleaned.jsonl"
]
OUTPUT_DIR = f"{PROJECT_ROOT}/hallucination_analysis_ki"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# STEP 1 — EXTRACT REFERENCES FROM TEXT
def extract_references(text):
    references = {
        "organizations": [],
        "citations": [],
        "statistics": [],
        "journals": []
    }

    if not text or not isinstance(text, str):
        return references

    KNOWN_ORGS = [
        "ipcc", "who", "nasa", "noaa", "cdc", "fda", "nih",
        "un", "united nations", "world health organization",
        "intergovernmental panel on climate change",
        "national oceanic", "centers for disease control",
        "european union", "world bank"
    ]

    # Pattern 1 — Author citations like "Smith et al. 2019"
    citation_pattern = re.findall(
        r'[A-Z][a-z]+ et al\.?,?\s*\(?\d{4}\)?',
        text
    )
    references["citations"].extend(citation_pattern)

    # Pattern 2 — Year-based study references like "a 2019 study"
    year_study_pattern = re.findall(
        r'(?:a|the)\s+\d{4}\s+(?:study|report|paper|research|survey|analysis|review)',
        text, re.IGNORECASE
    )
    references["citations"].extend(year_study_pattern)

    # Pattern 3 — Journal names
    journal_pattern = re.findall(
        r'(?:published in|appeared in|in the journal)\s+([A-Z][A-Za-z\s]+)',
        text
    )
    references["journals"].extend(journal_pattern)

    # Pattern 4 — Specific statistics
    stats_pattern = re.findall(
        r'\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*(?:million|billion|thousand|degrees?|°C|°F|ppm|times)',
        text, re.IGNORECASE
    )
    references["statistics"].extend(stats_pattern)

    # Pattern 5 — Organization mentions
    org_pattern = re.findall(
        r'(?:according to|based on|reported by|stated by)\s+(?:the\s+)?([A-Z][A-Za-z\s]+)',
        text
    )
    for org in org_pattern:
        org_clean = org.strip()
        is_known = any(known in org_clean.lower() for known in KNOWN_ORGS)
        references["organizations"].append({
            "name": org_clean,
            "is_known_org": is_known
        })

    return references


# STEP 2 — CHECK IF REFERENCE IS IN EXPLANATION
def check_reference_in_explanation(reference, explanation):
    if not explanation or not isinstance(explanation, str):
        return False
    return reference.lower() in explanation.lower()


# STEP 3 — NLI ENTAILMENT CHECK
def load_nli_model():
    print("Loading NLI model...", flush=True)
    nli = pipeline(
        "text-classification",
        model="cross-encoder/nli-deberta-v3-small",
        device=0
    )
    print("NLI model loaded.", flush=True)
    return nli


def check_entailment(nli_model, premise, hypothesis):
    if not premise or not hypothesis:
        return "no_explanation"

    if not isinstance(premise, str) or not isinstance(hypothesis, str):
        return "invalid_input"

    if len(hypothesis.strip()) < 10:
        return "hypothesis_too_short"

    premise = premise.strip()[:2000]
    hypothesis = hypothesis.strip()[:1000]

    try:
        result = nli_model(
            {"text": premise, "text_pair": hypothesis},
            truncation=True,
            max_length=512
        )

        raw_label = str(result["label"]).lower()

        if "0" in raw_label or "contradiction" in raw_label:
            return "contradiction"
        elif "1" in raw_label or "entailment" in raw_label:
            return "entailment"
        else:
            return "neutral"

    except Exception as e:
        print(f"  DEBUG exception: {type(e).__name__}: {str(e)}", flush=True)
        return f"error: {str(e)}"


# STEP 4 — ANALYSE ONE FILE
def analyse_file(input_path, nli_model):
    print(f"\nAnalysing: {os.path.basename(input_path)}", flush=True)

    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))

    print(f"Loaded {len(records)} records", flush=True)

    results = []

    for i, record in enumerate(records):
        claim = record.get("claim", "")
        correction = record.get("clean_correction", "")
        explanation = record.get("explanation", "")
        strategy = record.get("strategy", "")
        claim_id = record.get("claim_id", "")
        dataset = record.get("dataset", "")
        clean_status = record.get("clean_status", "")

        print(f"  [{i+1}/{len(records)}] claim_id: {claim_id} | strategy: {strategy}", flush=True)

        # Skip records with no clean correction
        if not correction or correction is None:
            results.append({
                "claim_id": claim_id,
                "dataset": dataset,
                "strategy": strategy,
                "claim": claim,
                "clean_correction": correction,
                "clean_status": clean_status,
                "organizations_found": [],
                "journals_found": [],
                "suspicious_citations": [],
                "suspicious_stats": [],
                "entailment_label": "skipped_no_correction",
                "has_hallucination_risk": False,
                "generation_phase": "knowledge_injection"
            })
            continue

        # Extract references from clean correction
        refs = extract_references(correction)

        # Find suspicious citations not in explanation
        suspicious_citations = []
        for citation in refs["citations"]:
            in_explanation = check_reference_in_explanation(citation, explanation)
            suspicious_citations.append({
                "citation": citation,
                "found_in_explanation": in_explanation,
                "hallucination_risk": not in_explanation
            })

        # Find suspicious statistics not in explanation
        suspicious_stats = []
        for stat in refs["statistics"]:
            in_explanation = check_reference_in_explanation(stat, explanation)
            suspicious_stats.append({
                "statistic": stat,
                "found_in_explanation": in_explanation,
                "hallucination_risk": not in_explanation
            })

        # NLI entailment check
        entailment_label = check_entailment(nli_model, explanation, correction)

        # Overall hallucination risk flag
        has_hallucination_risk = (
            any(c["hallucination_risk"] for c in suspicious_citations) or
            any(s["hallucination_risk"] for s in suspicious_stats) or
            entailment_label == "contradiction"
        )

        results.append({
            "claim_id": claim_id,
            "dataset": dataset,
            "strategy": strategy,
            "claim": claim,
            "clean_correction": correction,
            "explanation": explanation,
            "clean_status": clean_status,
            "organizations_found": refs["organizations"],
            "journals_found": refs["journals"],
            "suspicious_citations": suspicious_citations,
            "suspicious_stats": suspicious_stats,
            "entailment_label": entailment_label,
            "has_hallucination_risk": has_hallucination_risk,
            "generation_phase": "knowledge_injection"
        })

    return results


# STEP 5 — SAVE AND SUMMARISE
def save_and_summarise(results, dataset_name):
    out_file = os.path.join(
        OUTPUT_DIR,
        f"{dataset_name}_hallucination_ki.jsonl"
    )
    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(results)
    skipped = sum(1 for r in results if r["entailment_label"] == "skipped_no_correction")
    analysed = total - skipped

    entailment_counts = {}
    hallucination_risk_count = 0
    total_suspicious_citations = 0
    total_suspicious_stats = 0
    contradiction_count = 0

    for r in results:
        label = r["entailment_label"]
        entailment_counts[label] = entailment_counts.get(label, 0) + 1
        if r["has_hallucination_risk"]:
            hallucination_risk_count += 1
        if label == "contradiction":
            contradiction_count += 1
        total_suspicious_citations += len([
            c for c in r.get("suspicious_citations", [])
            if c["hallucination_risk"]
        ])
        total_suspicious_stats += len([
            s for s in r.get("suspicious_stats", [])
            if s["hallucination_risk"]
        ])

    print(f"\n{'='*50}", flush=True)
    print(f"SUMMARY — {dataset_name.upper()} (KNOWLEDGE INJECTION)", flush=True)
    print(f"{'='*50}", flush=True)
    print(f"Total records        : {total}", flush=True)
    print(f"Analysed             : {analysed}", flush=True)
    print(f"Skipped (no output)  : {skipped}", flush=True)
    print(f"\nEntailment labels:", flush=True)
    for label, count in sorted(entailment_counts.items()):
        print(f"  {label}: {count}", flush=True)
    print(f"\nContradictions       : {contradiction_count} ({round(contradiction_count/max(analysed,1)*100, 1)}%)", flush=True)
    print(f"Hallucination risk   : {hallucination_risk_count} ({round(hallucination_risk_count/max(analysed,1)*100, 1)}%)", flush=True)
    print(f"Suspicious citations : {total_suspicious_citations}", flush=True)
    print(f"Suspicious stats     : {total_suspicious_stats}", flush=True)
    print(f"\nSaved to: {out_file}", flush=True)


# MAIN
if __name__ == "__main__":
    nli_model = load_nli_model()

    for input_path in INPUT_FILES:
        dataset_name = os.path.basename(input_path).split("_phase2")[0]
        results = analyse_file(input_path, nli_model)
        save_and_summarise(results, dataset_name)

    print("\nDone!", flush=True)