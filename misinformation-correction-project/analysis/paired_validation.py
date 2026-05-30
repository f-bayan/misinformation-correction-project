import json
import os
import csv

# CONFIG
VALIDATION_CSV = "/scratch/s6207529/Thesis_Project_Final/manual_validation/nli_manual_validation_75.csv"

# Zero-shot cleaned outputs (have corrections + explanations)
ZS_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/outputs/cleaned/pubhealth_cleaned.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/outputs/cleaned/climatefever_cleaned.jsonl"
]

# Knowledge injection cleaned outputs
KI_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/outputs_knowledge_injection/cleaned/pubhealth_cleaned.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/outputs_knowledge_injection/cleaned/climatefever_cleaned.jsonl"
]

# Zero-shot NLI results
ZS_NLI_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/hallucination_analysis/pubhealth_hallucination_phase2.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/hallucination_analysis/climatefever_hallucination_phase2.jsonl"
]

# Knowledge injection NLI results
KI_NLI_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/hallucination_analysis_ki/pubhealth_hallucination_ki.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/hallucination_analysis_ki/climatefever_hallucination_ki.jsonl"
]

# Zero-shot stance detection results
ZS_STANCE_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/stance_detection/pubhealth_zeroshot_stance_results.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/stance_detection/climatefever_zeroshot_stance_results.jsonl"
]

# Knowledge injection stance detection results
KI_STANCE_FILES = [
    "/scratch/s6207529/Thesis_Project_Final/stance_detection/pubhealth_ki_stance_results.jsonl",
    "/scratch/s6207529/Thesis_Project_Final/stance_detection/climatefever_ki_stance_results.jsonl"
]

OUTPUT_DIR = "/scratch/s6207529/Thesis_Project_Final/manual_validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_jsonl_keyed(files):
    records = {}
    for file_path in files:
        if not os.path.exists(file_path):
            print(f"  WARNING: File not found: {file_path}")
            continue
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line.strip())
                key = (str(r.get("claim_id", "")), r.get("strategy", ""))
                records[key] = r
    return records


print("=" * 60)
print("Paired Manual Validation — Zero-Shot vs Knowledge Injection")
print("=" * 60)

# Load the original 75 validation samples
print("\nLoading original 75 validation samples...", flush=True)
validation_samples = []
with open(VALIDATION_CSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        validation_samples.append(row)
print(f"  Loaded {len(validation_samples)} samples")

# Load all data sources
print("Loading zero-shot corrections...", flush=True)
zs_corrections = load_jsonl_keyed(ZS_FILES)
print(f"  Loaded {len(zs_corrections)} ZS corrections")

print("Loading knowledge injection corrections...", flush=True)
ki_corrections = load_jsonl_keyed(KI_FILES)
print(f"  Loaded {len(ki_corrections)} KI corrections")

print("Loading zero-shot NLI results...", flush=True)
zs_nli = load_jsonl_keyed(ZS_NLI_FILES)
print(f"  Loaded {len(zs_nli)} ZS NLI results")

print("Loading KI NLI results...", flush=True)
ki_nli = load_jsonl_keyed(KI_NLI_FILES)
print(f"  Loaded {len(ki_nli)} KI NLI results")

print("Loading zero-shot stance results...", flush=True)
zs_stance = load_jsonl_keyed(ZS_STANCE_FILES)
print(f"  Loaded {len(zs_stance)} ZS stance results")

print("Loading KI stance results...", flush=True)
ki_stance = load_jsonl_keyed(KI_STANCE_FILES)
print(f"  Loaded {len(ki_stance)} KI stance results")

# Create paired CSV
output_csv = os.path.join(OUTPUT_DIR, "paired_validation_75.csv")

matched = 0
unmatched = 0

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    # Header
    writer.writerow([
        "sample_id",
        "dataset",
        "claim_id",
        "strategy",
        # The claim and evidence
        "claim",
        "explanation",
        # Zero-shot results
        "zs_correction",
        "zs_nli_label",
        "zs_roberta_stance",
        "zs_deberta_stance",
        "zs_hallucination_risk",
        "zs_suspicious_citations",
        "zs_suspicious_stats",
        # Knowledge injection results
        "ki_correction",
        "ki_nli_label",
        "ki_roberta_stance",
        "ki_deberta_stance",
        "ki_hallucination_risk",
        "ki_suspicious_citations",
        "ki_suspicious_stats",

        "zs_manual_nli_label",       # entailment / neutral / contradiction
        "ki_manual_nli_label",       # entailment / neutral / contradiction
        "ki_improved_over_zs",       # yes / no / same
        "zs_has_hallucination",      # yes / no
        "ki_has_hallucination",      # yes / no
        "notes"                      # free text
    ])

    for i, sample in enumerate(validation_samples):
        claim_id = str(sample.get("claim_id", ""))
        strategy = sample.get("strategy", "")
        dataset = sample.get("dataset", "")
        key = (claim_id, strategy)

        # Get zero-shot data
        zs_corr = zs_corrections.get(key, {})
        zs_nli_record = zs_nli.get(key, {})
        zs_stance_record = zs_stance.get(key, {})

        # Get knowledge injection data
        ki_corr = ki_corrections.get(key, {})
        ki_nli_record = ki_nli.get(key, {})
        ki_stance_record = ki_stance.get(key, {})

        # Check if KI match exists
        if key in ki_corrections:
            matched += 1
        else:
            unmatched += 1
            print(f"  WARNING: No KI match for claim_id={claim_id}, strategy={strategy}")

        # Zero-shot suspicious counts
        zs_sus_citations = len([c for c in zs_nli_record.get("suspicious_citations", []) if c.get("hallucination_risk")])
        zs_sus_stats = len([s for s in zs_nli_record.get("suspicious_stats", []) if s.get("hallucination_risk")])

        # KI suspicious counts
        ki_sus_citations = len([c for c in ki_nli_record.get("suspicious_citations", []) if c.get("hallucination_risk")])
        ki_sus_stats = len([s for s in ki_nli_record.get("suspicious_stats", []) if s.get("hallucination_risk")])

        writer.writerow([
            i + 1,
            dataset,
            claim_id,
            strategy,
            # Claim and explanation
            sample.get("claim", ""),
            sample.get("explanation", ""),
            # Zero-shot
            zs_corr.get("clean_correction", ""),
            zs_nli_record.get("entailment_label", ""),
            zs_stance_record.get("roberta_factcheck", ""),
            zs_stance_record.get("deberta_base", ""),
            zs_nli_record.get("has_hallucination_risk", ""),
            zs_sus_citations,
            zs_sus_stats,
            # Knowledge injection
            ki_corr.get("clean_correction", ""),
            ki_nli_record.get("entailment_label", ""),
            ki_stance_record.get("roberta_factcheck", ""),
            ki_stance_record.get("deberta_base", ""),
            ki_nli_record.get("has_hallucination_risk", ""),
            ki_sus_citations,
            ki_sus_stats,
            # Empty manual validation columns
            "",  # zs_manual_nli_label
            "",  # ki_manual_nli_label
            "",  # ki_improved_over_zs
            "",  # zs_has_hallucination
            "",  # ki_has_hallucination
            ""   # notes
        ])

print(f"\nMatched: {matched} | Unmatched: {unmatched}")
print(f"\nSaved to: {output_csv}")
print(f"\nInstructions:")
print(f"  1. Open the CSV in Excel or Google Sheets")
print(f"  2. For each row, compare zs_correction vs ki_correction against the explanation")
print(f"  3. Fill in zs_manual_nli_label and ki_manual_nli_label: entailment / neutral / contradiction")
print(f"  4. Fill in ki_improved_over_zs: yes / no / same")
print(f"  5. Fill in zs_has_hallucination and ki_has_hallucination: yes / no")
print(f"  6. Add any notes")
print(f"\nDone!", flush=True)