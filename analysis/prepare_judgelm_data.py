import json
import os
import argparse

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR = f"{PROJECT_ROOT}"
JUDGELM_DATA_DIR = f"{PROJECT_ROOT}/judgelm_data"
os.makedirs(JUDGELM_DATA_DIR, exist_ok=True)

MODELS = [
    "llama3.1-8b", "llama3.2-3b", "qwen2.5-3b",
    "qwen2.5-7b", "qwen3-4b", "qwen3-4b-thinking",
    "olmo3-7b", "mistral-7b"
]

def convert_to_judgelm_format(model_name, generation_type):
    if generation_type == "zeroshot":
        cleaned_dir = f"{BASE_DIR}/models/{model_name}/outputs/cleaned"
        gen_tag = "zs"
    else:
        cleaned_dir = f"{BASE_DIR}/models/{model_name}/outputs_ki/cleaned"
        gen_tag = "ki"

    print(f"\nConverting {model_name} {generation_type}...")

    all_records = []
    ref_records = []

    for dataset in ["pubhealth", "climatefever"]:
        cleaned_file = f"{cleaned_dir}/{dataset}_cleaned.jsonl"
        if not os.path.exists(cleaned_file):
            print(f"  File not found: {cleaned_file}")
            continue

        with open(cleaned_file) as f:
            for line in f:
                r = json.loads(line)
                claim = r.get("claim", "")
                correction = r.get("clean_correction", r.get("correction", ""))
                explanation = r.get("explanation", "")
                claim_id = str(r.get("claim_id", ""))
                strategy = r.get("strategy", "")
                dataset_name = r.get("dataset", dataset)

                if not correction or not claim:
                    continue

                question_id = f"{dataset_name}_{claim_id}_{strategy}"
                question_body = (
                    f"The following claim has been verified as FALSE by professional "
                    f"fact-checkers. Evaluate the quality of the correction provided.\n\n"
                    f"FALSE CLAIM: {claim}"
                )

                # Model answer
                all_records.append({
                    "question_id": question_id,
                    "question_body": question_body,
                    "model": model_name,
                    "text": correction,
                    "decoding_method": "top_p_sampling",
                    "scores": {},
                    "claim_id": claim_id,
                    "dataset": dataset_name,
                    "strategy": strategy,
                    "generation_type": generation_type
                })

                # Reference answer — matched to same record
                ref_records.append({
                    "question_id": question_id,
                    "question_body": question_body,
                    "model": "fact_checker_reference",
                    "text": explanation if explanation else "No reference available.",
                    "decoding_method": "top_p_sampling",
                    "scores": {},
                    "claim_id": claim_id,
                    "dataset": dataset_name,
                    "strategy": strategy
                })

    if not all_records:
        print(f"  No records found!")
        return None, None

    # Save answer file
    answer_file = f"{JUDGELM_DATA_DIR}/{model_name}_{gen_tag}_answers.jsonl"
    with open(answer_file, "w") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save model-specific reference file (matches exactly)
    ref_file = f"{JUDGELM_DATA_DIR}/{model_name}_{gen_tag}_reference.jsonl"
    with open(ref_file, "w") as f:
        for r in ref_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  Saved {len(all_records)} records -> {answer_file}")
    print(f"  Saved {len(ref_records)} references -> {ref_file}")
    return answer_file, ref_file

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--generation", choices=["zeroshot", "ki"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all:
        for model in MODELS:
            for gen in ["zeroshot", "ki"]:
                convert_to_judgelm_format(model, gen)
    else:
        convert_to_judgelm_format(args.model, args.generation)

    print("\nDone!")

if __name__ == "__main__":
    main()
