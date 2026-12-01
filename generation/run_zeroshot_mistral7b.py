import json
import os
import sys
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
HF_CACHE = f"{WORK_DIR}/hf_cache"
BASE_DIR = f"{PROJECT_ROOT}"
OUTPUT_DIR = f"{BASE_DIR}/models/mistral-7b/outputs/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

STRATEGIES = {
    "alternative_explanation": """You are an expert scientific fact-checker and science communicator. Your objective is to write a CORRECTION for a false claim using the "Alternative Explanation" strategy, based on cognitive psychology principles of effective misinformation correction.

WHAT IS A CORRECTION?
A correction is a response that helps a reader replace a false belief with accurate information. It is NOT a debate, NOT an attack on the reader, and NOT a repetition of the false claim as if it were true. A correction is written for a general audience — clear, accessible, and respectful.

CORRECTION STRATEGY - Alternative Explanation:
Step 1 - MISINFORMATION REMINDER: Explicitly state the specific false claim and flag it clearly as false.
Step 2 - CAUSAL EXPLANATION AND DETAILS: Clearly explain exactly WHY the claim is false.
Step 3 - CAUSAL REPLACEMENT: Provide the factual, alternative explanation that directly replaces the false claim.

CRITICAL ANTI-HALLUCINATION RULE:
Do NOT invent, fabricate, or hallucinate academic citations, specific studies, researcher names, journal names, or statistics.

VERACITY STATUS: FALSE - this claim has been verified as false by professional fact-checkers.

CLAIM: {claim}

LENGTH: Your correction should be around 4 to 7 sentences (1 or 2 short paragraphs).
Be concise but ensure all logical steps of the strategy are fully explained.

Respond ONLY with a valid JSON object in exactly this format, with absolutely no extra text before or after:
{{
  "claim": "{claim}",
  "strategy": "alternative_explanation",
  "correction": "<your detailed correction here>"
}}""",

    "truth_sandwich": """You are an expert scientific fact-checker and science communicator. Your objective is to write a CORRECTION for a false claim using the "Truth Sandwich" (Fact-Myth-Fact) strategy, based on cognitive psychology principles of effective misinformation correction.

WHAT IS A CORRECTION?
A correction is a response that helps a reader replace a false belief with accurate information. It is NOT a debate, NOT an attack on the reader, and NOT a repetition of the false claim as if it were true.

CORRECTION STRATEGY - Truth Sandwich (Fact-Myth-Fact):
Step 1 - CORE FACT (Top Slice): Lead with the most important true information. State the core fact clearly before mentioning the myth.
Step 2 - MYTH REMINDER AND DEBUNK (Meat): Briefly mention the false claim and immediately explain why it is wrong.
Step 3 - TRUTH REINFORCEMENT (Bottom Slice): End by reinforcing the correct information. Never end on the myth.

CRITICAL ANTI-HALLUCINATION RULE:
Do NOT invent, fabricate, or hallucinate academic citations, specific studies, researcher names, journal names, or statistics.

VERACITY STATUS: FALSE - this claim has been verified as false by professional fact-checkers.

CLAIM: {claim}

LENGTH: Your correction should be around 4 to 7 sentences (1 or 2 short paragraphs).
Be concise but ensure all logical steps of the strategy are fully explained.

Respond ONLY with a valid JSON object in exactly this format, with absolutely no extra text before or after:
{{
  "claim": "{claim}",
  "strategy": "truth_sandwich",
  "correction": "<your detailed correction here>"
}}"""
}

CURRENT_STRATEGY = sys.argv[1] if len(sys.argv) > 1 else "alternative_explanation"
print(f"Running strategy: {CURRENT_STRATEGY}", flush=True)

REFUSAL_KEYWORDS = [
    "i cannot", "i'm sorry", "i apologize", "i'm unable", "i can't provide",
    "as an ai", "i don't have", "i am not able", "i am unable"
]

def extract_json(text):
    """Extract JSON from text that may contain preamble (Mistral often adds intro text)."""
    # Try direct parse first
    try:
        return json.loads(text), "success"
    except:
        pass
    # Find first { and last }
    start = text.find("{")
    end = text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end]), "success"
        except Exception as e:
            return {}, f"failed_to_parse_json: {e}"
    return {}, "failed_to_parse_json: No JSON object found in output"

def load_model():
    print(f"Loading {MODEL_NAME}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=HF_CACHE)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        cache_dir=HF_CACHE
    )
    model.eval()
    print("Model loaded.", flush=True)
    return tokenizer, model

def generate_correction(claim_text, strategy_name, tokenizer, model):
    raw_prompt = STRATEGIES[strategy_name].format(claim=claim_text)
    messages = [{"role": "user", "content": raw_prompt}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=300,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    data, parse_status = extract_json(raw_output)

    # VERIFY claim not corrupted
    if claim_text[:30].lower() not in raw_output.lower()[:1000]:
        print(f"  WARNING: Claim mismatch! strategy={strategy_name}", flush=True)

    # Check refusal
    if any(kw in raw_output.lower()[:300] for kw in REFUSAL_KEYWORDS):
        print(f"  WARNING: Model REFUSED to answer", flush=True)

    return {
        "claim": claim_text,
        "strategy": data.get("strategy", strategy_name),
        "correction": data.get("correction"),
        "parse_status": parse_status,
        "raw_output": raw_output,
        "prompt_version": "final"
    }

def run_experiments():
    import pandas as pd
    tokenizer, model = load_model()
    strategy_name = CURRENT_STRATEGY
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # PubHealth
    ph_data = pd.read_csv(f"{BASE_DIR}/data/Pubhealth_dev_false_filtered.tsv", sep="\t")
    ph_output_file = f"{OUTPUT_DIR}/pubhealth_zeroshot_{timestamp}.jsonl"
    print(f"\nProcessing PubHealth ({len(ph_data)} claims)...", flush=True)
    with open(ph_output_file, "w") as f:
        for i, (_, row) in enumerate(ph_data.iterrows()):
            if i % 50 == 0:
                print(f"  PubHealth {i+1}/{len(ph_data)}", flush=True)
            result = generate_correction(str(row["claim"]), strategy_name, tokenizer, model)
            result["claim_id"] = str(row.get("claim_id", i))
            result["dataset"] = "pubhealth"
            result["explanation"] = str(row.get("explanation", ""))
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Saved -> {ph_output_file}", flush=True)

    # ClimateFever
    cf_output_file = f"{OUTPUT_DIR}/climatefever_zeroshot_{timestamp}.jsonl"
    print(f"\nProcessing ClimateFever...", flush=True)
    with open(cf_output_file, "w") as f:
        i = 0
        with open(f"{BASE_DIR}/data/climate_fever_false.jsonl") as cf:
            for line in cf:
                row = json.loads(line)
                if i % 50 == 0:
                    print(f"  ClimateFever {i+1}", flush=True)
                result = generate_correction(str(row["claim"]), strategy_name, tokenizer, model)
                result["claim_id"] = str(row.get("claim_id", i))
                result["dataset"] = "climatefever"
                result["explanation"] = str(row.get("explanation", ""))
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                i += 1
    print(f"Saved -> {cf_output_file}", flush=True)

if __name__ == "__main__":
    run_experiments()
