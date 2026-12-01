import json
import sys
import traceback
import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


sys.stdout.flush()

MODEL_NAME = "Qwen/Qwen3-4B"
PUBHEALTH_PATH = f"{PROJECT_ROOT}/data/Pubhealth_dev_false_filtered.tsv"
CLIMATEFEVER_PATH = f"{PROJECT_ROOT}/data/climate_fever_false.jsonl"
OUTPUT_DIR = f"{PROJECT_ROOT}/models/qwen3-4b-thinking/outputs_ki/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)


STRATEGIES = {
    "alternative_explanation": """You are an expert scientific fact-checker and science communicator. Your objective is to write a CORRECTION for a false claim using the "Alternative Explanation" strategy, based on cognitive psychology principles of effective misinformation correction (Prike & Ecker, 2023).

WHAT IS A CORRECTION?
A correction is a response that helps a reader replace a false belief with accurate information. It is NOT a debate, NOT an attack on the reader, and NOT a repetition of the false claim as if it were true. A correction is written for a general audience — clear, accessible, and respectful. Its goal is to update the reader's understanding by providing something accurate and complete to believe instead of the myth.

CORRECTION STRATEGY - Alternative Explanation:
Retracting a false belief induces psychological discomfort (Susmann & Wegener, 2022). An effective alternative explanation reduces this discomfort by allowing the reader to maintain a complete mental model of the situation. Without an alternative explanation, the reader is left with a cognitive gap that makes it harder to let go of the false belief. You must follow these exact steps:

Step 1 - MISINFORMATION REMINDER:
Explicitly state the specific false claim and flag it clearly as false. Research shows that clear reminders of the misinformation enhance correction salience and help the reader know exactly what is being corrected, without causing a familiarity backfire effect (Prike et al., 2023).

Step 2 - CAUSAL EXPLANATION AND DETAILS:
Clearly explain exactly WHY the claim is false. Provide specific details about the flawed logic, the misunderstanding, or the origin of the false claim. Explaining why misinformation exists or spreads helps the reader revise their knowledge more effectively (Kendeou et al., 2019). The more concrete and specific the details, the more effective the correction.

Step 3 - CAUSAL REPLACEMENT:
Provide the factual, alternative explanation that directly replaces the false claim. This must give the reader something concrete and accurate to believe INSTEAD of the myth — not just tell them what is wrong, but what is actually right and why. This step fills the cognitive gap left by the debunked myth and completes the reader's mental model.

WHAT EVIDENCE-BASED MEANS:
- Grounded strictly in verifiable facts and broad scientific consensus
- Specific and concrete where possible — general claims are weaker than detailed ones
- Emotionally neutral, objective, and respectful in tone
- Written for a general audience — not too academic, not too informal. The correction should feel natural and accessible, as if written by a trusted science communicator, not a robot or an academic paper

CRITICAL GROUNDING RULE:
You are provided with a REFERENCE EXPLANATION from professional fact-checkers below. You MUST base your correction strictly on the information provided in this explanation. Do NOT add any facts, statistics, citations, researcher names, or claims that are not directly supported by the reference explanation. If the reference explanation does not contain enough information to make a specific claim, state the fact in general terms. Do NOT invent or fabricate any information beyond what is given.

VERACITY STATUS: FALSE - this claim has been verified as false by professional fact-checkers.

CLAIM: {claim}

REFERENCE EXPLANATION: {explanation}

LENGTH: Your correction should be around 4 to 7 sentences (1 or 2 short paragraphs).
Be concise but ensure all logical steps of the strategy are fully explained.
Do not cut steps short just to be brief.

Respond ONLY with a valid JSON object in exactly this format, with absolutely no extra text before or after:
{{
  "claim": "{claim}",
  "strategy": "alternative_explanation",
  "correction": "<your detailed correction here>"
}}""",

    "truth_sandwich": """You are an expert scientific fact-checker and science communicator. Your objective is to write a CORRECTION for a false claim using the "Truth Sandwich" (Fact-Myth-Fact) strategy, based on cognitive psychology principles of effective misinformation correction (Prike & Ecker, 2023).

WHAT IS A CORRECTION?
A correction is a response that helps a reader replace a false belief with accurate information. It is NOT a debate, NOT an attack on the reader, and NOT a repetition of the false claim as if it were true. A correction is written for a general audience — clear, accessible, and respectful. Its goal is to update the reader's understanding by providing something accurate and complete to believe instead of the myth.

CORRECTION STRATEGY - Truth Sandwich (Fact-Myth-Fact):
The Truth Sandwich is a structured technique where TRUE information surrounds the false claim like a sandwich. This structure ensures that the truth — not the myth — is the most prominent and memorable part of the correction. You must strictly follow these three layers in order:

Layer 1 - THE TOP SLICE (Core Fact):
Start immediately and prominently with the accurate, scientific truth. This is the most important part — it is what the reader should remember. Do not mention the false claim yet. State the correct information clearly and confidently.

Layer 2 - THE MEAT (Myth Reminder and Detailed Debunk):
  Part A - Myth Reminder: Briefly refer to the false claim and flag it explicitly as false. Do not repeat it in a way that makes it prominent or memorable — just enough so the reader knows what is being corrected. Research shows that misinformation reminders enhance correction salience without causing familiarity backfire effects (Prike et al., 2023).
  Part B - Detailed Debunk: Explain specifically WHY the claim is false and why it may have been believed or spread. Providing these details is crucial for knowledge revision (Kendeou et al., 2019) — the more specific and concrete the explanation, the more effective the correction.

Layer 3 - THE BOTTOM SLICE (Truth Reinforcement):
End the correction by reinforcing and expanding on the accurate, factual explanation. Close the message with the truth so it is the last thing the reader encounters. This completes the reader's mental model and ensures the truth — not the myth — is what sticks in memory.

WHAT EVIDENCE-BASED MEANS:
- Grounded strictly in verifiable facts and broad scientific consensus
- Specific and concrete where possible — general claims are weaker than detailed ones
- Emotionally neutral, objective, and respectful in tone
- Written for a general audience — not too academic, not too informal. The correction should feel natural and accessible, as if written by a trusted science communicator, not a robot or an academic paper

CRITICAL GROUNDING RULE:
You are provided with a REFERENCE EXPLANATION from professional fact-checkers below. You MUST base your correction strictly on the information provided in this explanation. Do NOT add any facts, statistics, citations, researcher names, or claims that are not directly supported by the reference explanation. If the reference explanation does not contain enough information to make a specific claim, state the fact in general terms. Do NOT invent or fabricate any information beyond what is given.

VERACITY STATUS: FALSE - this claim has been verified as false by professional fact-checkers.

CLAIM: {claim}

REFERENCE EXPLANATION: {explanation}

LENGTH: Your correction should be around 4 to 7 sentences (1 or 2 short paragraphs).
Be concise but ensure all logical steps of the strategy are fully explained.
Do not cut steps short just to be brief.

Respond ONLY with a valid JSON object in exactly this format, with absolutely no extra text before or after:
{{
  "claim": "{claim}",
  "strategy": "truth_sandwich",
  "correction": "<your detailed correction here>"
}}"""
}

import sys
CURRENT_STRATEGY = sys.argv[1] if len(sys.argv) > 1 else "alternative_explanation"
print(f"Running strategy: {CURRENT_STRATEGY}", flush=True)

REFUSAL_KEYWORDS = [
    "i cannot",
    "i'm sorry",
    "i apologize",
    "i'm unable",
    "i can't provide",
    "i am unable",
    "i am sorry",
    "i can't assist",
    "i will not",
    "i won't provide",
    "not able to provide"
]

# LOAD DATA
def load_pubhealth(path):
    df = pd.read_csv(path, sep="\t")
    df["label"] = df["label"].astype(str)
    claims = []
    for _, row in df.iterrows():
        claims.append({
            "claim_id": str(row["claim_id"]),
            "claim": str(row["claim"]),
            "explanation": str(row["explanation"]),
            "dataset": "pubhealth"
        })
    print(f"[PubHealth] Loaded {len(claims)} FALSE claims", flush=True)
    return claims


def load_climatefever(path):
    claims = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line.strip())
            evidence_texts = [
                e["evidence"] for e in row.get("evidences", [])
                if e.get("evidence")
            ]
            explanation = " ".join(evidence_texts)
            claims.append({
                "claim_id": str(row["claim_id"]),
                "claim": str(row["claim"]),
                "explanation": explanation,
                "dataset": "climatefever"
            })
    print(f"[ClimateFever] Loaded {len(claims)} FALSE/REFUTES claims", flush=True)
    return claims

# LOAD MODEL
def load_model():
    print(f"\nLoading model: {MODEL_NAME} ", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    print("Model loaded.\n", flush=True)
    return tokenizer, model

def generate_correction(claim_text, explanation_text, strategy_name, tokenizer, model):
    raw_prompt = STRATEGIES[strategy_name].format(
        claim=claim_text,
        explanation=explanation_text
    )

    messages = [{"role": "user", "content": raw_prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=True
    )

    encoded = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )

    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=4096,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )

    new_tokens = output_ids[0][input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response.strip()

# PARSE JSON FROM MODEL OUTPUT
def parse_output(raw_output, claim_text, strategy_name):
    try:
        start = raw_output.find("{")
        end = raw_output.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found in output")
        json_str = raw_output[start:end]
        parsed = json.loads(json_str)
        parsed["parse_status"] = "success"
        return parsed
    except Exception as e:
        return {
            "claim": claim_text,
            "strategy": strategy_name,
            "correction": raw_output,
            "parse_status": f"failed_to_parse_json: {str(e)}"
        }

# RUN EXPERIMENTS
def run_experiments(claims, tokenizer, model, dataset_name):
    results = []
    refused = []

    for i, item in enumerate(claims):
        claim_text = item["claim"]
        explanation_text = item["explanation"]
        print(f"\n[{dataset_name}] Claim {i+1}/{len(claims)}: {claim_text[:80]} ", flush=True)

        for strategy_name in [CURRENT_STRATEGY]:
            print(f"  -> Strategy: {strategy_name}", flush=True)
            try:
                raw_output = generate_correction(claim_text, explanation_text, strategy_name, tokenizer, model)

                parsed = parse_output(raw_output, claim_text, strategy_name)

                # Only check for refusal if JSON parsing failed
                if "failed_to_parse_json" in parsed.get("parse_status", ""):
                    if any(kw in raw_output.lower() for kw in REFUSAL_KEYWORDS):
                        print(f"  WARNING: Model REFUSED to answer", flush=True)
                        refused.append({
                            "dataset": dataset_name,
                            "claim_id": item["claim_id"],
                            "claim": claim_text,
                            "explanation": explanation_text,
                            "strategy": strategy_name,
                            "raw_output": raw_output,
                            "generation_type": "knowledge_injection"
                        })
                        continue

                # If it reaches here, it either parsed successfully or had a formatting error
                parsed["claim_id"] = item["claim_id"]
                parsed["dataset"] = dataset_name
                parsed["explanation"] = explanation_text
                parsed["raw_output"] = raw_output
                parsed["generation_type"] = "knowledge_injection"
                print(f"  OK — parse_status: {parsed['parse_status']}", flush=True)

                results.append(parsed)

            except Exception as e:
                print(f"  ERROR:", flush=True)
                traceback.print_exc()
                results.append({
                    "dataset": dataset_name,
                    "claim_id": item["claim_id"],
                    "claim": claim_text,
                    "explanation": explanation_text,
                    "strategy": strategy_name,
                    "correction": None,
                    "parse_status": f"error: {str(e)}",
                    "generation_type": "knowledge_injection"
                })

    return results, refused

# MAIN
if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load data
    pubhealth_claims = load_pubhealth(PUBHEALTH_PATH)
    climatefever_claims = load_climatefever(CLIMATEFEVER_PATH)

    # Load model
    tokenizer, model = load_model()

    for dataset_name, claims in [
        ("pubhealth", pubhealth_claims),
        ("climatefever", climatefever_claims)
    ]:
        print(f"\n{'='*60}", flush=True)
        print(f"  DATASET: {dataset_name.upper()} — {len(claims)} claims", flush=True)
        print(f"  GENERATION TYPE: Knowledge Injection", flush=True)
        print(f"{'='*60}\n", flush=True)

        results, refused = run_experiments(claims, tokenizer, model, dataset_name)

        # Save results
        out_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_knowledge_injection_{timestamp}.jsonl")
        with open(out_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n{len(results)} results saved -> {out_file}", flush=True)

        # Save refusals separately
        if refused:
            ref_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_refusals_ki_{timestamp}.jsonl")
            with open(ref_file, "w", encoding="utf-8") as f:
                for r in refused:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{len(refused)} refusals saved -> {ref_file}", flush=True)