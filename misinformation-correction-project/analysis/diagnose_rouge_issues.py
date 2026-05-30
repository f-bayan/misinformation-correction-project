import json, glob
from collections import Counter

BASE_DIR   = "/scratch/s6207529/Thesis_Project_Final"
MODELS_DIR = f"{BASE_DIR}/models"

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

print("=" * 60)
print("ISSUE 1: Mistral - empty explanation field")
print("=" * 60)
for cond, path in [("ZS","outputs/cleaned"),("KI","outputs_ki/cleaned")]:
    recs = load_records("mistral-7b", path)
    cf = [r for r in recs if r.get("dataset")=="climatefever"]
    ph = [r for r in recs if r.get("dataset")=="pubhealth"]
    print(f"\n[{cond}] ClimateFever: {len(cf)} total | {len([r for r in cf if not (r.get('explanation') or '').strip()])} empty explanation")
    print(f"[{cond}] PubHealth:    {len(ph)} total | {len([r for r in ph if not (r.get('explanation') or '').strip()])} empty explanation")
    if cf:
        print(f"  Sample CF keys: {list(cf[0].keys())}")
        print(f"  explanation: '{str(cf[0].get('explanation',''))[:100]}'")

print("\n" + "=" * 60)
print("ISSUE 2: OLMo3 - strategy name variants")
print("=" * 60)
for cond, path in [("ZS","outputs/cleaned"),("KI","outputs_ki/cleaned")]:
    recs = load_records("olmo3-7b", path)
    print(f"\n[{cond}]:", dict(Counter(r.get("strategy") for r in recs)))

print("\n" + "=" * 60)
print("ISSUE 3: LLaMA 3.2-3B - strategy name variants")
print("=" * 60)
for cond, path in [("ZS","outputs/cleaned"),("KI","outputs_ki/cleaned")]:
    recs = load_records("llama3.2-3b", path)
    print(f"\n[{cond}]:", dict(Counter(r.get("strategy") for r in recs)))
    bad = [r for r in recs if r.get("strategy") not in ["alternative_explanation","truth_sandwich"]]
    if bad:
        print(f"  Sample malformed: strategy='{bad[0].get('strategy')}' | correction='{str(bad[0].get('clean_correction',''))[:80]}'")
