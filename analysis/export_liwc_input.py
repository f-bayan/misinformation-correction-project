import os, json, glob, pandas as pd

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache) and CODE_DIR (this code)
# as environment variables, or run from the project folder to use the defaults.
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.getcwd())
WORK_DIR = os.environ.get("WORK_DIR", PROJECT_ROOT)
CODE_DIR = os.environ.get("CODE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE = f"{PROJECT_ROOT}"
MODELS = ["llama3.1-8b","llama3.2-3b","mistral-7b","olmo3-7b",
          "qwen2.5-3b","qwen2.5-7b","qwen3-4b","qwen3-4b-thinking"]

def normalize(s):
    return s.strip().lower().replace(" ","_") if isinstance(s,str) else s

rows = []
for model in MODELS:
    for condition, subdir in [("zs","outputs"),("ki","outputs_ki")]:
        path = f"{BASE}/models/{model}/{subdir}/cleaned"
        if not os.path.exists(path): continue
        for f in glob.glob(f"{path}/*.jsonl"):
            for line in open(f):
                r = json.loads(line.strip())
                strategy = normalize(r.get("strategy",""))
                if strategy not in ["alternative_explanation","truth_sandwich"]: continue
                text = r.get("clean_correction","")
                if not text or len(text.split()) < 10: continue
                rows.append({
                    "model": model,
                    "condition": condition,
                    "dataset": r.get("dataset",""),
                    "strategy": strategy,
                    "claim_id": r.get("claim_id",""),
                    "text": text
                })

df = pd.DataFrame(rows)
df.to_csv(f"{BASE}/liwc_input.csv", index=False)
print(f"Saved {len(df)} rows → {BASE}/liwc_input.csv")
