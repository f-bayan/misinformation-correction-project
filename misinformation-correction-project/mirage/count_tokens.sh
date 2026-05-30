
export HF_HOME=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1

source /scratch/s6207529/venv/bin/activate

python3 -c "
from transformers import AutoTokenizer
import pandas as pd, json, os

MODEL_PATH = '/scratch/s6207529/hf_cache/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots'
snapshot = os.listdir(MODEL_PATH)[0]
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH+'/'+snapshot, local_files_only=True)

def stats(lst):
    return f'avg={sum(lst)/len(lst):.1f}, min={min(lst)}, max={max(lst)}'

def words(text):
    return len(str(text).split())

# PubHealth
df = pd.read_csv('/scratch/s6207529/Thesis_Project_Final/data/Pubhealth_dev_false_filtered.tsv', sep='\t')
pc = [len(tokenizer.encode(str(r['claim']))) for _,r in df.iterrows()]
pe = [len(tokenizer.encode(str(r['explanation']))) for _,r in df.iterrows()]
pcw = [words(r['claim']) for _,r in df.iterrows()]
pew = [words(r['explanation']) for _,r in df.iterrows()]
print('=== PubHealth (326 claims) ===')
print('Claims       - tokens:', stats(pc), '| words:', stats(pcw))
print('Explanations - tokens:', stats(pe), '| words:', stats(pew))

# ClimateFever - uses 'evidences' field
cc=[]; ce=[]; ccw=[]; cew=[]
with open('/scratch/s6207529/Thesis_Project_Final/data/climate_fever_false.jsonl') as f:
    for line in f:
        r = json.loads(line)
        cc.append(len(tokenizer.encode(str(r['claim']))))
        # evidences is a list - join all evidence texts
        ev_text = ' '.join([e.get('evidence', '') for e in r.get('evidences', [])])
        ce.append(len(tokenizer.encode(ev_text)))
        ccw.append(words(r['claim']))
        cew.append(words(ev_text))
print()
print('=== ClimateFever (253 claims) ===')
print('Claims       - tokens:', stats(cc), '| words:', stats(ccw))
print('Evidences    - tokens:', stats(ce), '| words:', stats(cew))
"
