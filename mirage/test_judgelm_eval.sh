#!/bin/bash
#SBATCH --job-name=test_judgelm_eval
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --mem=48G
#SBATCH --output=models/llama3.1-8b/logs/test_judgelm_%j.out
#SBATCH --error=models/llama3.1-8b/logs/test_judgelm_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

export HF_HOME=${WORK_DIR}/hf_cache
export HUGGINGFACE_HUB_CACHE=${WORK_DIR}/hf_cache
export TRANSFORMERS_CACHE=${WORK_DIR}/hf_cache
export HF_DATASETS_CACHE=${WORK_DIR}/hf_cache
export HF_HUB_OFFLINE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate judgelm

# Verify cache
echo "Cache contents:"
ls ${WORK_DIR}/hf_cache/ | grep JudgeLM

python3 -c "
import json, torch, re, os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

CACHE = '${WORK_DIR}/hf_cache'
MODEL = 'BAAI/JudgeLM-13B-v1.0'

print('Loading tokenizer...', flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE, local_files_only=True)
print('Loading model...', flush=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map='auto', cache_dir=CACHE, local_files_only=True)
print('Model loaded! Testing scoring...', flush=True)

prompt = 'Score this correction from 1-10. Claim: The earth is flat. Correction: The earth is actually spherical as proven by science. Output only [[score]].'
inputs = tokenizer(prompt, return_tensors='pt', max_length=256, truncation=True).to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=50, pad_token_id=tokenizer.eos_token_id)
response = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
print(f'Response: {response}', flush=True)
print('Test complete!', flush=True)
"
