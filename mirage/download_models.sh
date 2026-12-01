#!/bin/bash
#SBATCH --job-name=download_models
#SBATCH --partition=regular
#SBATCH --time=08:00:00
#SBATCH --mem=8G
#SBATCH --output=logs/download_models_%j.out
#SBATCH --error=logs/download_models_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

module load Python/3.11.3-GCCcore-12.3.0

export HF_HOME=${WORK_DIR}/hf_cache
export HUGGING_FACE_HUB_TOKEN=$(cat ~/.cache/huggingface/token)
export HF_TOKEN=$(cat ~/.cache/huggingface/token)

python3 << 'PYEOF'
import os
from huggingface_hub import snapshot_download

token = os.environ.get("HF_TOKEN")
cache = os.environ["WORK_DIR"] + "/hf_cache"

# Non-gated models first
non_gated = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-4B",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "allenai/OLMo-3-7B-Instruct",
]

# Gated (Meta — requires approved access on HuggingFace)
gated = [
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
]

for m in non_gated + gated:
    print(f"Downloading {m}...", flush=True)
    try:
        snapshot_download(repo_id=m, cache_dir=cache, token=token)
        print(f"  Done: {m}", flush=True)
    except Exception as e:
        print(f"  FAILED: {m} — {e}", flush=True)

print("Script finished!", flush=True)
PYEOF
