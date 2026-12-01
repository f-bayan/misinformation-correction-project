#!/bin/bash
#SBATCH --job-name=judgelm_s
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --output=judgelm_data/logs/judgelm_%x_%j.out
#SBATCH --error=judgelm_data/logs/judgelm_%x_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

MODEL=$1
GEN=$2

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export HF_HOME=${WORK_DIR}/hf_cache
export HF_HUB_OFFLINE=1

source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate judgelm

DATA_DIR="${PROJECT_ROOT}/judgelm_data"
MODEL_PATH="${WORK_DIR}/hf_cache/models--BAAI--JudgeLM-13B-v1.0/snapshots/cfac2b3cf0c9267a93dfc2ee10696119b0fb78bd"

cd ${WORK_DIR}/JudgeLM

python judgelm/llm_judge/gen_model_judgement_single.py \
    --model-path $MODEL_PATH \
    --model-id judgelm-13b \
    --question-file $DATA_DIR/${MODEL}_${GEN}_judge_samples.jsonl \
    --answer-file $DATA_DIR/${MODEL}_${GEN}_judgements.jsonl \
    --num-gpus-per-model 1 \
    --num-gpus-total 1 \
    --temperature 0.2 \
    --reference-file $DATA_DIR/${MODEL}_${GEN}_reference.jsonl \
    --if-fast-eval 0

echo "Done: $MODEL $GEN"
