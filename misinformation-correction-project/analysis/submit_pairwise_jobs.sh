#!/bin/bash

MODEL_PATH="/scratch/s6207529/hf_cache/models--BAAI--JudgeLM-13B-v1.0/snapshots/cfac2b3cf0c9267a93dfc2ee10696119b0fb78bd"
JUDGE_SCRIPT="/scratch/s6207529/JudgeLM/judgelm/llm_judge/gen_model_judgement_single.py"
PAIRWISE_DIR="/scratch/s6207529/Thesis_Project_Final/pairwise_data"
LOG_DIR="/scratch/s6207529/Thesis_Project_Final/logs"

MODELS="llama3.1-8b llama3.2-3b mistral-7b olmo3-7b qwen2.5-3b qwen2.5-7b qwen3-4b qwen3-4b-thinking"

for model in $MODELS; do
    INPUT="${PAIRWISE_DIR}/${model}_zs_vs_ki_samples.jsonl"
    OUTPUT="${PAIRWISE_DIR}/${model}_zs_vs_ki_judgements.jsonl"
    if [ ! -f "$INPUT" ]; then echo "Skipping $model ZS vs KI"; continue; fi
    sbatch --job-name="pw_zski_${model:0:8}" \
           --time=02:00:00 --mem=40G --ntasks=1 --cpus-per-task=4 \
           --partition=gpushort --gres=gpu:1 \
           --output="${LOG_DIR}/pw_zski_${model}_%j.out" \
           --wrap="source /scratch/s6207529/venv/bin/activate && cd /scratch/s6207529/JudgeLM && python ${JUDGE_SCRIPT} --model-path ${MODEL_PATH} --model-id JudgeLM-13B --question-file ${INPUT} --answer-file ${OUTPUT} --num-gpus-per-model 1 --num-gpus-total 1 --temperature 0.2 --if-fast-eval 0"
    echo "Submitted ZS vs KI: $model"
done

for model in $MODELS; do
    for cond in zs ki; do
        INPUT="${PAIRWISE_DIR}/${model}_${cond}_ae_vs_ts_samples.jsonl"
        OUTPUT="${PAIRWISE_DIR}/${model}_${cond}_ae_vs_ts_judgements.jsonl"
        if [ ! -f "$INPUT" ]; then echo "Skipping $model $cond AE vs TS"; continue; fi
        sbatch --job-name="pw_aets_${model:0:6}_${cond}" \
               --time=02:00:00 --mem=40G --ntasks=1 --cpus-per-task=4 \
               --partition=gpushort --gres=gpu:1 \
               --output="${LOG_DIR}/pw_aets_${model}_${cond}_%j.out" \
               --wrap="source /scratch/s6207529/venv/bin/activate && cd /scratch/s6207529/JudgeLM && python ${JUDGE_SCRIPT} --model-path ${MODEL_PATH} --model-id JudgeLM-13B --question-file ${INPUT} --answer-file ${OUTPUT} --num-gpus-per-model 1 --num-gpus-total 1 --temperature 0.2 --if-fast-eval 0"
        echo "Submitted AE vs TS: $model $cond"
    done
done

echo "All jobs submitted!"
