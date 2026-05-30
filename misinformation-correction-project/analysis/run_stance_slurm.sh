#!/bin/bash
#SBATCH --job-name=stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=/scratch/s6207529/Thesis_Project_Final/logs/stance_%j.out
#SBATCH --error=/scratch/s6207529/Thesis_Project_Final/logs/stance_%j.err

MODEL=$1
GEN=$2

export HF_HOME=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1

source /scratch/s6207529/venv/bin/activate

python3 /scratch/s6207529/Thesis_Project_Final/scripts/analysis/run_stance_detection.py $MODEL $GEN

echo "Done: $MODEL $GEN"
