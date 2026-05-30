#!/bin/bash
#SBATCH --job-name=ki_m7b_ae
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=/scratch/s6207529/Thesis_Project_Final/models/mistral-7b/logs/ki_ae_%j.out
#SBATCH --error=/scratch/s6207529/Thesis_Project_Final/models/mistral-7b/logs/ki_ae_%j.err
export HF_HOME=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1
source /scratch/s6207529/venv/bin/activate
python /scratch/s6207529/Thesis_Project_Final/scripts/generation/run_ki_mistral7b.py alternative_explanation
