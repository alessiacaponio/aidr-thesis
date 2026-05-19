#!/bin/bash
#SBATCH --job-name=set1
#SBATCH --output=set1.out
#SBATCH --error=set1.err
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --mem=512000M
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

set -euo pipefail

module purge
module load GCCcore/13.2.0 GCC/13.2.0 CUDA/12.8.0 scikit-build/0.17.6-GCCcore-13.2.0 Python/3.11.5-GCCcore-13.2.0

export HF_HOME="$HOME/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME"
export PYTHONIOENCODING=UTF-8
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

mkdir -p "$HF_HOME"

python -m venv venv
source venv/bin/activate

echo "===== set1 START $(date) ====="

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --upgrade numpy transformers accelerate tqdm datasets scikit-learn

python export_filtered_test_lines.py
python generate_bootstrap_candidates_round1.py

echo "===== set1 COMPLETE $(date) ====="
