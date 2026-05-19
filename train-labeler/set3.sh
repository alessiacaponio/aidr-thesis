#!/bin/bash
#SBATCH --job-name=set3
#SBATCH --output=set3.out
#SBATCH --error=set3.err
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

echo "===== set3 START $(date) ====="

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --upgrade numpy transformers accelerate tqdm datasets scikit-learn

python build_training_labels.py
python split_training_labels.py
python train_sequence_labeler.py
python write_round_metadata.py
python predict_line_labels.py
python decode_constrained_line_labels.py
python aggregate_predicted_segments.py

echo "===== set3 COMPLETE $(date) ====="
