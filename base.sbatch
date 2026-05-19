#!/bin/bash
#SBATCH --job-name=base
#SBATCH --output=base.out
#SBATCH --error=base.err
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --mem=512000M
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

set -euo pipefail

module purge
module load GCCcore/13.2.0 GCC/13.2.0 CUDA/12.8.0 SQLite/3.43.1-GCCcore-13.2.0 Python/3.11.5-GCCcore-13.2.0

export HF_HOME="$HOME/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME"
export PYTHONIOENCODING=UTF-8
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME"
source venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --upgrade numpy transformers accelerate tqdm

python 3.chunk_lines_to_sql_db.py
python 4.build_chunk_embeddings.py
python 5.baseline.py
python 6.rag.py
