# Source before any work on the lab server: the SSD (/, also /tmp and ~) is full, so every cache and temp dir
# is on the HDD, and the experiment venv comes first on PATH.
export DP=/mnt/data-new/helabert_dual_pooling
export TMPDIR=$DP/tmp
export XDG_CACHE_HOME=$DP/cache
export PIP_CACHE_DIR=$DP/cache/pip
export HF_HOME=$DP/cache/huggingface
export TRITON_CACHE_DIR=$DP/cache/triton
export MPLCONFIGDIR=$DP/cache/matplotlib
export TORCH_HOME=$DP/cache/torch
export TOKENIZERS_PARALLELISM=false
export PATH=$DP/venv/bin:$PATH
