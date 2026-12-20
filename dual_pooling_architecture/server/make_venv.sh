#!/bin/bash
# Builds $DP/venv on the lab server with the exact package versions of the local eval venv (eval/.venv: Python 3.11
# there, 3.12 here): torch 2.6.0+cu124, transformers 4.49.0, datasets 3.3.2, ... The pins below were read from
# eval/.venv with importlib.metadata on 2026-12-20 (torch, triton and the nvidia-* wheels come with torch).
# Run once: bash make_venv.sh > logs/make_venv.log 2>&1   (takes ~10 min; the venv is ~5.7 GB)
set -euo pipefail
source /mnt/data-new/helabert_dual_pooling/env.sh
cd "$DP"
mkdir -p setup
cat > setup/requirements_eval.txt <<'PINS'
absl-py==2.5.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
attrs==26.1.0
certifi==2026.11.20
charset-normalizer==3.5.3
cloudpickle==3.1.3
datasets==3.3.2
dill==0.3.8
filelock==4.6.1
frozenlist==1.8.0
fsspec==2024.12.0
grpcio==1.86.1
hf-xet==1.8.2
huggingface_hub==0.36.2
idna==3.22
Jinja2==3.1.6
joblib==1.6.0
Markdown==3.11.4
MarkupSafe==3.0.4
mpmath==1.3.0
multidict==7.2.1
multiprocess==0.70.16
narwhals==2.31.0
networkx==3.6.1
numpy==2.2.6
packaging==26.4
pandas==3.1.2
pillow==13.0.0
propcache==0.5.4
protobuf==7.37.0
pyarrow==26.0.1
python-dateutil==4.0.0
PyYAML==6.0.5
regex==2026.12.10
requests==2.34.2
safetensors==0.8.0
scikit-learn==1.9.1
scipy==1.17.1
sentencepiece==0.2.3
seqeval==1.2.2
sympy==1.13.1
tensorboard==2.22.0
tensorboard-data-server==0.7.2
tensorboardX==2.6.5
threadpoolctl==3.8.0
tokenizers==0.21.4
tqdm==4.70.1
transformers==4.49.0
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.1
Werkzeug==3.1.9
xxhash==4.1.0
yarl==1.25.1
PINS
echo "[$(date '+%F %T')] venv start"
python3 -m venv venv || { echo "symlinked venv failed, retrying with --copies"; rm -rf venv; python3 -m venv --copies venv; }
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
venv/bin/python -m pip install -r setup/requirements_eval.txt
venv/bin/python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
echo "[$(date '+%F %T')] venv done"
