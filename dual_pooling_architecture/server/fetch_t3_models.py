"""Downloads the T3 encoders (SinBERT-small/-large, XLM-R base) from the HF hub into repo/eval/models, and prints
the md5 of their weights (the SinBERT ones must equal the local /ml/SinBERT-* files). Run with env.sh sourced."""
import hashlib, os, time
from huggingface_hub import snapshot_download
DEST = "/mnt/data-new/helabert_dual_pooling/repo/eval/models"
REPOS = {"sinbert_small": "NLPC-UOM/SinBERT-small", "sinbert_large": "NLPC-UOM/SinBERT-large",
         "xlm_roberta_base": "FacebookAI/xlm-roberta-base"}
PATTERNS = ["config.json", "*.bin", "model.safetensors", "vocab.json", "merges.txt", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"]
for name, repo in REPOS.items():
    t0 = time.time()
    path = snapshot_download(repo, local_dir=os.path.join(DEST, name), allow_patterns=PATTERNS)
    files = sorted(os.listdir(path))
    w = [f for f in files if f in ("pytorch_model.bin", "model.safetensors")]
    md5 = {f: hashlib.md5(open(os.path.join(path, f), "rb").read()).hexdigest() for f in w}
    print(f"{name} <- {repo}: {files} {md5} ({time.time() - t0:.0f} s)", flush=True)
