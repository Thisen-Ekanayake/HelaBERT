#!/usr/bin/env python3
"""Turns a downloaded encoder (config.json; tokenizer.json, or vocab.txt, or vocab.json and merges.txt; model.safetensors, pytorch_model.bin or flax_model.msgpack) into a
folder that eval/run_sinhala_glue.py and lab.py can read. BERT, RoBERTa and ELECTRA (the discriminator).

    python -I add_encoder.py SRC DST [--msgpack FOLDER]        (FOLDER: where the package msgpack is, if it is not installed; only needed for flax weights)

Nothing is trained or changed in the weights. What it does: the weights are written as safetensors under the PyTorch names (a pytorch_model.bin is read with
weights_only, so no code in it can run); a tokenizer that does not put <s> and </s>
([CLS] and [SEP]) around a text gets the usual template of its model type; the tokenizer is saved with the generic fast class, because newer versions of transformers write
class names that 4.49 does not know. The result is loaded once: every weight of the encoder has to come from the file."""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import BertWordPieceTokenizer, ByteLevelBPETokenizer, Tokenizer
from tokenizers.processors import TemplateProcessing
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dual_pooling_head import _load_encoder, marks_second_text  # noqa: E402


def flax_weights(path):
    """{PyTorch name: tensor} of a flax checkpoint: nested maps of arrays, an array being ExtType 1 = msgpack of (shape, type, bytes)."""
    import msgpack

    def array(code, data):
        if code != 1:
            raise ValueError(f"extension type {code}")
        shape, kind, raw = msgpack.unpackb(data, raw=False)
        return np.frombuffer(raw, np.dtype(kind)).reshape(shape)
    with open(path, "rb") as f:
        tree = msgpack.unpackb(f.read(), raw=False, ext_hook=array, strict_map_key=False)
    out = {}

    def walk(node, name):
        for k, v in node.items():
            if isinstance(v, dict):
                walk(v, name + [k])
            else:
                v = v.T if k == "kernel" else v                              # flax keeps a dense layer's matrix transposed
                last = {"kernel": "weight", "scale": "weight", "embedding": "weight"}.get(k, k)
                out[".".join(name + [last])] = torch.from_numpy(np.ascontiguousarray(v).astype(np.float32))
    walk(tree, [])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--msgpack", default="")
    a = ap.parse_args()
    if a.msgpack:
        sys.path.append(a.msgpack)
    os.makedirs(a.dst, exist_ok=True)
    with open(os.path.join(a.src, "config.json")) as f:
        config = json.load(f)
    shutil.copy(os.path.join(a.src, "config.json"), a.dst)
    flax, pickled = (os.path.join(a.src, x) for x in ("flax_model.msgpack", "pytorch_model.bin"))
    if os.path.isfile(flax) or os.path.isfile(pickled):
        weights = flax_weights(flax) if os.path.isfile(flax) else {k: v.contiguous().clone() for k, v in torch.load(pickled, map_location="cpu", weights_only=True).items()}
        save_file(weights, os.path.join(a.dst, "model.safetensors"), metadata={"format": "pt"})
    else:
        shutil.copy(os.path.join(a.src, "model.safetensors"), a.dst)
        weights = load_file(os.path.join(a.src, "model.safetensors"))
    print(f"{len(weights)} tensors, {sum(w.numel() for w in weights.values()):,} numbers, all finite: {all(bool(torch.isfinite(w).all()) for w in weights.values())}")

    here, about = lambda name: os.path.join(a.src, name), {}                                                  # noqa: E731
    if os.path.isfile(here("tokenizer_config.json")):
        with open(here("tokenizer_config.json")) as f:
            about = json.load(f)
    if config["model_type"] in ("bert", "electra"):
        names = {"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]", "mask_token": "[MASK]", "unk_token": "[UNK]"}
    else:
        names = {"bos_token": "<s>", "eos_token": "</s>", "cls_token": "<s>", "sep_token": "</s>", "pad_token": "<pad>", "mask_token": "<mask>", "unk_token": "<unk>"}
    names.update({k: v["content"] if isinstance(v, dict) else v for k, v in about.items() if k in names and v})
    if os.path.isfile(here("tokenizer.json")):
        core = Tokenizer.from_file(here("tokenizer.json"))
    elif os.path.isfile(here("vocab.txt")):                                  # word pieces of BERT and ELECTRA, with the defaults of their tokenizer classes
        core = BertWordPieceTokenizer(here("vocab.txt"), lowercase=about.get("do_lower_case", True), strip_accents=about.get("strip_accents"),
                                      handle_chinese_chars=about.get("tokenize_chinese_chars", True), **{k: names[k] for k in names if k != "mask_token"})._tokenizer
    else:                                                                    # RoBERTa's byte pieces
        core = ByteLevelBPETokenizer(here("vocab.json"), here("merges.txt"))._tokenizer
    core.no_truncation(), core.no_padding()
    if any(core.token_to_id(t) is None for t in names.values()):
        raise SystemExit(f"special tokens that the tokenizer does not know: {[t for t in names.values() if core.token_to_id(t) is None]}")
    cls, sep = names["cls_token"], names["sep_token"]
    around = core.encode("a", "b").tokens
    if not (around[0] == cls and around[-1] == sep and around.count(sep) > 1):
        two = [sep, sep] if config["model_type"] == "roberta" else [sep]
        second = 0 if config["model_type"] == "roberta" else 1                                                # token type of the second text
        core.post_processor = TemplateProcessing(single=[cls, "$A", sep], pair=[cls, "$A", *two, f"$B:{second}", f"{sep}:{second}"], special_tokens=[(t, core.token_to_id(t)) for t in (cls, sep)])
        print("the tokenizer did not add its special tokens; now:", cls, "a", *two, "b", sep)
    inputs = about.get("model_input_names") or ["input_ids", "attention_mask"] + ["token_type_ids"] * (config.get("type_vocab_size", 1) > 1)
    PreTrainedTokenizerFast(tokenizer_object=core, model_max_length=512, model_input_names=inputs, **names).save_pretrained(a.dst)

    model, info = _load_encoder(a.dst, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise SystemExit(f"weights that are not in the file: {info['missing_keys'][:5]} {info['mismatched_keys'][:5]}")
    print("in the file but not part of the encoder:", sorted(info["unexpected_keys"]))
    own = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}
    prefix = config["model_type"] + "."
    if not all(torch.equal(v, weights[prefix + k if prefix + k in weights else k].float()) for k, v in own.items()):
        raise SystemExit("a loaded weight differs from the file")
    tok, c = AutoTokenizer.from_pretrained(a.dst), AutoConfig.from_pretrained(a.dst)
    x = tok("මෙය පරීක්ෂණයකි.", "දෙවන වැකිය")
    print(type(model).__name__, type(tok).__name__, "| pair:", tok.convert_ids_to_tokens(x["input_ids"]), "| marks the second text:", marks_second_text(model, tok), "| keys:", list(x), "| layers", c.num_hidden_layers, "width", c.hidden_size, "words", c.vocab_size, "=", len(tok))


if __name__ == "__main__":
    main()
