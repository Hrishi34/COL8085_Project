"""Download gokuls/BERT-tiny-sst2 + SST-2 and convert the weights to safetensors.

Usage: python -I fetch.py MODEL_RAW_DIR MODEL_DIR DATA_DIR
  MODEL_RAW_DIR, DATA_DIR must not exist yet (downloads land in fresh directories).
  MODEL_DIR gets the converted safetensors model + tokenizer files.

The checkpoint only ships pytorch_model.bin (a pickle). It is loaded with
torch.load(weights_only=True), which restricts what the unpickler may execute,
and re-saved as safetensors. training_args.bin (also a pickle) is never fetched.
"""
import json
import random
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertForSequenceClassification

REPO = "gokuls/BERT-tiny-sst2"
FILES = ["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "pytorch_model.bin"]


def main(raw_dir, model_dir, data_dir):
    raw_dir, model_dir, data_dir = map(Path, (raw_dir, model_dir, data_dir))
    for d in (raw_dir, data_dir):
        if d.exists():
            sys.exit(f"{d} already exists; pass a fresh directory")
    raw_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    for f in FILES:
        hf_hub_download(REPO, f, local_dir=raw_dir)

    cfg = BertConfig.from_pretrained(raw_dir)
    print("config:", {k: getattr(cfg, k) for k in
                      ("num_hidden_layers", "hidden_size", "num_attention_heads",
                       "intermediate_size", "hidden_act", "layer_norm_eps",
                       "num_labels", "max_position_embeddings")})

    sd = torch.load(raw_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias"): v
          for k, v in sd.items()}
    model = BertForSequenceClassification(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing keys:", missing)
    print("unexpected keys:", unexpected)
    allowed_missing = {"bert.embeddings.position_ids"}
    allowed_unexpected = {"bert.embeddings.position_ids"}
    if set(missing) - allowed_missing or set(unexpected) - allowed_unexpected:
        sys.exit("state dict does not match architecture")
    print("params:", sum(p.numel() for p in model.parameters()))
    model.save_pretrained(model_dir, safe_serialization=True)
    for f in FILES:
        if f not in ("pytorch_model.bin", "config.json"):
            shutil.copy(raw_dir / f, model_dir / f)

    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "sst2")
    val = [{"sentence": r["sentence"], "label": r["label"]} for r in ds["validation"]]
    rng = random.Random(0)
    train = [r for r in ds["train"] if len(r["sentence"].split()) >= 12]
    cal = [{"sentence": r["sentence"], "label": r["label"]} for r in rng.sample(train, 2000)]
    for name, rows in (("val", val), ("calib", cal)):
        with open(data_dir / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print("val:", len(val), "calib:", len(cal))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
