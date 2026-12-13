#!/usr/bin/env python3
"""Create the tiny spark2_5 fixture checkpoint under transformers 4.57.1 with the
PRISTINE modeling code — mirroring the real checkpoint (only
model.embedding.weight on disk, lm_head tied at load time).
"""
import sys
from pathlib import Path

import torch
import transformers

print("creator transformers:", transformers.__version__)
from transformers import AutoConfig, AutoModelForCausalLM

assert len(sys.argv) > 1, "usage: create_fixture.py <fixture-dir>"
src = Path(sys.argv[1])
cfg = AutoConfig.from_pretrained(str(src), trust_remote_code=True)
torch.manual_seed(42)
model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

# sanity on the created model: tie is real at init
assert model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
model.save_pretrained(str(src), safe_serialization=True)

files = sorted(p.name for p in src.iterdir())
print("fixture files:", files)
assert "model.safetensors" in files
# confirm the checkpoint ships only the embedding (tied lm_head dropped on save)
from safetensors import safe_open
with safe_open(str(src / "model.safetensors"), framework="pt") as f:
    keys = list(f.keys())
print(f"{len(keys)} tensors; lm_head present: {any('lm_head' in k for k in keys)}")
assert not any("lm_head" in k for k in keys), "fixture must mirror the real checkpoint (no lm_head tensor)"
assert any("embedding" in k for k in keys)
print("fixture OK")
