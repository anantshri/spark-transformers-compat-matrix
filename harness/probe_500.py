#!/usr/bin/env python3
"""Diagnose the 5.0.0 first-token divergence: dump prefill logits + probe
create_causal_mask output on identical inputs across versions."""
import hashlib
import sys
from pathlib import Path

import torch
import transformers

repo = sys.argv[1]
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
tag = sys.argv[3]
print(f"== {tag} transformers={transformers.__version__}")

from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, trust_remote_code=True)
model.eval()

prompt_ids = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]])
attn = torch.ones_like(prompt_ids)

with torch.no_grad():
    # prefill exactly like generate: attention_mask=ones, no cache
    o = model(input_ids=prompt_ids, attention_mask=attn, use_cache=False)
    logits = o.logits.float()          # [1, 12, vocab]
    last = logits[0, -1]
    top5 = torch.topn(last, 5).values if hasattr(torch, "topn") else torch.topk(last, 5).values
    top5i = torch.topn(last, 5).indices if hasattr(torch, "topn") else torch.topk(last, 5).indices
    save_file({"logits": logits[0, ::4, ::64].contiguous()}, str(out / f"logits-{tag}.safetensors"))  # strided sample for cmp
    # every position's argmax
    am = logits[0].argmax(-1)
    print("argmax per position:", am.tolist())
    print("last-pos top5:", [(int(i), round(float(v), 3)) for v, i in zip(top5, top5i)])
    print("logits checksum:", hashlib.sha256(logits[0].numpy().tobytes()).hexdigest()[:16])

    # mask probe: identical inputs through the installed create_causal_mask
    from transformers.masking_utils import create_causal_mask
    import inspect
    params = inspect.signature(create_causal_mask).parameters
    past_len = 0
    cache_position = torch.arange(prompt_ids.shape[1])
    past_kv = None
    kwargs = {
        "config": model.config,
        "attention_mask": attn,
        "position_ids": cache_position.unsqueeze(0),
    }
    kwargs["inputs_embeds" if "inputs_embeds" in params else "input_embeds"] = torch.zeros(
        1, prompt_ids.shape[1], model.config.hidden_size, dtype=torch.bfloat16
    )
    if "cache" in params:
        kwargs["cache"] = past_kv
    else:
        kwargs["past_key_values"] = past_kv
    if "cache_position" in params:
        kwargs["cache_position"] = cache_position
    mask = create_causal_mask(**kwargs)
    if mask is None:
        print("MASK: None")
        save_file({"mask": torch.zeros(1)}, str(out / f"mask-{tag}.safetensors"))
    else:
        m = mask if torch.is_tensor(mask) else None
        if m is None:
            print(f"MASK: non-tensor type {type(mask)}")
            save_file({"mask": torch.zeros(1)}, str(out / f"mask-{tag}.safetensors"))
        else:
            print(f"MASK: shape={tuple(m.shape)} dtype={m.dtype} "
                  f"min={float(m.min()):.3f} max={float(m.max()):.3f} "
                  f"nzero={(m == 0).sum().item()} noneg={(m != 0).sum().item()}"
                  + (f" nan={(torch.isnan(m)).sum().item()}" if m.is_floating_point() else ""))
            save_file({"mask": m.float()[0, 0].contiguous()}, str(out / f"mask-{tag}.safetensors"))  # first head slice
print("saved:", sorted(p.name for p in out.iterdir() if tag in p.name))
