#!/usr/bin/env python3
"""One matrix cell: load the fixture with a given modeling_spark.py variant and run
the cache-correctness battery.

Exit codes:
  0 PASS
  3 LOAD-FAIL  (documented expectation: pristine modeling on transformers 5.x)
  4 FWD-FAIL   (documented expectation: v2 all-unconditional mask kwargs on 4.x)
  5 GEN-FAIL   (cache-on diverges from cache-off -> KV cache dropped)
  6 other assertion failure
"""
import sys
import traceback
from pathlib import Path

import torch
import transformers

repo = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "full"
print(f"cell: repo={repo} transformers={transformers.__version__}")

from transformers import AutoModelForCausalLM

# deterministic fixture input (no tokenizer involved)
prompt_ids = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]])
assert prompt_ids.shape[1] > 8  # longer than sliding_window to exercise the sliding mask

try:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(repo), dtype=torch.bfloat16, trust_remote_code=True
        )
    except TypeError:
        # 4.x generations spell it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            str(repo), torch_dtype=torch.bfloat16, trust_remote_code=True
        )
except Exception as e:
    print(f"LOAD-FAIL: {type(e).__name__}: {e}")
    sys.exit(3)

model.eval()

try:
    # every checkpoint tensor must land in the model untouched — catches
    # post-load re-initialization (transformers 5.0.x re-runs _init_weights)
    from safetensors.torch import load_file
    ck = load_file(str(Path(repo) / "model.safetensors"))
    sd = model.state_dict()
    mismatched = [k for k, v in ck.items() if not torch.equal(sd[k].cpu(), v.to(sd[k].dtype).cpu())]
    print(f"checkpoint tensors applied untouched: {len(ck) - len(mismatched)}/{len(ck)}"
          + (f" MISMATCHED: {mismatched}" if mismatched else ""))
    assert not mismatched, f"post-load weight corruption: {mismatched}"

    # tie check
    lm_ptr = model.get_output_embeddings().weight.data_ptr()
    emb_ptr = model.get_input_embeddings().weight.data_ptr()
    tied = lm_ptr == emb_ptr
    print(f"tie: lm_head.data_ptr()==embedding.data_ptr() -> {tied}")
    assert tied, "lm_head is NOT tied to model.embedding"

    # forward + backward finite loss
    out = model(input_ids=prompt_ids, labels=prompt_ids.clone())
    loss = out.loss
    assert torch.isfinite(loss).item(), f"non-finite loss {loss}"
    loss.backward()
    grads_finite = all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    assert grads_finite, "non-finite gradients"
    model.zero_grad(set_to_none=True)
    print(f"fwd+bwd: loss={loss.item():.4f} finite, grads finite")
except Exception as e:
    print(f"FWD-FAIL: {type(e).__name__}: {e}")
    sys.exit(4)

if mode == "load-only":
    print("PASS (load-only)")
    sys.exit(0)

try:
    # fresh-init sanity: from_config must still genuinely initialize
    # (the _is_hf_initialized guard must not skip fresh models)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(str(repo), trust_remote_code=True)
    fresh = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    w = fresh.get_input_embeddings().weight.data
    assert torch.isfinite(w).all() and float(w.std()) > 0, "fresh init produced degenerate weights"
    print(f"from_config fresh init: std={float(w.std()):.4f} finite OK")
    del fresh
except Exception as e:
    print(f"from-config-FAIL: {type(e).__name__}: {e}")
    sys.exit(7)

try:
    # greedy generation: cache-on must equal cache-off
    gen_kwargs = dict(
        max_new_tokens=12, do_sample=False, pad_token_id=2, eos_token_id=None
    )
    with torch.no_grad():
        gen_on = model.generate(input_ids=prompt_ids, use_cache=True, **gen_kwargs)
        gen_off = model.generate(input_ids=prompt_ids, use_cache=False, **gen_kwargs)
    identical = torch.equal(gen_on, gen_off)
    print(f"greedy cache-on == cache-off: {identical}")
    print(f"  cache-on : {gen_on[0].tolist()}")
    print(f"  cache-off: {gen_off[0].tolist()}")
    assert identical, "cache-on generation diverges from cache-off (KV cache dropped)"

    # cache length advance: 0 -> prefill -> prefill+1
    with torch.no_grad():
        o1 = model(input_ids=prompt_ids, use_cache=True)
        cache = o1.past_key_values
        len_prefill = cache.get_seq_length()
        nxt = gen_on[:, -1:]
        o2 = model(
            input_ids=nxt, past_key_values=cache, use_cache=True,
            cache_position=torch.tensor([prompt_ids.shape[1]]),
        )
        len_step = cache.get_seq_length()
    print(f"cache length: 0 -> {len_prefill} -> {len_step}")
    assert len_prefill == prompt_ids.shape[1], f"prefill cache len {len_prefill} != {prompt_ids.shape[1]}"
    assert len_step == prompt_ids.shape[1] + 1, f"decode cache len {len_step}"
except AssertionError as e:
    print(f"GEN-FAIL: {e}")
    sys.exit(5)
except Exception:
    traceback.print_exc()
    sys.exit(6)

print("PASS")
