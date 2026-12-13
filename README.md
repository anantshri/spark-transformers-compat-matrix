# spark-transformers-compat-matrix

Reproducible four-version verification matrix for the community PR
[XHToken/Spark-X2.6-4B #69](https://huggingface.co/XHToken/Spark-X2.6-4B/discussions/69)
(`modeling_spark.py`: model-construction + silent generation-corruption fixes
for transformers >= 5.0, with the 4.57.x path retained).

Every push to `main` runs the matrix on free GitHub-hosted CPU runners —
**Actions tab → the run → Summary** shows the full table; per-cell details
are in the run log and the `matrix-details` artifact.

## What is tested

16 cells = 4 transformers versions (4.57.1 / 5.0.0 / 5.15.0 / 5.24.1) ×
4 file variants, all fetched from the model repo at pinned revisions:

| variant | source |
|---|---|
| `pristine` | vendor file @ `64ca8f2a` (the PR's base) |
| `v2` | first push @ `9acd2160` (5.24-only mask kwargs) |
| `prev` | signature-dispatch head @ `b2072c5f` |
| `patched` | pristine + [`patches/v4.patch`](patches/v4.patch) (current proposal) |

Per cell (`harness/test_cell.py`): load → **checkpoint-tensor audit** (every
on-disk tensor must equal the post-load value — catches transformers 5.0.x
re-running `_init_weights` after loading, which silently re-randomized the
embedding and all attention/MLP projections) → tie via `data_ptr` →
fwd+bwd finite → greedy generate with cache-on == cache-off (a dropped KV
cache diverges) → cache-length advance → fresh-`from_config` init sanity.

## Expected results

| transformers | pristine | v2 | prev | patched |
|---|---|---|---|---|
| 4.57.1 | OK | mask TypeError | OK | OK |
| 5.0.0 | load fails | **audit fails: 25/34 tensors re-randomized** | audit fails | OK |
| 5.15.0 | load fails | mask TypeError | OK | OK |
| 5.24.1 | load fails | OK | OK | OK |

## Run locally

```bash
bash harness/run_matrix_ci.sh          # needs python3, curl, patch; CPU only
```

`SPARK_V3_WORK`-style scratch dirs are not needed; everything is fetched
from the model repo at pinned revisions and built in place.

`harness/probe_500.py <repo-dir> <out-dir> <tag>` dumps prefill logits +
a `create_causal_mask` probe per version (the evidence used to separate the
mask layer from the weight-loading layer during diagnosis).
