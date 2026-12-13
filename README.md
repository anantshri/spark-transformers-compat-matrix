# spark-transformers-compat-matrix

Reproducible four-version verification matrix for the community PR
[XHToken/Spark-X2.6-4B #69](https://huggingface.co/XHToken/Spark-X2.6-4B/discussions/69)
(`modeling_spark.py`: model-construction + silent generation-corruption fixes
for transformers >= 5.0, with the 4.57.x path retained).

Every push to `main` runs the maintainer's own CI shape
(`.github/workflows/hf69.yml`, identical to
[FenjuFu's `hf69.yml`](https://github.com/FenjuFu/Spark-X2.5/blob/test/hf-69-compatibility/.github/workflows/hf69.yml)
on `Spark-X2.5`, with only the trigger branch and the pinned revision
adapted): **4 jobs** (transformers 4.57.1 / 5.0.0 / 5.15.0 / 5.24.1), each
downloading the real Spark-X2.6-4B tree **at the pushed PR revision**
(`5897faec` — includes the patched `modeling_spark.py`), running two
greedy prompts with cache on and off (`enable_thinking=False`), and gating
on: all 4 arms produce the expected answer, the tie is real (`data_ptr`),
and cache lengths advance. **Actions tab → run → Summary**; `result.json`
artifacts per job.

`harness/` + `patches/v4.patch` are the complementary diagnosis kit: a
16-cell variant matrix over pristine / v2 (`9acd2160`) / prev head
(`b2072c5f`) / patched (this PR) on a tiny fixture checkpoint, including
the checkpoint-tensor audit that found the 5.0.x post-load re-randomization
(`test_cell.py`), and `probe_500.py` for mask/logits probes.
