#!/usr/bin/env bash
# Full four-version matrix for the Spark-X2.6-4B modeling_spark.py transformers-compat PR.
# Versions: 4.57.1 / 5.0.0 / 5.15.0 / 5.24.1 x variants: pristine / v2 (first push) /
# prev head (signature dispatch) / patched (v4). CPU only; needs network to huggingface.co.
set -euo pipefail

REV=64ca8f2a295b8ceb2757b9d4749a6558c4759e5b      # pristine vendor rev the PR patches against
V2SHA=9acd2160cd6adca18e8556d377ddb0c74558b86b    # first push: v2 (5.24-only mask kwargs)
PREVSHA=b2072c5f141b1ce58f9d873619d03a2783edca22  # second push: signature-adaptive mask (pre-_init_weights-fix)
BASE=https://huggingface.co/XHToken/Spark-X2.6-4B/raw
PY=${PY:-3.12}
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # repo root (script lives in harness/)
cd "$HERE"

echo "### venvs"
for v in t4:4.57.1 t50:5.0.0 t515:5.15.0 t5:5.24.1; do
  name=${v%%:*}; ver=${v##*:}
  if [ ! -x "venv-$name/bin/python" ]; then
    python3 -m venv "venv-$name"
    "venv-$name/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cpu torch
    "venv-$name/bin/pip" install --quiet "transformers==$ver"
  fi
  echo "venv-$name -> $("venv-$name/bin/python" -c 'import transformers; print(transformers.__version__)')"
done

echo "### vendor files @ $REV"
[ -f modeling_spark.py ] || curl -fsSL "$BASE/$REV/modeling_spark.py" -o modeling_spark.py
[ -f configuration_spark.py ] || curl -fsSL "$BASE/$REV/configuration_spark.py" -o configuration_spark.py
cp harness/fixture-config.json config.json

echo "### variants"
for d in repo-pristine repo-v2 repo-prev repo-patched; do
  rm -rf "$d"; mkdir -p "$d"
  cp config.json configuration_spark.py "$d"/
done
cp modeling_spark.py repo-pristine/modeling_spark.py
curl -fsSL "$BASE/$V2SHA/modeling_spark.py" -o repo-v2/modeling_spark.py
curl -fsSL "$BASE/$PREVSHA/modeling_spark.py" -o repo-prev/modeling_spark.py
cp modeling_spark.py repo-patched/modeling_spark.py
patch -p1 --quiet -d repo-patched -i "$PWD/patches/v4.patch"
echo "variants built"

echo "### fixture (created under 4.57.1 + pristine code)"
mkdir -p fixture
cp config.json configuration_spark.py modeling_spark.py fixture/
venv-t4/bin/python harness/create_fixture.py "$PWD/fixture" >/dev/null

echo "### distribute fixture checkpoint to variants"
for d in repo-pristine repo-v2 repo-prev repo-patched; do
  cp fixture/model.safetensors fixture/generation_config.json "$d"/
done

run_cell () { # venv variant mode expect -> prints "| venv | variant | rc | verdict |"
  local venv="$1" variant="$2" mode="$3" expect="$4" out rc
  out=$(HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error \
        "venv-$venv/bin/python" harness/test_cell.py "repo-$variant" "$mode" 2>&1) && rc=0 || rc=$?
  local verdict="MISMATCH"
  [ "$rc" -eq "$expect" ] && verdict="ok"
  printf '| %s | %s | %s | %s |\n' "$venv" "$variant" "$rc" "$verdict"
  {
    echo "--- cell $venv/$variant rc=$rc (want $expect) ---"
    echo "$out" | grep -E "checkpoint tensors|tie:|fwd\+bwd|cache-on == cache-off|cache length|LOAD-FAIL|FWD-FAIL|GEN-FAIL|PASS|from_config" || true
    [ "$verdict" = "ok" ] || echo "$out" | tail -20
  } >> cell-details.txt
}

SUMMARY="${GITHUB_STEP_SUMMARY:-${PWD}/matrix-summary.md}"
{
  echo "## Four-version matrix (CPU, BF16, greedy)"
  echo
  echo "| transformers | variant | exit code | expectation |"
  echo "|---|---|---|---|"
} > "$SUMMARY"
cell () { # venv variant mode expected-rc
  local row
  row=$(run_cell "$1" "$2" "$3" "$4")
  echo "$row" | tee -a "$SUMMARY"
}

#                 venv  variant   mode       expected rc
cell t4  pristine  full       0
cell t4  v2        full       4
cell t4  prev      full       0
cell t4  patched   full       0
cell t50 pristine  load-only  3
cell t50 v2        full       4
cell t50 prev      full       4
cell t50 patched   full       0
cell t515 pristine  load-only  3
cell t515 v2        full       4
cell t515 prev      full       0
cell t515 patched   full       0
cell t5  pristine  load-only  3
cell t5  v2        full       0
cell t5  prev      full       0
cell t5  patched   full       0

echo "### details"
cat cell-details.txt
