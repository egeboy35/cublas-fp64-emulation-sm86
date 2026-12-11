#!/usr/bin/env bash
# Python env for E2 (cuTile). Uses the system Python 3.14; downloads cuda-tile, cupy-cuda13x, numpy (~90 MB).
set -e
if ! python3 -m venv /root/lab/venv 2>/dev/null; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q -o DPkg::Lock::Timeout=600 python3-venv > /dev/null
  python3 -m venv /root/lab/venv
fi
/root/lab/venv/bin/pip install -q cuda-tile cupy-cuda13x numpy 2>&1 | tail -3
/root/lab/venv/bin/pip list 2>/dev/null | grep -i -E 'cuda|cupy|numpy'
P=$(/root/lab/venv/bin/python -c 'import cuda.tile, os; print(os.path.dirname(cuda.tile.__file__))')
echo "cuda.tile at $P"
echo "=== env vars / tileiras lookup in cuda.tile ==="
grep -rhoE "CUDA_TILE_[A-Z_]+|TILEIRAS[A-Z_]*|CUDA_HOME|CUDA_PATH" $P --include=*.py | sort | uniq -c | sort -rn | head -20
grep -rn "tileiras" $P --include=*.py | head -12
echo "=== signatures ==="
/root/lab/venv/bin/python - <<'EOF'
import inspect, cuda.tile as ct
for name in ["load", "store", "mma", "full", "num_tiles", "astype", "bid", "launch", "exp", "max", "sum", "reshape"]:
    f = getattr(ct, name, None)
    try: print(name, inspect.signature(f))
    except Exception as e: print(name, "->", type(f).__name__, e)
print("version", getattr(ct, "__version__", "?"))
EOF
