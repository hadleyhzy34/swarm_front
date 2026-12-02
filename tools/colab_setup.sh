#!/bin/bash
# Build the sim + Python module on a Google Colab GPU runtime (or any Linux box with a CUDA torch already installed)
# and run the checks. Uses the runtime's own Python and torch (no uv venv): pip only adds the build tools.
#   cd /content/swarm_front && bash tools/colab_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$(command -v python3)}
[ -n "${NO_PIP:-}" ] || "$PY" -m pip install -q "nanobind>=2.4" "cmake>=3.24" ninja pytest
cmake -S . -B "${BUILD:=build}" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSF_BUILD_GDEXT=OFF -DSF_BUILD_PYTHON=ON \
      -DPython_EXECUTABLE="$PY"
cmake --build "$BUILD"
"$BUILD"/tests/sf_tests | tail -1
PYTHONPATH=python "$PY" -m pytest -q python/tests | tail -1
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|',
torch.cuda.get_device_name() if torch.cuda.is_available() else '-', '| bf16', torch.cuda.is_bf16_supported())"
echo "CPU cores: $(nproc) (the sim steps on one core)"
