#!/usr/bin/env bash
# Explicit opt-in to the separately built backend; the baseline launcher is unchanged.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$project_root/outputs/fold_response_v1/portable.json" ]]; then
    export FOLD_PORTABLE_SCENE=1 NUMPY_MADVISE_HUGEPAGE=0
    exec "$project_root/.venv-learn/bin/python" "$@"
fi
export LD_LIBRARY_PATH="$project_root/.tools/cxx/lib:/usr/local/cuda-12.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Avoid long transparent-huge-page allocation stalls on the shared host.
# This changes NumPy allocation advice only, not simulation numerics.
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"
exec "$project_root/.venv-build/bin/python" "$@"
