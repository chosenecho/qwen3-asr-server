#!/usr/bin/env bash
# Run via the compute host's job queue, from a private installation directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=${MODEL_ROOT:-/opt/qasr-m1}
export PYTHONPATH="$PWD/deps:$root/m3/deps"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PORT=${PORT:-18765}
export DATA_DIR="$PWD/data"
export ENGINE_VERSION=${ENGINE_VERSION:-$("$root/env/bin/python" -c 'from app.amd.models import source_version; print(source_version())')}
export API_KEYS
API_KEYS=$(cat "$PWD/api.key")
[[ -n "$API_KEYS" ]] || exit 1
exec "$root/env/bin/python" -m app.amd "$root" --serve
