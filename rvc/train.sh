#!/usr/bin/env bash
set -euo pipefail
RVC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$RVC_ROOT/.venv/bin/python" "$RVC_ROOT/scripts/train.py" "$@"
