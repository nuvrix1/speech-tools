#!/usr/bin/env bash
set -euo pipefail
RVC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APPLIO_COMMIT=59c113106c0dfff647324ab1a80c286f17b51929
cd "$RVC_ROOT"
command -v uv >/dev/null
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
if [[ ! -d vendor/Applio/.git ]]; then
  git clone https://github.com/IAHispano/Applio.git vendor/Applio
  git -C vendor/Applio checkout "$APPLIO_COMMIT"
fi
if [[ "$(git -C vendor/Applio rev-parse HEAD)" != "$APPLIO_COMMIT" ]]; then
  printf '%s\n' "Applio checkout differs from the recorded commit; inspect vendor/Applio before changing it." >&2
  exit 1
fi
if [[ ! -d .venv ]]; then
  uv venv .venv --python 3.12
fi
uv pip install --python .venv/bin/python -r vendor/Applio/requirements-engine.txt
mkdir -p config logs models reports
export APPLIO_CONFIG_FILE="$RVC_ROOT/config/applio.json"
export APPLIO_LOGS_DIR="$RVC_ROOT/logs"
cd vendor/Applio
"$RVC_ROOT/.venv/bin/python" -m rvc.lib.tools.prerequisites_download --models
