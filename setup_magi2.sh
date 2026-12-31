#!/usr/bin/env bash
# Finds ComfyUI's own Python and starts the setup. Another one: PY=/path/to/python ./setup_magi2.sh
cd "$(dirname "$0")" || exit 1
COMFY="$(cd ../.. && pwd)"  # also right when the pack is a link to a folder somewhere else
works() { [ -n "$1" ] && "$1" -c "import torch, huggingface_hub" >/dev/null 2>&1; }
if [ -n "$PY" ]; then
  works "$PY" || { echo "$PY has no PyTorch or huggingface_hub, so it is not ComfyUI's Python."; exit 1; }
else
  for p in "$COMFY/venv/bin/python" "$COMFY/.venv/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" "$(command -v python)" "$(command -v python3)"; do
    if works "$p"; then PY="$p"; break; fi
  done
  [ -n "$PY" ] || { echo "Could not find ComfyUI's own Python. Start it like this: PY=/path/to/python ./setup_magi2.sh"; exit 1; }
fi
exec "$PY" setup_magi2.py "$@"
