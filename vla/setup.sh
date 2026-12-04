#!/usr/bin/env bash
# Add pinned extras without replacing the installed Isaac torch/numpy stack.
set -euo pipefail
VLA_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/isaacsim}"
VLA_DEPS="${VLA_DEPS:-$(dirname "$VLA_DIR")/isaaclab/.deps/smolvla}"
if [[ ! -d "$VLA_DEPS/lerobot" ]]; then
    "$ISAACSIM_PATH/python.sh" -m pip install --target "$VLA_DEPS" --no-deps -r "$VLA_DIR/requirements.txt"
fi
PYTHONPATH="$VLA_DEPS${PYTHONPATH:+:$PYTHONPATH}" "$ISAACSIM_PATH/python.sh" - <<'PY'
import importlib.metadata as metadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
for name in ('lerobot','torch','transformers','numpy','datasets'):
    print(f'{name}=={metadata.version(name)}')
assert metadata.version('lerobot')=='0.4.4', 'Use the pinned dependency directory'
print('Imports OK. No model download or robot connection.')
PY
