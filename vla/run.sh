#!/usr/bin/env bash
set -euo pipefail
VLA_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$VLA_DIR")"
ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/isaacsim}"
ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
VLA_DEPS="${VLA_DEPS:-$REPO_DIR/isaaclab/.deps/smolvla}"
command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$command_name" == lesson ]]; then
    exec /usr/bin/python3 "$VLA_DIR/lesson.py" "$@"
fi
if [[ "$command_name" == real-ros ]]; then
    unset PYTHONPATH
    set +u
    source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
    set -u
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-39}"
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
    # Keep the Isaac/LeRobot binary packages out of host ROS Python.
    export PYTHONPATH="$REPO_DIR/isaaclab:$VLA_DIR:${PYTHONPATH:-}"
    exec /usr/bin/python3 "$VLA_DIR/real_ros.py" "$@"
fi
if [[ ! -d "$VLA_DEPS/lerobot" ]]; then
    echo "LeRobot dependencies missing: $VLA_DEPS. See vla/README.md." >&2
    exit 1
fi
export PYTHONPATH="$VLA_DEPS:$REPO_DIR/isaaclab:$VLA_DIR:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_physx${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
case "$command_name" in
    convert) script=convert_dataset ;;
    infer) script=infer ;;
    train) script=train_smolvla ;;
    sim) script=sim_policy ;;
    real) script=real_policy ;;
    capture) script=capture_case ;;
    test) exec "$ISAACSIM_PATH/python.sh" -m unittest discover -s "$VLA_DIR/tests" -v "$@" ;;
    *) echo "Usage: $0 {lesson|convert|infer|train|sim|real|capture|test} [arguments]"; exit 0 ;;
esac
exec "$ISAACSIM_PATH/python.sh" "$VLA_DIR/$script.py" "$@"
