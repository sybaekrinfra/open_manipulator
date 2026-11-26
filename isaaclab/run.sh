#!/usr/bin/env bash
# Use the installed Isaac Sim Python, without uv or another virtual environment.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/isaacsim}"
command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command_name" in
    relay)
        ros_setup="/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
        if [[ ! -f "$ros_setup" ]]; then
            echo "ROS setup not found: $ros_setup" >&2
            exit 1
        fi
        set +u
        source "$ros_setup"
        set -u
        export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-39}"
        export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
        exec /usr/bin/python3 "$SCRIPT_DIR/ros_relay.py" "$@"
        ;;
    record|replay|inspect|test|train|policy|expert)
        if [[ ! -x "$ISAACSIM_PATH/python.sh" ]]; then
            echo "Isaac Sim Python not found: $ISAACSIM_PATH/python.sh" >&2
            exit 1
        fi
        export PYTHONPATH="$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_physx${PYTHONPATH:+:$PYTHONPATH}"
        if [[ "$command_name" == test ]]; then
            exec "$ISAACSIM_PATH/python.sh" -m unittest discover -s "$SCRIPT_DIR/tests" -v "$@"
        fi
        if [[ "$command_name" == inspect ]]; then command_name=inspect_dataset; fi
        if [[ "$command_name" == policy ]]; then command_name=run_policy; fi
        if [[ "$command_name" == expert ]]; then command_name=scripted_expert; fi
        exec "$ISAACSIM_PATH/python.sh" "$SCRIPT_DIR/$command_name.py" "$@"
        ;;
    *)
        echo "Usage: $0 {relay|record|replay|inspect|test|train|policy|expert} [arguments]"
        echo "Examples: $0 record --viz kit --rgb"
        echo "          $0 replay --dataset path/to/demos.hdf5 --viz kit"
        ;;
esac
