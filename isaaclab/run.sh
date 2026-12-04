#!/usr/bin/env bash
# Use the installed Isaac Sim Python, without uv or another virtual environment.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/isaacsim}"
command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command_name" in
    deploy)
        exec /usr/bin/python3 "$SCRIPT_DIR/deploy.py" "$@"
        ;;
    relay|deploy-ros|deploy-view|record-real|replay-real)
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
        ros_script=ros_relay
        if [[ "$command_name" == deploy-ros ]]; then ros_script=deploy_ros; fi
        if [[ "$command_name" == deploy-view ]]; then ros_script=deploy_view; fi
        if [[ "$command_name" == record-real ]]; then ros_script=record_real; fi
        if [[ "$command_name" == replay-real ]]; then ros_script=replay_real; fi
        exec /usr/bin/python3 "$SCRIPT_DIR/$ros_script.py" "$@"
        ;;
    record|replay|inspect|test|train|policy|expert|rl|deploy-plan|deploy-mirror|audit-predictions|pack-real)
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
        if [[ "$command_name" == rl ]]; then command_name=train_rl; fi
        if [[ "$command_name" == deploy-plan ]]; then command_name=deploy_plan; fi
        if [[ "$command_name" == deploy-mirror ]]; then command_name=deploy_mirror; fi
        if [[ "$command_name" == audit-predictions ]]; then command_name=audit_predictions; fi
        if [[ "$command_name" == pack-real ]]; then command_name=real_data; fi
        exec "$ISAACSIM_PATH/python.sh" "$SCRIPT_DIR/$command_name.py" "$@"
        ;;
    *)
        echo "Usage: $0 {relay|record|record-real|replay-real|pack-real|replay|inspect|test|train|policy|expert|rl|deploy|deploy-plan|deploy-ros|deploy-view|audit-predictions} [arguments]"
        echo "Examples: $0 record --viz kit --rgb"
        echo "          $0 replay --dataset path/to/demos.hdf5 --viz kit"
        ;;
esac
