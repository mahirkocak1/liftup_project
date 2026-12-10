set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME_DIR="$PROJECT_DIR/runtime/sitl"
[ -d /workspace ] && RUNTIME_DIR=/workspace/runtime/sitl

ap_root="${ARDUPILOT_DIR:-$HOME/ardupilot}"
[ -d /opt/ardupilot ] && ap_root=/opt/ardupilot

gui=0
if [ "${1:-}" = --gui ]; then gui=1; shift; fi
mkdir -p "$RUNTIME_DIR"
export TMPDIR="$RUNTIME_DIR"

args=(
    -v ArduCopter -f gazebo-iris --model JSON --no-rebuild
    --use-dir="$RUNTIME_DIR"
    --add-param-file="$ap_root/Tools/autotest/default_params/copter.parm"
    --add-param-file="$ap_root/Tools/autotest/default_params/gazebo-iris.parm"
    --out=127.0.0.1:14551
)
if [ "$gui" -eq 1 ]; then
    args+=(--map --console)
    export SITL_RITW_MINIMIZE=0
else
    export DISPLAY=
fi
cd "$ap_root/ArduCopter"
exec python3 "$ap_root/Tools/autotest/sim_vehicle.py" "${args[@]}" "$@"
