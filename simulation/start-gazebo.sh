set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
AP_GZ_MODELS="${ARDUPILOT_GAZEBO_DIR:-$HOME/ardupilot_gazebo}"
[ -d /opt/ardupilot-gazebo/share/ardupilot_gazebo ] && AP_GZ_MODELS=/opt/ardupilot-gazebo/share/ardupilot_gazebo

world=${1:-tracking}
if [ "$#" -gt 0 ]; then shift; fi
case "$world" in
    tracking) world_file="$PROJECT_DIR/simulation/worlds/tracking_world.sdf" ;;
    runway) world_file="$AP_GZ_MODELS/worlds/iris_runway.sdf" ;;
    *) echo 'Kullanım: bash start-gazebo.sh [tracking|runway] [gz sim seçenekleri]' >&2; exit 2 ;;
esac
exec gz sim -r "$@" "$world_file"
