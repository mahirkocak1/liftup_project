# Software-Defined Avionics & Visual Target Tracking (ROS 2 Jazzy)

Autonomous visual target detection and tracking simulation for UAVs built natively on **Ubuntu 24.04 LTS**, **ROS 2 Jazzy**, **Gazebo Sim (Harmonic)**, **ArduPilot SITL**, and **MAVROS** — **without Docker**.

Forked from [EfeDogan/liftup_project](https://github.com/EfeDogan/liftup_project), this version transitions the simulation pipeline into a modular ROS 2 `ament_python` workspace (`uav_tracking`) with full Gazebo–ROS 2 topic/service bridging and MAVLink body-frame velocity control.

---

## System Architecture

```text
+-------------------+      ros_gz_bridge       +----------------------+
|    Gazebo Sim     | -----------------------> |  /camera/image_raw   |
|  (tracking_world) | <----------------------- |  /gimbal/cmd_yaw     |
|                   |  SetEntityPose service   |  .../set_pose        |
+-------------------+                          +----------+-----------+
                                                          |
                                                          v
+-------------------+         MAVROS           +----------------------+
|  ArduPilot SITL   | <----------------------> |  follow_target_node  |
|   (ArduCopter)    |   UDP :14551 (MAVLink)   |  (Vision + Control)  |
+-------------------+                          +----------------------+
```

- **Native Execution (No Docker):** Runs directly on the host Ubuntu system for hardware-accelerated Gazebo rendering and zero-overhead ROS 2 DDS communication.
- **Visual Detection & Control (`follow_target_node`):** Segments the red target box in HSV color space, estimates target bearing and distance using vehicle pose/altitude, and publishes velocity setpoints (`FRAME_BODY_OFFSET_NED`) to `/mavros/setpoint_raw/local`.
- **Target Trajectory Controller (`move_target_node`):** Moves the target box inside Gazebo via the bridged `/world/tracking_world/set_pose` (`ros_gz_interfaces/srv/SetEntityPose`) service using configurable trajectories (`line`, `slalom`, `range`).

---

## Repository Structure

```text
liftup_project/
├── simulation/
│   ├── start-gazebo.sh                  # Launches Gazebo Sim with tracking_world
│   └── start-sitl.sh                    # Launches ArduPilot SITL (gazebo-iris) + MAVProxy
└── ros2_ws/
    └── src/
        └── uav_tracking/
            ├── config/
            │   ├── mavros_params.yaml   # Suppresses unmapped distance_sensor warnings
            │   └── tracking_params.yaml # Minimum altitude, target distance, detector params
            ├── launch/
            │   └── sim_tracking.launch.py # Starts gz_bridge, MAVROS, stream rate & nodes
            └── uav_tracking/
                ├── follow_target_node.py  # Visual tracking & MAVROS velocity controller
                └── move_target_node.py    # Gazebo target motion controller
```

---

## Prerequisites (Native Ubuntu 24.04)

1. **ROS 2 Jazzy** (`ros-jazzy-desktop`)
2. **ROS 2 Gazebo Bridge, MAVROS & Vision Dependencies:**
   ```bash
   sudo apt update
   sudo apt install -y \
     ros-jazzy-ros-gz-bridge \
     ros-jazzy-ros-gz-interfaces \
     ros-jazzy-mavros \
     ros-jazzy-mavros-extras \
     ros-jazzy-cv-bridge \
     ros-jazzy-image-tools \
     python3-numpy \
     python3-opencv
   ```
3. **Gazebo Sim (Harmonic)** and **ArduPilot SITL** (`ardupilot` + `ardupilot_gazebo` plugin configured on the host machine).

> **NumPy ABI Compatibility Note:** ROS 2 Jazzy's `cv_bridge` is built against Ubuntu's system **NumPy 1.26** (`python3-numpy`). Ensure no user-level NumPy 2.x installation exists in `~/.local/lib/python3.12/site-packages/`, as it will cause `cv_bridge` to crash at runtime.

---

## Build Instructions

```bash
source /opt/ros/jazzy/setup.bash
cd ~/İndirilenler/liftup_project-main/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

---

## Running the Simulation

Open **4 terminals** on the host machine:

### Terminal 1 — Start Gazebo World
```bash
cd ~/İndirilenler/liftup_project-main
bash simulation/start-gazebo.sh tracking
```

### Terminal 2 — Start ArduPilot SITL & Takeoff
```bash
cd ~/İndirilenler/liftup_project-main
bash simulation/start-sitl.sh
```
Once `AP: EKF3 IMU0/1 is using GPS` appears in the MAVProxy console, switch to `GUIDED` mode, arm, and climb above the `3.0 m` tracking threshold:
```text
mode guided
arm throttle
takeoff 4
```

### Terminal 3 — Launch ROS 2 Bridge, MAVROS & Tracking Nodes
```bash
source /opt/ros/jazzy/setup.bash
source ~/İndirilenler/liftup_project-main/ros2_ws/install/setup.bash
ros2 launch uav_tracking sim_tracking.launch.py move_target:=true pattern:=line show_window:=false
```

#### Launch Arguments
| Argument | Default | Description |
| :--- | :--- | :--- |
| `fcu_url` | `udp://:14551@` | MAVLink UDP connection URL from SITL |
| `fly` | `true` | Enable velocity setpoint publishing when `GUIDED` + `ARMED` |
| `move_target` | `false` | Enable automated target box motion in Gazebo |
| `pattern` | `line` | Target trajectory pattern (`line`, `slalom`, `range`) |
| `show_window` | `false` | Built-in OpenCV GUI window (keep `false` on Wayland; use Terminal 4) |

### Terminal 4 — Live Annotated Camera Feed (Recommended)
```bash
source /opt/ros/jazzy/setup.bash
ros2 run image_tools showimage --ros-args -r image:=/tracking/image_annotated
```

---

## Key ROS 2 Topics & Services

| Name | Type | Description |
| :--- | :--- | :--- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Bridged RGB camera stream from the Iris gimbal camera |
| `/tracking/image_annotated` | `sensor_msgs/msg/Image` | Live camera feed overlaid with target bounding box and status |
| `/tracking/status` | `std_msgs/msg/String` | Tracking state (`WAITING` / `TRACKING`), distance, and behavior mode |
| `/mavros/setpoint_raw/local` | `mavros_msgs/msg/PositionTarget` | Body-frame velocity commands sent to ArduPilot |
| `/world/tracking_world/set_pose` | `ros_gz_interfaces/srv/SetEntityPose` | Bridged Gazebo service used to move the target box |

---

## Troubleshooting

- **Node stays in `WAITING` state:** Check `min_altitude` in `ros2_ws/src/uav_tracking/config/tracking_params.yaml` (default `3.0 m`). If the UAV took off below `3.0 m`, raise altitude in MAVProxy using `guided 4` (or `position 0 0 -4`).
- **Missing `/mavros/local_position/pose` messages:** `sim_tracking.launch.py` automatically requests `LOCAL_POSITION_NED` at 20 Hz via `MAV_CMD_SET_MESSAGE_INTERVAL` (`command: 511, param1: 32.0, param2: 50000.0`).
