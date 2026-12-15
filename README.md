# Drone SLAM Control (PX4 + RoboSense Airy + GLIM + 3D Sliding-Barrier Avoidance)

Companion-computer autonomy stack and PX4 v1.18.0 configuration for a 10" 6S quadcopter running:
- **Flight Controller:** AERO SELFIE H743 (`corvon_743v1`, PX4 `v1.18.0` custom build)
- **Companion Computer:** Radxa Dragon Q6A (`aarch64`, ROS 2 Jazzy + GLIM Vulkan GPU SLAM)
- **3D LiDAR:** RoboSense Airy (360° × 90° hemisphere, Ethernet on `enp1s0`)
- **Backup Sensors:** MicoAir MTF-01 optical flow (`TELEM2`), AERO SELFIE 50 m dToF (`UART8`), M100 GPS + QMC5883P compass (`GPS`/`I2C1`), Holybro 900 MHz radio (`UART4`), Crossfire RC (`UART1`).

## Repository Layout
```
radxa/
  px4_ev_bridge.py                 # MAVLink v2 <-> ROS 2 bridge: GLIM EV ODOMETRY (331) + Offboard velocity (84) + /px4/* telemetry
  safe_pos_node.py                 # 20 Hz pilot-assisted Safe Position mode with 1.2m->0.8m rubber-band sliding barrier & DJI-style landing
  compose.yaml                     # One-command docker compose for px4_ev_bridge + safe_pos
  scripts/
    start_drone_bag.sh             # Start detached zstd_fast MCAP recording (Airy + GLIM + PX4)
    stop_drone_bag.sh              # Cleanly flush & inspect MCAP bag
    export_foxglove_avoidance.py   # Offline 3D Foxglove MCAP generator using pure GLIM 6-DoF poses
    sim_shadow_avoidance.py        # Offline shadow-mode avoidance & GLIM-vs-PX4 flight evaluator
    pull_latest_ulog.py            # Pull latest PX4 .ulg from /fs/microsd/log over USB MAVLink FTP
    px4_set_ev_params.py           # Apply Step 1 PX4 EKF2 EV + switch + Offboard failsafe parameters
    verify_ev_fusion.py            # Live NSH verification of PX4 EKF2 EV fusion flags
px4/
  px4_v1.18.0_corvon_743v1_50m_dtof_mtf01.patch   # Patch vs PX4 v1.18.0 (filters MTF-01 built-in ToF so external 50m dToF is sole rangefinder)
  params/
    corvon743v1_px4_1.18_glim_ev_offboard.params  # Active GLIM EV + Offboard + switch layout snapshot
    corvon743v1_px4_1.18_tuned_final.params       # Pre-GLIM tuned GPS + 50m dToF + MTF-01 snapshot
    corvon743v1_px4_1.18_calibrated_backup.params # Calibrated baseline backup
```

## Hardware Mounting & Coordinate Extrinsics
- **Airy mount in drone `base_link` (FLU: `+X` Forward, `+Y` Left, `+Z` Up):**
  - Position: `(+0.20, -0.05, 0.00)` m (`20 cm` forward, `5 cm` right of center)
  - Orientation: Inverted sideways mount with cable (`-X_lidar`) pointing **LEFT**, `+X_lidar` **RIGHT**, `-Y_lidar` **FORWARD tilted `+6.22°` UP**, `+Z_lidar` **DOWN tilted `+6.22°` FORWARD** (verified via both floor-plane RANSAC and Airy IMU gravity vector).
- **PX4 USB link:** `/dev/ttyACM0` @ `115200` (MAVLink v2).

## Crossfire RC & Flight Mode Switch Layout
- **Channels (TYPR):** `CH1` = Throttle, `CH2` = Yaw, `CH3` = Pitch, `CH4` = Roll, `CH5` = Flight Mode (3-pos), `CH6` = Arm, `CH7` = Instant Kill.
- **3-Position Mode Switch (`RC_MAP_FLTMODE = 5`):**
  1. `COM_FLTMODE6 = 1` → **Altitude** (manual IMU + Baro fallback)
  2. `COM_FLTMODE4 = 2` → **Position** (GLIM 6-DoF EV fused; falls back to MTF-01 Optical Flow + Baro if Radxa stops)
  3. `COM_FLTMODE1 = 7` → **Offboard** (`safe_pos_node`: `1.2 m → 0.8 m` rubber-band sliding barrier)
- **Failsafe:** `COM_OBL_RC_ACT = 0` (**Position mode**) with `COM_OF_LOSS_T = 0.5 s`. If `radxa`, Airy, or GLIM stalls for `> 0.45 s`, `safe_pos_node` halts Offboard setpoints and PX4 automatically drops into regular Position hold.

## Safe Position Mode (`safe_pos_node.py`) Behavior
- **`> 1.2 m` from obstacles:** Feels like normal Position mode (`2.0 m/s` max XY, `1.0 m/s` max up, `0.8 m/s` max down, `60°/s` yaw; approach damping starts at `2.0 m`).
- **`1.2 m → 0.8 m` (`CUSHION_1.2M`):** Vector-summed rubber-band spring across `30°` azimuth sectors (`0 → 0.6 m/s`, auto-centers in narrow corridors/corners). You can drive in to `~0.85–0.9 m` and slide tangentially along walls; releasing the sticks smoothly glides back out to `1.2 m`.
- **`≤ 0.8 m` (`HARD_0.8M`):** Hard inward velocity stop (`v · n_out ≥ 0`), keeping open exit/climb axes free.
- **Landing:** Descent pauses softly at `~0.85 m` above the surface underneath; holding throttle down (`≥ 0.5 s`) over a flat patch unlocks a gentle `0.40 m/s` touchdown while keeping horizontal `1.2 m → 0.8 m` barriers active (or flip back to Position/Altitude anytime).

## Running on Radxa
1. Start Airy + GLIM SLAM (in `~/repos/airy_slam`):
   ```bash
   ./scripts/start_slam.sh
   ```
2. Start the PX4 EV bridge + `safe_pos` Offboard controller:
   ```bash
   cd radxa && docker compose up -d
   ```
3. Optional Foxglove live view: connect Foxglove Studio to `ws://<radxa-ip>:8765`, set Fixed Frame to `glim_odom`, and enable `/avoid/markers` and `/avoid/local_obstacles`.

## Rebuilding the Custom PX4 Firmware
```bash
git clone --depth 1 --branch v1.18.0 https://github.com/PX4/PX4-Autopilot.git
cd PX4-Autopilot
git apply /path/to/px4/px4_v1.18.0_corvon_743v1_50m_dtof_mtf01.patch
make corvon_743v1_default
```
