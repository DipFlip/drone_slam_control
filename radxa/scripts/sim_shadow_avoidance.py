#!/usr/bin/env python3
"""
Shadow-mode 3D Obstacle Avoidance Simulator + GLIM vs PX4 Armed Analysis.
Reads recorded MCAP bag, runs 10Hz 3D local voxel map + APF/velocity-projection
safety filter, prints detailed report, and saves a visual plot PNG + JSON summary.
"""
import json, math, os, sys
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

bag_path = sys.argv[1]
out_prefix = sys.argv[2]

def quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def rot_to_euler(R):
    # ZYX (yaw, pitch, roll)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw

# Pass 1: Fast telemetry read using StorageFilter (skip /airy/points & /airy/imu)
reader = rosbag2_py.SequentialReader()
reader.open(
    rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
    rosbag2_py.ConverterOptions("", ""),
)
topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
msg_cls = {name: get_message(typ) for name, typ in topic_types.items()}
reader.set_filter(rosbag2_py.StorageFilter(topics=["/slam/odom", "/px4/odom", "/px4/range", "/px4/status", "/px4/rc"]))

slam_t, slam_p, slam_q = [], [], []
px4_t, px4_p, px4_v, px4_q = [], [], [], []
rng_t, rng_d = [], []
st_t, st_armed, st_mode = [], [], []

t0 = None
while reader.has_next():
    topic, data, t_ns = reader.read_next()
    t = t_ns * 1e-9
    if t0 is None: t0 = t
    tr = t - t0
    m = deserialize_message(data, msg_cls[topic])
    if topic == "/slam/odom":
        p = m.pose.pose.position; q = m.pose.pose.orientation
        slam_t.append(tr); slam_p.append((p.x, p.y, p.z)); slam_q.append((q.x, q.y, q.z, q.w))
    elif topic == "/px4/odom":
        p = m.pose.pose.position; q = m.pose.pose.orientation; v = m.twist.twist.linear
        px4_t.append(tr); px4_p.append((p.x, p.y, p.z)); px4_v.append((v.x, v.y, v.z)); px4_q.append((q.x, q.y, q.z, q.w))
    elif topic == "/px4/range":
        rng_t.append(tr); rng_d.append(m.range)
    elif topic == "/px4/status":
        d = json.loads(m.data)
        st_t.append(tr); st_armed.append(d.get("armed", False)); st_mode.append((d.get("main_mode", 0), d.get("sub_mode", 0)))

slam_t = np.array(slam_t); slam_p = np.array(slam_p); slam_q = np.array(slam_q)
px4_t = np.array(px4_t); px4_p = np.array(px4_p); px4_v = np.array(px4_v); px4_q = np.array(px4_q)
rng_t = np.array(rng_t); rng_d = np.array(rng_d)
st_t = np.array(st_t); st_armed = np.array(st_armed)

# Find exact ARMED window!
arm_idx = np.where(st_armed)[0]
t_arm0 = st_t[arm_idx[0]] if len(arm_idx) else 0.0
t_arm1 = st_t[arm_idx[-1]] + 1.0 if len(arm_idx) else rng_t[-1]
# Find airborne inside armed window (range > 0.35m)
in_arm_rng = (rng_t >= t_arm0) & (rng_t <= t_arm1) & (rng_d > 0.35)
t_fly0 = rng_t[in_arm_rng][0] if np.any(in_arm_rng) else t_arm0
t_fly1 = rng_t[in_arm_rng][-1] if np.any(in_arm_rng) else t_arm1

print(f"=== ARMED & FLYING TIMELINE ===")
print(f"Armed window : {t_arm0:.1f}s -> {t_arm1:.1f}s ({t_arm1-t_arm0:.1f}s)")
print(f"Flying window: {t_fly0:.1f}s -> {t_fly1:.1f}s ({t_fly1-t_fly0:.1f}s), max dToF height = {rng_d[in_arm_rng].max():.2f}m")
modes_air = set(st_mode[i] for i in arm_idx)
print(f"Modes while armed (main,sub): {modes_air}")

# GLIM vs PX4 strictly during FLYING window
ms = (slam_t >= t_fly0) & (slam_t <= t_fly1)
ts_f = slam_t[ms]
sp_f = slam_p[ms]
pp_f = np.column_stack([np.interp(ts_f, px4_t, px4_p[:, i]) for i in range(3)])
rd_f = np.interp(ts_f, rng_t, rng_d)

# 3D Procrustes alignment during flying window ONLY
sp_c = sp_f - sp_f.mean(axis=0)
pp_c = pp_f - pp_f.mean(axis=0)
U, S, Vt = np.linalg.svd(sp_c.T @ pp_c)
R_slam_to_enu = Vt.T @ U.T
if np.linalg.det(R_slam_to_enu) < 0:
    Vt[-1, :] *= -1
    R_slam_to_enu = Vt.T @ U.T
# Also compute scale factor to see if GLIM has any scale compression!
scale_opt = np.sum(S) / (np.sum(sp_c**2) + 1e-12)
sp_al = (sp_c @ R_slam_to_enu.T) + pp_f.mean(axis=0)
err = sp_al - pp_f
print(f"\n=== GLIM SLAM vs PX4 EKF2 (FLYING ONLY: {t_fly0:.1f}..{t_fly1:.1f}s) ===")
print(f"  PX4 span : X={np.ptp(pp_f[:,0]):.2f}m, Y={np.ptp(pp_f[:,1]):.2f}m, Z={np.ptp(pp_f[:,2]):.2f}m | path={np.sum(np.linalg.norm(np.diff(pp_f,axis=0),axis=1)):.1f}m")
print(f"  GLIM span: X={np.ptp(sp_al[:,0]):.2f}m, Y={np.ptp(sp_al[:,1]):.2f}m, Z={np.ptp(sp_al[:,2]):.2f}m | path={np.sum(np.linalg.norm(np.diff(sp_f,axis=0),axis=1)):.1f}m")
print(f"  Optimal scale (PX4/GLIM) = {scale_opt:.3f}")
print(f"  3D RMSE = {np.sqrt(np.mean(np.sum(err**2,axis=1))):.3f}m (XY={np.sqrt(np.mean(err[:,0]**2+err[:,1]**2)):.3f}m, Z={np.sqrt(np.mean(err[:,2]**2)):.3f}m)")
print(f"  GLIM Z vs dToF: corr={np.corrcoef(sp_al[:,2], rd_f)[0,1]:+.4f}, span ratio={np.ptp(sp_al[:,2])/np.ptp(rd_f):.3f}")
print(f"  PX4  Z vs dToF: corr={np.corrcoef(pp_f[:,2], rd_f)[0,1]:+.4f}, span ratio={np.ptp(pp_f[:,2])/np.ptp(rd_f):.3f}")

# Print 5-second breakdown of GLIM vs PX4 vs dToF height!
print("\n=== HEIGHT & POSITION TIMELINE (every 8s while flying) ===")
for t_w in np.arange(t_fly0, t_fly1, 8.0):
    i = np.argmin(np.abs(ts_f - t_w))
    print(f"  t={ts_f[i]:5.1f}s | dToF={rd_f[i]:4.2f}m | PX4=({pp_f[i,0]-pp_f[0,0]:+5.2f},{pp_f[i,1]-pp_f[0,1]:+5.2f},{pp_f[i,2]-pp_f[0,2]:+5.2f}) | GLIM_al=({sp_al[i,0]-sp_al[0,0]:+5.2f},{sp_al[i,1]-sp_al[0,1]:+5.2f},{sp_al[i,2]-sp_al[0,2]:+5.2f}) | err={np.linalg.norm(err[i]):4.2f}m")

# Pass 2: Shadow-Mode 3D Obstacle Avoidance over ALL /airy/points during flying window!
# Exact verified Airy -> base_link (FLU) transform:
#   +X_lidar = Right (-Y_flu)
#   -Y_lidar = Forward (+X_flu) tilted +6.22 deg UP
#   +Z_lidar = Down (-Z_flu) tilted +6.22 deg FORWARD
#   t_base_airy = (+0.20, -0.05, 0.00) m
theta = math.radians(6.22)
ct, st = math.cos(theta), math.sin(theta)
# Columns of R_flu_airy are (X_lidar, Y_lidar, Z_lidar) expressed in base_link FLU:
R_flu_airy = np.array([
    [0.0, -ct, +st],   # X_flu (Forward)
    [-1.0, 0.0, 0.0],  # Y_flu (Left)
    [0.0, -st, -ct],   # Z_flu (Up)
], dtype=np.float64)
t_flu_airy = np.array([0.20, -0.05, 0.0], dtype=np.float64)

reader2 = rosbag2_py.SequentialReader()
reader2.open(
    rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
    rosbag2_py.ConverterOptions("", ""),
)
reader2.set_filter(rosbag2_py.StorageFilter(topics=["/airy/points"]))

# Local 3D SLAM-anchored obstacle voxel map (0.20m voxels, 6.0s sliding memory) + instantaneous safety filter
VOX = 0.20
R_WARN = 2.50      # start gentle repulsive / slow down
R_STOP = 1.10      # full braking / strong push away
PERSIST_S = 6.0    # remember obstacles in local SLAM map for 6s even if out of FOV

vox_map = {}       # (ix, iy, iz) -> last_seen_t  (in aligned ENU-like world frame!)
global_obs_vox = set()  # for 2D/3D summary plot of all obstacles seen while airborne

events = []
timeline = []      # (t, x, y, z, d_min, obs_az_deg, obs_el_deg, vx, vy, vz, avx, avy, avz, state)

# Transform helper: slam pose -> aligned ENU world pose of base_link
# Using R_slam_to_enu for GLIM world -> ENU-aligned world; for body leveling use PX4 roll/pitch + yaw!
frame_idx = 0
while reader2.has_next():
    topic, data, t_ns = reader2.read_next()
    tr = t_ns * 1e-9 - t0
    if tr < t_fly0 + 0.5 or tr > t_fly1 - 0.5:
        continue
    frame_idx += 1
    m = deserialize_message(data, msg_cls[topic])
    pts = np.frombuffer(m.data, dtype=np.float32).reshape(-1, m.point_step // 4)[:, :3]
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    r_raw = np.linalg.norm(pts, axis=1)
    pts = pts[(r_raw > 0.15) & (r_raw < 12.0)]
    if len(pts) == 0:
        continue

    # 1. Transform Airy -> drone base_link (FLU)
    p_flu = pts @ R_flu_airy.T + t_flu_airy

    # 2. Self-crop 10" drone frame + props (box around center)
    not_self = ~((p_flu[:, 0] > -0.50) & (p_flu[:, 0] < 0.45) & (np.abs(p_flu[:, 1]) < 0.50) & (np.abs(p_flu[:, 2]) < 0.35))
    p_flu = p_flu[not_self]

    # 3. Level into horizontal drone frame (using PX4 roll/pitch) so ground plane is flat!
    pi = np.argmin(np.abs(px4_t - tr))
    R_enu_flu = quat_to_rot(px4_q[pi])
    roll, pitch, yaw = rot_to_euler(R_enu_flu)
    # Leveling rotation (removes roll & pitch, keeps heading = Forward X, Left Y, Up Z)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R_lvl = np.array([
        [cp,  sp*sr, sp*cr],
        [0.0, cr,    -sr],
        [-sp, cp*sr, cp*cr],
    ])
    p_lvl = p_flu @ R_lvl.T

    # 4. Ground filter using live 50m dToF height!
    h_agl = float(np.interp(tr, rng_t, rng_d))
    # Keep obstacle points at least 0.35m above ground (i.e. z_lvl > -h_agl + 0.35)
    # and within vertical safety band [-1.5m, +1.5m] relative to drone height!
    obs_mask = (p_lvl[:, 2] > (-h_agl + 0.35)) & (p_lvl[:, 2] > -1.5) & (p_lvl[:, 2] < 1.5)
    p_obs_lvl = p_lvl[obs_mask]

    # 5. Update sliding-window 3D local voxel map in world ENU frame (using PX4/GLIM fused pos)
    # Use GLIM aligned pos for smooth local SLAM persistence!
    si = np.argmin(np.abs(ts_f - tr))
    pos_w = sp_al[si]
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    if len(p_obs_lvl) > 0:
        p_obs_w = p_obs_lvl @ R_yaw.T + pos_w
        vidx = np.floor(p_obs_w / VOX).astype(np.int32)
        # Require >= 2 points in a voxel (instant outlier/noise rejection!)
        uniq, cnts = np.unique(vidx, axis=0, return_counts=True)
        for v, c in zip(uniq, cnts):
            if c >= 2:
                key = (int(v[0]), int(v[1]), int(v[2]))
                vox_map[key] = tr
                global_obs_vox.add(key)

    # Expire stale voxels (> PERSIST_S old) and query local obstacles within 4m
    expired = [k for k, tv in vox_map.items() if tr - tv > PERSIST_S]
    for k in expired:
        del vox_map[k]

    # Compute distance & repulsive avoidance vector in leveled body frame
    vx_b, vy_b, vz_b = px4_v[pi]
    d_min = 99.0
    obs_az = 0.0; obs_el = 0.0
    rep_lvl = np.zeros(3)
    n_close = 0
    if vox_map:
        v_pts = (np.array(list(vox_map.keys()), dtype=np.float64) + 0.5) * VOX
        rel_w = v_pts - pos_w
        # Rotate back to leveled body frame (X=Fwd, Y=Left, Z=Up)
        rel_lvl = rel_w @ R_yaw
        # Only obstacles within vertical clearance band [-0.8, +0.8]m of drone for collision check
        band = np.abs(rel_lvl[:, 2]) < 0.85
        rel_b = rel_lvl[band]
        if len(rel_b) > 0:
            dists = np.linalg.norm(rel_b, axis=1)
            imin = int(np.argmin(dists))
            d_min = float(dists[imin])
            nearest = rel_b[imin]
            obs_az = math.degrees(math.atan2(nearest[1], nearest[0]))  # 0=Fwd, +90=Left, -90=Right
            obs_el = math.degrees(math.atan2(nearest[2], math.hypot(nearest[0], nearest[1])))
            # Shadow-mode APF + velocity-barrier safety filter:
            close = dists < R_WARN
            n_close = int(np.sum(close))
            if n_close > 0:
                c_pts = rel_b[close]
                c_d = np.maximum(dists[close], 0.30)
                # Repulsive vector away from each occupied voxel within R_WARN
                weights = ((R_WARN - c_d) / (R_WARN - R_STOP)) ** 2
                dirs = -c_pts / c_d[:, None]
                rep_dir = np.sum(dirs * weights[:, None], axis=0)
                rn = np.linalg.norm(rep_dir)
                if rn > 1e-6:
                    rep_dir /= rn
                    # Scale repulsive speed smoothly from 0 at R_WARN to 1.5 m/s at R_STOP
                    mag = min(1.5, 1.5 * max(0.0, (R_WARN - d_min) / (R_WARN - R_STOP)))
                    rep_lvl = rep_dir * mag

    # Virtual modified velocity = pilot velocity clamped away from obstacle + repulsive slide
    v_pilot = np.array([vx_b, vy_b, vz_b])
    v_safe = v_pilot.copy()
    state = "CLEAR"
    if d_min < R_STOP:
        state = "HARD_BRAKE"
        # Cancel any velocity component toward nearest obstacle + push away
        u_away = rep_lvl / (np.linalg.norm(rep_lvl) + 1e-6)
        v_toward = -np.dot(v_safe, u_away)
        if v_toward > 0:
            v_safe += v_toward * u_away
        v_safe += rep_lvl
    elif d_min < R_WARN:
        state = "AVOID_SOFT"
        u_away = rep_lvl / (np.linalg.norm(rep_lvl) + 1e-6)
        v_toward = -np.dot(v_safe, u_away)
        alpha = (R_WARN - d_min) / (R_WARN - R_STOP)
        if v_toward > 0:
            v_safe += alpha * v_toward * u_away
        v_safe += 0.5 * rep_lvl

    timeline.append([tr, pos_w[0], pos_w[1], pos_w[2], h_agl, d_min, obs_az, obs_el,
                     vx_b, vy_b, vz_b, v_safe[0], v_safe[1], v_safe[2], state, n_close])

# Summarize obstacle avoidance detections!
tl_d = np.array([r[5] for r in timeline])
tl_t = np.array([r[0] for r in timeline])
states = [r[14] for r in timeline]
n_clear = sum(s == "CLEAR" for s in states)
n_soft = sum(s == "AVOID_SOFT" for s in states)
n_hard = sum(s == "HARD_BRAKE" for s in states)

print(f"\n=== 3. SHADOW-MODE 3D OBSTACLE AVOIDANCE SUMMARY ({len(timeline)} frames @ 10Hz) ===")
print(f"  Thresholds: WARN < {R_WARN:.1f}m | HARD_BRAKE < {R_STOP:.1f}m | Map voxels seen: {len(global_obs_vox)}")
print(f"  States: CLEAR={n_clear} ({100*n_clear/len(timeline):.1f}%), AVOID_SOFT={n_soft} ({100*n_soft/len(timeline):.1f}%), HARD_BRAKE={n_hard} ({100*n_hard/len(timeline):.1f}%)")
print(f"  Closest approach overall: {tl_d.min():.2f}m at t={tl_t[np.argmin(tl_d)]:.1f}s")

# Print contiguous encounter episodes (d_min < R_WARN)
print("\n=== OBSTACLE ENCOUNTER EPISODES (d_min < 2.5m) ===")
in_ep = False; ep = []
eps = []
for row in timeline:
    if row[5] < R_WARN:
        in_ep = True; ep.append(row)
    elif in_ep:
        if len(ep) >= 3: eps.append(ep)
        in_ep = False; ep = []
if in_ep and len(ep) >= 3: eps.append(ep)

def dir_name(az):
    if -35 <= az <= 35: return "FRONT"
    if 35 < az <= 135: return "LEFT"
    if -135 <= az < -35: return "RIGHT"
    return "REAR"

for idx, e in enumerate(eps):
    best = min(e, key=lambda r: r[5])
    t_a, t_b = e[0][0], e[-1][0]
    tr, x, y, z, h, dm, az, el, vx, vy, vz, svx, svy, svz, st, nc = best
    dvx, dvy, dvz = svx - vx, svy - vy, svz - vz
    print(f"  Ep {idx+1}: {t_a:5.1f}-{t_b:5.1f}s ({t_b-t_a:4.1f}s) | min={dm:.2f}m @ {dir_name(az):5s} (az={az:+4.0f}°, el={el:+3.0f}°, h={h:.2f}m) | {st:10s} | pilot_v=({vx:+.2f},{vy:+.2f}) -> safe_v=({svx:+.2f},{svy:+.2f}) [corr=({dvx:+.2f},{dvy:+.2f}) m/s]")

# Save compact JSON for plotting on Mac or Radxa!
np.savez_compressed(
    out_prefix + "_data.npz",
    timeline=np.array([r[:14] for r in timeline], dtype=np.float64),
    obs_vox=(np.array(list(global_obs_vox), dtype=np.float64) + 0.5) * VOX if global_obs_vox else np.zeros((0,3)),
    px4_path=pp_f,
    glim_path=sp_al,
    ts_f=ts_f,
    rd_f=rd_f,
)
print(f"\nSaved data to {out_prefix}_data.npz")
