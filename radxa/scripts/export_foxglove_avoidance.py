#!/usr/bin/env python3
"""
Fast, RAZOR-SHARP Foxglove 3D MCAP exporter using GLIM's OWN exact 6-DoF pose (glim_odom -> airy).
Zero PX4 yaw mixing, zero Procrustes distortion!
- Fixed frame: map (= glim_odom shifted so takeoff pad ground is (0, 0, 0) and leveled by exact ground normal)
- /tf: map -> base_link -> airy (100% rigid and consistent with GLIM!)
- /avoid/map_cloud: crisp 3D SLAM environment cloud (0.15m voxels, 2 Hz, colored by height)
- /avoid/local_obstacles: active local obstacles near drone (0.15m voxels, 10 Hz, colored by proximity)
- /avoid/markers: 1.0m safety bubble, 10" drone footprint, pilot velocity (blue),
                  1.0m sliding-barrier safe velocity (green/orange), nearest obstacle line & HUD
- /avoid/d_min, /avoid/v_pilot_spd, /avoid/v_safe_spd, /px4/range
"""
import json, math, os, shutil, sys, time
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message
from builtin_interfaces.msg import Time
from std_msgs.msg import Float32, ColorRGBA
from geometry_msgs.msg import Point, Vector3, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField, Range
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

in_bag = sys.argv[1]
out_bag = sys.argv[2]
if os.path.exists(out_bag):
    shutil.rmtree(out_bag)

def quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def rot_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s; x = (R[2,1]-R[1,2])/s; y = (R[0,2]-R[2,0])/s; z = (R[1,0]-R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        w = (R[2,1]-R[1,2])/s; x = 0.25 * s; y = (R[0,1]+R[1,0])/s; z = (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = 2.0 * math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        w = (R[0,2]-R[2,0])/s; x = (R[0,1]+R[1,0])/s; y = 0.25 * s; z = (R[1,2]+R[2,1])/s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        w = (R[1,0]-R[0,1])/s; x = (R[0,2]+R[2,0])/s; y = (R[1,2]+R[2,1])/s; z = 0.25 * s
    return (float(x), float(y), float(z), float(w))

def make_stamp(t_ns):
    s = Time()
    s.sec = int(t_ns // 1_000_000_000)
    s.nanosec = int(t_ns % 1_000_000_000)
    return s

def make_pc2(pts_xyzi, stamp, frame_id="map"):
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(pts_xyzi)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * len(pts_xyzi)
    msg.is_dense = True
    msg.data = np.asarray(pts_xyzi, dtype=np.float32).tobytes()
    return msg

t_wall0 = time.time()
# Pass 1: Read /slam/odom, /px4/range, /px4/status
reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=in_bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
tt = {t.name: t.type for t in reader.get_all_topics_and_types()}
cls = {k: get_message(v) for k, v in tt.items()}
reader.set_filter(rosbag2_py.StorageFilter(topics=["/slam/odom", "/px4/range", "/px4/status"]))

slam_t, slam_p, slam_q = [], [], []
rng_t, rng_d = [], []
st_t, st_armed = [], []
t0_ns = None
while reader.has_next():
    topic, data, t_ns = reader.read_next()
    if t0_ns is None: t0_ns = t_ns
    tr = (t_ns - t0_ns) * 1e-9
    m = deserialize_message(data, cls[topic])
    if topic == "/slam/odom":
        p = m.pose.pose.position; q = m.pose.pose.orientation
        slam_t.append(tr); slam_p.append((p.x, p.y, p.z)); slam_q.append((q.x, q.y, q.z, q.w))
    elif topic == "/px4/range":
        rng_t.append(tr); rng_d.append(m.range)
    elif topic == "/px4/status":
        d = json.loads(m.data)
        st_t.append(tr); st_armed.append(d.get("armed", False))

slam_t = np.array(slam_t); slam_p = np.array(slam_p); slam_q = np.array(slam_q)
rng_t = np.array(rng_t); rng_d = np.array(rng_d)
st_t = np.array(st_t); st_armed = np.array(st_armed)

arm_idx = np.where(st_armed)[0]
t_arm0, t_arm1 = st_t[arm_idx[0]], st_t[arm_idx[-1]] + 1.0
in_arm_rng = (rng_t >= t_arm0) & (rng_t <= t_arm1) & (rng_d > 0.35)
t_fly0, t_fly1 = rng_t[in_arm_rng][0], rng_t[in_arm_rng][-1]
t_win0, t_win1 = max(0.0, t_fly0 - 3.0), min(rng_t[-1], t_fly1 + 3.0)

# Rigidly shift GLIM world so takeoff pad ground = (0, 0, 0) (keep GLIM's exact gravity-aligned axes!)
# At t=42s earlier we verified ground plane normal in glim_odom is [0.0246, -0.0178, 0.9995] (1.7 deg!)
# Apply tiny 1.7 deg level correction so z=0 is dead-flat ground!
n_gnd = np.array([0.0246, -0.0178, 0.9995]); n_gnd /= np.linalg.norm(n_gnd)
z_axis = np.array([0.0, 0.0, 1.0])
v_cross = np.cross(n_gnd, z_axis)
s_c = np.linalg.norm(v_cross); c_c = np.dot(n_gnd, z_axis)
K = np.array([[0, -v_cross[2], v_cross[1]], [v_cross[2], 0, -v_cross[0]], [-v_cross[1], v_cross[0], 0]])
R_lvl_glim = np.eye(3) + K + (K @ K) * ((1.0 - c_c) / (s_c*s_c + 1e-12))

# Takeoff origin: Airy position at t_fly0 minus h_takeoff along Z
i_to = np.argmin(np.abs(slam_t - t_fly0))
p_to_glim = slam_p[i_to]
h_to = float(np.interp(t_fly0, rng_t, rng_d))
p_origin_map = R_lvl_glim @ p_to_glim
p_origin_map[2] -= h_to

# Exact verified rigid mount: Airy in base_link (FLU)
theta = math.radians(6.22); ct, st_ = math.cos(theta), math.sin(theta)
R_base_airy = np.array([[0.0, -ct, +st_], [-1.0, 0.0, 0.0], [0.0, -st_, -ct]], dtype=np.float64)
t_base_airy = np.array([0.20, -0.05, 0.0], dtype=np.float64)
q_base_airy = rot_to_quat(R_base_airy)
# Inverse: base_link in airy frame: R_airy_base = R_base_airy.T, t_airy_base = -R_base_airy.T @ t_base_airy
R_airy_base = R_base_airy.T
t_airy_base = -R_airy_base @ t_base_airy

# Precompute GLIM-derived base_link positions & smooth velocities (in map frame!)
base_p_all = np.zeros((len(slam_t), 3))
airy_R_all = np.zeros((len(slam_t), 3, 3))
airy_p_all = np.zeros((len(slam_t), 3))
for i in range(len(slam_t)):
    R_m_a = R_lvl_glim @ quat_to_rot(slam_q[i])
    p_m_a = R_lvl_glim @ slam_p[i] - p_origin_map
    airy_R_all[i] = R_m_a
    airy_p_all[i] = p_m_a
    base_p_all[i] = p_m_a + R_m_a @ t_airy_base

# Smooth central-difference velocity of base_link in map frame (0.3s window -> crisp & noise-free!)
base_v_all = np.zeros_like(base_p_all)
for i in range(len(slam_t)):
    i0 = max(0, i - 2); i1 = min(len(slam_t) - 1, i + 2)
    dt = max(slam_t[i1] - slam_t[i0], 1e-3)
    base_v_all[i] = (base_p_all[i1] - base_p_all[i0]) / dt

# Open output MCAP writer
writer = rosbag2_py.SequentialWriter()
writer.open(
    rosbag2_py.StorageOptions(uri=out_bag, storage_id="mcap", storage_preset_profile="zstd_fast"),
    rosbag2_py.ConverterOptions("", ""),
)
out_topics = [
    ("/tf", "tf2_msgs/msg/TFMessage"),
    ("/avoid/odom", "nav_msgs/msg/Odometry"),
    ("/avoid/map_cloud", "sensor_msgs/msg/PointCloud2"),
    ("/avoid/local_obstacles", "sensor_msgs/msg/PointCloud2"),
    ("/avoid/markers", "visualization_msgs/msg/MarkerArray"),
    ("/avoid/d_min", "std_msgs/msg/Float32"),
    ("/avoid/v_pilot_spd", "std_msgs/msg/Float32"),
    ("/avoid/v_safe_spd", "std_msgs/msg/Float32"),
    ("/px4/range", "sensor_msgs/msg/Range"),
]
for i, (tname, ttype) in enumerate(out_topics):
    writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=tname, type=ttype, serialization_format="cdr"))

reader2 = rosbag2_py.SequentialReader()
reader2.open(rosbag2_py.StorageOptions(uri=in_bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
reader2.set_filter(rosbag2_py.StorageFilter(topics=["/airy/points"]))

# Fast integer-packed voxel hash (3x 21-bit signed offsets -> int64) for instant vectorized NumPy!
BIAS = 1 << 19
def pack_vox(v):
    return ((v[:, 0].astype(np.int64) + BIAS) << 40) | ((v[:, 1].astype(np.int64) + BIAS) << 20) | (v[:, 2].astype(np.int64) + BIAS)
def unpack_vox(keys, vox_sz):
    ix = ((keys >> 40) & 0xFFFFF) - BIAS
    iy = ((keys >> 20) & 0xFFFFF) - BIAS
    iz = (keys & 0xFFFFF) - BIAS
    return (np.column_stack([ix, iy, iz]).astype(np.float64) + 0.5) * vox_sz

VOX_LOCAL = 0.15
VOX_MAP = 0.15
R_INFLATE = 1.00
R_SLOW = 2.00
PERSIST_S = 5.0

local_keys = np.zeros(0, dtype=np.int64)
local_ts = np.zeros(0, dtype=np.float64)
map_keys = np.zeros(0, dtype=np.int64)

frame_i = 0
d_mins = []; states_cnt = {"CLEAR": 0, "SLOW_BARRIER": 0, "SLIDE_1M": 0}
closest_info = (99.0, 0.0, 0.0)

while reader2.has_next():
    _, data, t_ns = reader2.read_next()
    tr = (t_ns - t0_ns) * 1e-9
    if tr < t_win0 or tr > t_win1:
        continue
    frame_i += 1
    stamp = make_stamp(t_ns)

    si = int(np.argmin(np.abs(slam_t - tr)))
    R_m_a = airy_R_all[si]
    p_m_a = airy_p_all[si]
    R_m_b = R_m_a @ R_airy_base
    p_m_b = base_p_all[si]
    v_pilot_m = base_v_all[si]
    q_m_b = rot_to_quat(R_m_b)

    # /tf: map -> base_link -> airy (100% rigid!)
    tf_msg = TFMessage()
    t1 = TransformStamped()
    t1.header.stamp = stamp; t1.header.frame_id = "map"; t1.child_frame_id = "base_link"
    t1.transform.translation.x, t1.transform.translation.y, t1.transform.translation.z = map(float, p_m_b)
    t1.transform.rotation.x, t1.transform.rotation.y, t1.transform.rotation.z, t1.transform.rotation.w = q_m_b
    t2 = TransformStamped()
    t2.header.stamp = stamp; t2.header.frame_id = "base_link"; t2.child_frame_id = "airy"
    t2.transform.translation.x, t2.transform.translation.y, t2.transform.translation.z = map(float, t_base_airy)
    t2.transform.rotation.x, t2.transform.rotation.y, t2.transform.rotation.z, t2.transform.rotation.w = q_base_airy
    tf_msg.transforms = [t1, t2]
    writer.write("/tf", serialize_message(tf_msg), t_ns)

    od = Odometry()
    od.header.stamp = stamp; od.header.frame_id = "map"; od.child_frame_id = "base_link"
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, p_m_b)
    od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z, od.pose.pose.orientation.w = q_m_b
    writer.write("/avoid/odom", serialize_message(od), t_ns)

    h_agl = float(np.interp(tr, rng_t, rng_d))
    rm = Range()
    rm.header.stamp = stamp; rm.header.frame_id = "base_link"
    rm.min_range = 0.05; rm.max_range = 50.0; rm.range = h_agl
    writer.write("/px4/range", serialize_message(rm), t_ns)

    # Transform Airy points DIRECTLY using GLIM's exact (p_m_a, R_m_a) -> RAZOR SHARP!
    m = deserialize_message(data, cls["/airy/points"])
    pts = np.frombuffer(m.data, dtype=np.float32).reshape(-1, m.point_step // 4)[:, :3]
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    r_raw = np.linalg.norm(pts, axis=1)
    pts = pts[(r_raw > 0.15) & (r_raw < 18.0)]

    # Self-crop in base_link frame BEFORE mapping
    p_flu = pts @ R_base_airy.T + t_base_airy
    not_self = ~((p_flu[:, 0] > -0.55) & (p_flu[:, 0] < 0.45) & (np.abs(p_flu[:, 1]) < 0.55) & (np.abs(p_flu[:, 2]) < 0.35))
    pts_clean = pts[not_self]
    p_map = pts_clean @ R_m_a.T + p_m_a

    # Fast vectorized full 3D background map (every 3rd frame for speed, 0.15m voxels)
    if frame_i % 3 == 1 and len(p_map) > 0:
        mv = np.floor(p_map / VOX_MAP).astype(np.int32)
        mk = pack_vox(mv)
        uk, uc = np.unique(mk, return_counts=True)
        uk = uk[uc >= 2]
        if len(uk) > 0:
            map_keys = np.union1d(map_keys, uk)

    # Fast vectorized local obstacle voxels (ground filtered at z_map > 0.35m, keep real obstacles & roofs!)
    obs_m = p_map[(p_map[:, 2] > 0.35) & (np.abs(p_map[:, 2] - p_m_b[2]) < 2.0)]
    if len(obs_m) > 0:
        lv = np.floor(obs_m / VOX_LOCAL).astype(np.int32)
        lk = pack_vox(lv)
        uk, uc = np.unique(lk, return_counts=True)
        uk = uk[uc >= 3]  # require >=3 hits per voxel (super clean, kills stray leaves/noise)
        if len(uk) > 0:
            # Merge with existing local_keys
            if len(local_keys) > 0:
                keep = (tr - local_ts) <= PERSIST_S
                local_keys = local_keys[keep]; local_ts = local_ts[keep]
                # Remove old entries that are updated now
                old_mask = ~np.isin(local_keys, uk)
                local_keys = np.concatenate([local_keys[old_mask], uk])
                local_ts = np.concatenate([local_ts[old_mask], np.full(len(uk), tr)])
            else:
                local_keys = uk
                local_ts = np.full(len(uk), tr)
    elif len(local_keys) > 0:
        keep = (tr - local_ts) <= PERSIST_S
        local_keys = local_keys[keep]; local_ts = local_ts[keep]

    # CBF 1.0m sliding-surface avoidance
    d_min = 99.0; nearest_pt = None
    v_safe_m = v_pilot_m.copy()
    state = "CLEAR"
    local_pts_xyzi = None

    if len(local_keys) > 0:
        v_pts = unpack_vox(local_keys, VOX_LOCAL)
        diff = p_m_b - v_pts
        dists = np.linalg.norm(diff, axis=1)
        near6 = dists < 7.0
        if np.any(near6):
            intens = np.clip(4.0 - dists[near6], 0.0, 4.0)
            local_pts_xyzi = np.column_stack([v_pts[near6], intens])

        band = np.abs(diff[:, 2]) < 0.85
        if np.any(band):
            b_pts = v_pts[band]; b_diff = diff[band]; b_d = dists[band]
            imin = int(np.argmin(b_d))
            d_min = float(b_d[imin])
            nearest_pt = b_pts[imin]
            if tr >= t_fly0 + 0.5 and tr <= t_fly1 - 0.5 and d_min < closest_info[0]:
                closest_info = (d_min, tr, p_m_b[2])
            active = b_d < R_SLOW
            if np.any(active):
                a_diff = b_diff[active]; a_d = b_d[active]
                order = np.argsort(a_d)[:25]
                k_cbf = 1.5
                for idx_o in order:
                    d_i = max(float(a_d[idx_o]), 0.10)
                    n_out = a_diff[idx_o] / d_i
                    min_vn = min(-k_cbf * (d_i - R_INFLATE), 1.2)
                    vn = float(np.dot(v_safe_m, n_out))
                    if vn < min_vn:
                        v_safe_m += (min_vn - vn) * n_out
                state = "SLIDE_1M" if d_min <= R_INFLATE + 0.15 else "SLOW_BARRIER"

    if tr >= t_fly0 + 0.5 and tr <= t_fly1 - 0.5:
        d_mins.append(d_min)
        states_cnt[state] += 1

    if local_pts_xyzi is not None:
        writer.write("/avoid/local_obstacles", serialize_message(make_pc2(local_pts_xyzi, stamp, "map")), t_ns)
    if frame_i % 5 == 1 and len(map_keys) > 0:
        mp = unpack_vox(map_keys, VOX_MAP)
        m_xyzi = np.column_stack([mp, mp[:, 2]])
        writer.write("/avoid/map_cloud", serialize_message(make_pc2(m_xyzi, stamp, "map")), t_ns)

    # Foxglove 3D Markers
    ma = MarkerArray()
    m_sph = Marker()
    m_sph.header.stamp = stamp; m_sph.header.frame_id = "map"
    m_sph.ns = "safety_bubble"; m_sph.id = 0; m_sph.type = Marker.SPHERE; m_sph.action = Marker.ADD
    m_sph.pose.position.x, m_sph.pose.position.y, m_sph.pose.position.z = map(float, p_m_b)
    m_sph.pose.orientation.w = 1.0
    m_sph.scale = Vector3(x=2.0*R_INFLATE, y=2.0*R_INFLATE, z=1.5)
    m_sph.color = (ColorRGBA(r=1.0,g=0.15,b=0.15,a=0.28) if state=="SLIDE_1M" else
                   ColorRGBA(r=1.0,g=0.75,b=0.0,a=0.20) if state=="SLOW_BARRIER" else
                   ColorRGBA(r=0.1,g=0.9,b=0.2,a=0.14))
    ma.markers.append(m_sph)

    m_dr = Marker()
    m_dr.header.stamp = stamp; m_dr.header.frame_id = "base_link"
    m_dr.ns = "drone"; m_dr.id = 1; m_dr.type = Marker.CYLINDER; m_dr.action = Marker.ADD
    m_dr.pose.orientation.w = 1.0
    m_dr.scale = Vector3(x=0.65, y=0.65, z=0.12)
    m_dr.color = ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.85)
    ma.markers.append(m_dr)

    def make_arrow(mid, ns, p0, vec, col):
        mk = Marker()
        mk.header.stamp = stamp; mk.header.frame_id = "map"
        mk.ns = ns; mk.id = mid; mk.type = Marker.ARROW; mk.action = Marker.ADD
        mk.scale = Vector3(x=0.06, y=0.12, z=0.15)
        mk.color = col
        p_end = p0 + vec * 1.5
        mk.points = [Point(x=float(p0[0]),y=float(p0[1]),z=float(p0[2])),
                     Point(x=float(p_end[0]),y=float(p_end[1]),z=float(p_end[2]))]
        return mk

    ma.markers.append(make_arrow(2, "v_pilot", p_m_b, v_pilot_m, ColorRGBA(r=0.1, g=0.5, b=1.0, a=0.95)))
    safe_col = ColorRGBA(r=1.0, g=0.35, b=0.0, a=0.95) if state != "CLEAR" else ColorRGBA(r=0.1, g=0.95, b=0.25, a=0.95)
    ma.markers.append(make_arrow(3, "v_safe", p_m_b, v_safe_m, safe_col))

    m_ln = Marker()
    m_ln.header.stamp = stamp; m_ln.header.frame_id = "map"
    m_ln.ns = "nearest"; m_ln.id = 4; m_ln.type = Marker.LINE_LIST
    if nearest_pt is not None and d_min < 4.0:
        m_ln.action = Marker.ADD; m_ln.scale.x = 0.04
        m_ln.color = ColorRGBA(r=1.0,g=0.1,b=0.1,a=0.95) if d_min < R_INFLATE + 0.15 else ColorRGBA(r=1.0,g=0.8,b=0.0,a=0.85)
        m_ln.points = [Point(x=float(p_m_b[0]),y=float(p_m_b[1]),z=float(p_m_b[2])),
                       Point(x=float(nearest_pt[0]),y=float(nearest_pt[1]),z=float(nearest_pt[2]))]
    else:
        m_ln.action = Marker.DELETE
    ma.markers.append(m_ln)

    m_txt = Marker()
    m_txt.header.stamp = stamp; m_txt.header.frame_id = "map"
    m_txt.ns = "hud"; m_txt.id = 5; m_txt.type = Marker.TEXT_VIEW_FACING; m_txt.action = Marker.ADD
    m_txt.pose.position = Point(x=float(p_m_b[0]), y=float(p_m_b[1]), z=float(p_m_b[2] + 1.0))
    m_txt.pose.orientation.w = 1.0; m_txt.scale.z = 0.25
    m_txt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
    d_lbl = f"{d_min:.2f}m" if d_min < 50 else ">6m"
    m_txt.text = f"{state} | d={d_lbl} | h={p_m_b[2]:.1f}m"
    ma.markers.append(m_txt)

    writer.write("/avoid/markers", serialize_message(ma), t_ns)
    writer.write("/avoid/d_min", serialize_message(Float32(data=float(min(d_min, 6.0)))), t_ns)
    writer.write("/avoid/v_pilot_spd", serialize_message(Float32(data=float(np.linalg.norm(v_pilot_m[:2])))), t_ns)
    writer.write("/avoid/v_safe_spd", serialize_message(Float32(data=float(np.linalg.norm(v_safe_m[:2])))), t_ns)

del writer
print(f"DONE in {time.time()-t_wall0:.1f}s! Exported {frame_i} frames, map_voxels={len(map_keys)}")
print(f"TRUE GLIM-ALIGNED CLEARANCE (flying): states={states_cnt}")
print(f"Closest approach: d_min={closest_info[0]:.2f}m at t={closest_info[1]:.1f}s (h={closest_info[2]:.2f}m)")
