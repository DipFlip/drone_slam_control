#!/usr/bin/env python3
"""
Live 1.0m Sliding-Barrier Safe Position Mode (PX4 Offboard, Switch Pos 3).
- Feels like normal PX4 Position mode on Crossfire sticks (CH1=Thr, CH2=Yaw, CH3=Pitch, CH4=Roll).
- Runs a Control Barrier Function (CBF) tangential sliding projection in leveled BODY FRD:
    * > 2.0m: sticks pass through untouched
    * 1.0..2.0m: inward velocity capped smoothly, tangential velocity slides 100% cleanly along 1.0m shell
    * < 1.0m: gentle outward restoring push back to 1.0m
    * DJI-style landing: descent pauses ~0.85m above ground; holding throttle down >=0.5s over a flat patch
      unlocks slow 0.40 m/s touchdown while keeping 1.0m horizontal barriers active!
- Watchdog: stops sending setpoints immediately if Airy, GLIM, PX4, or RC is stale >0.4s
  so PX4's COM_OF_LOSS_T=0.5s drops safely back to Position mode.
"""
import json
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Point, TwistStamped, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Float32, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray


def quat_to_rot(x, y, z, w):
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def deadband(v, dz=0.08):
    if abs(v) < dz:
        return 0.0
    return math.copysign((abs(v) - dz) / (1.0 - dz), v)


# Verified Airy -> base_link (FLU) mount
_THETA = math.radians(6.22)
_CT, _ST = math.cos(_THETA), math.sin(_THETA)
R_BASE_AIRY = np.array([
    [0.0, -_CT, +_ST],
    [-1.0, 0.0,  0.0],
    [0.0, -_ST, -_CT],
], dtype=np.float64)
T_BASE_AIRY = np.array([0.20, -0.05, 0.0], dtype=np.float64)
R_AIRY_BASE = R_BASE_AIRY.T
T_AIRY_BASE = -R_AIRY_BASE @ T_BASE_AIRY

BIAS = 1 << 19
def pack_vox(v):
    return ((v[:, 0].astype(np.int64) + BIAS) << 40) | ((v[:, 1].astype(np.int64) + BIAS) << 20) | (v[:, 2].astype(np.int64) + BIAS)

def unpack_vox(keys, vox_sz):
    ix = ((keys >> 40) & 0xFFFFF) - BIAS
    iy = ((keys >> 20) & 0xFFFFF) - BIAS
    iz = (keys & 0xFFFFF) - BIAS
    return (np.column_stack([ix, iy, iz]).astype(np.float64) + 0.5) * vox_sz


class SafePosNode(Node):
    def __init__(self):
        super().__init__("safe_pos_node")

        # Tunable safety parameters
        self.vox_sz = 0.15
        self.persist_s = 5.0
        self.r_inflate = 1.20   # outer edge of rubber-band cushion (rest position)
        self.r_hard = 0.80      # hard inner safety wall (zero further inward speed)
        self.r_slow = 2.00      # smooth approach deceleration zone
        self.k_cbf = 1.60       # approach damping gain (1/s)
        self.k_spring = 1.50    # rubber-band spring gain (1/s): 0 @ 1.2m -> 0.6 m/s @ 0.8m
        self.max_xy = 2.0
        self.max_z_up = 1.0
        self.max_z_dn = 0.8
        self.max_yaw = math.radians(60.0)
        self.k_hold_xy = 1.0
        self.k_hold_z = 1.2
        self.stale_s = 0.45

        # Subscriptions
        self.create_subscription(PointCloud2, "/airy/points", self.on_points, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/slam/odom", self.on_slam, qos_profile_sensor_data)
        self.create_subscription(String, "/px4/ned_state", self.on_px4_ned, 30)
        self.create_subscription(Float32MultiArray, "/px4/rc", self.on_rc, 20)

        # Publishers
        self.pub_cmd = self.create_publisher(TwistStamped, "/safe_pos/ned_vel_cmd", 20)
        self.pub_status = self.create_publisher(String, "/avoid/status", 10)
        self.pub_dmin = self.create_publisher(Float32, "/avoid/d_min", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/avoid/markers", 10)
        self.pub_obs_pc = self.create_publisher(PointCloud2, "/avoid/local_obstacles", 10)

        # Live state
        self.t_slam = 0.0
        self.p_g_a = None
        self.R_g_a = None
        self.p_g_b = None
        self.R_g_lvl_bfrd = None  # columns = (Fwd, Right, Down) of leveled drone in glim_odom

        self.t_pts = 0.0
        self.local_keys = np.zeros(0, dtype=np.int64)
        self.local_ts = np.zeros(0, dtype=np.float64)

        self.t_px4 = 0.0
        self.px4 = None
        self.t_rc = 0.0
        self.sticks = (0.0, 0.0, 0.0, 0.0)  # (thr, yaw, pitch, roll)
        self.sticks_filt = [0.0, 0.0, 0.0, 0.0]

        # Hover anchor (in PX4 LOCAL_NED)
        self.p_hold_ned = None
        self.yaw_hold = 0.0
        self.in_offboard = False

        # DJI-style landing state
        self.down_hold_start = None
        self.landing_commit = False

        self.viz_tick = 0
        self.create_timer(0.05, self.control_loop)  # 20 Hz
        self.get_logger().info("SafePosNode started (1.0m CBF sliding barrier @ 20 Hz)")

    def on_slam(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
            return
        qn = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        if abs(qn - 1.0) > 0.1:
            return
        R_g_a = quat_to_rot(q.x/qn, q.y/qn, q.z/qn, q.w/qn)
        p_g_a = np.array([p.x, p.y, p.z], dtype=np.float64)
        R_g_flu = R_g_a @ R_AIRY_BASE
        p_g_b = p_g_a + R_g_a @ T_AIRY_BASE

        # Horizontal leveled body FRD axes in glim_odom (+Z_glim is UP!):
        fwd = R_g_flu[:, 0].copy()
        fwd[2] = 0.0
        fn = np.linalg.norm(fwd)
        if fn < 1e-4:
            return
        fwd /= fn
        down = np.array([0.0, 0.0, -1.0])
        right = np.cross(down, fwd)  # right-hand: fwd x right = down -> down x fwd = right!
        right /= np.linalg.norm(right)

        self.R_g_a = R_g_a
        self.p_g_a = p_g_a
        self.p_g_b = p_g_b
        self.R_g_lvl_bfrd = np.column_stack([fwd, right, down])
        self.t_slam = time.monotonic()

    def on_points(self, msg: PointCloud2):
        now = time.monotonic()
        if self.R_g_a is None or (now - self.t_slam) > 0.5:
            return
        pts = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, msg.point_step // 4)[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        r_raw = np.linalg.norm(pts, axis=1)
        pts = pts[(r_raw > 0.15) & (r_raw < 8.0)]
        if len(pts) == 0:
            self.t_pts = now
            return

        # Self-crop 10" quad body in base_link FLU
        p_flu = pts @ R_BASE_AIRY.T + T_BASE_AIRY
        not_self = ~((p_flu[:, 0] > -0.55) & (p_flu[:, 0] < 0.45) & (np.abs(p_flu[:, 1]) < 0.55) & (np.abs(p_flu[:, 2]) < 0.35))
        pts = pts[not_self]
        if len(pts) == 0:
            self.t_pts = now
            return

        p_glim = pts @ self.R_g_a.T + self.p_g_a
        # Keep only points within 5m of drone for ultra-fast real-time voxel map
        d2 = np.sum((p_glim - self.p_g_b)**2, axis=1)
        p_glim = p_glim[d2 < 25.0]
        if len(p_glim) > 0:
            lv = np.floor(p_glim / self.vox_sz).astype(np.int32)
            lk = pack_vox(lv)
            uk, uc = np.unique(lk, return_counts=True)
            uk = uk[uc >= 3]
            if len(uk) > 0:
                if len(self.local_keys) > 0:
                    keep = (now - self.local_ts) <= self.persist_s
                    self.local_keys = self.local_keys[keep]
                    self.local_ts = self.local_ts[keep]
                    old_mask = ~np.isin(self.local_keys, uk)
                    self.local_keys = np.concatenate([self.local_keys[old_mask], uk])
                    self.local_ts = np.concatenate([self.local_ts[old_mask], np.full(len(uk), now)])
                else:
                    self.local_keys = uk
                    self.local_ts = np.full(len(uk), now)
        self.t_pts = now

    def on_px4_ned(self, msg: String):
        try:
            self.px4 = json.loads(msg.data)
            self.t_px4 = time.monotonic()
        except Exception:
            pass

    def on_rc(self, msg: Float32MultiArray):
        if len(msg.data) < 4:
            return
        # Verified TYPR mapping: CH1=Thr, CH2=Yaw, CH3=Pitch, CH4=Roll (1000..1998, mid=1500, all +)
        thr = max(-1.0, min(1.0, (msg.data[0] - 1500.0) / 500.0))
        yaw = max(-1.0, min(1.0, (msg.data[1] - 1500.0) / 500.0))
        pit = max(-1.0, min(1.0, (msg.data[2] - 1500.0) / 500.0))
        rol = max(-1.0, min(1.0, (msg.data[3] - 1500.0) / 500.0))
        self.sticks = (deadband(thr, 0.08), deadband(yaw, 0.08), deadband(pit, 0.08), deadband(rol, 0.08))
        self.t_rc = time.monotonic()

    def control_loop(self):
        now = time.monotonic()
        # Watchdog: require fresh GLIM, Airy, PX4, and RC!
        if (now - self.t_slam > self.stale_s or now - self.t_pts > self.stale_s or
                now - self.t_px4 > self.stale_s or now - self.t_rc > self.stale_s or
                self.px4 is None or self.R_g_lvl_bfrd is None):
            return

        # Smooth RC sticks slightly
        alpha = 0.35
        for i in range(4):
            self.sticks_filt[i] = alpha * self.sticks[i] + (1.0 - alpha) * self.sticks_filt[i]
        thr, yaw_s, pit_s, rol_s = self.sticks_filt

        p_cur = np.array([self.px4["x"], self.px4["y"], self.px4["z"]], dtype=np.float64)
        yaw_px4 = float(self.px4["yaw"])
        armed = bool(self.px4["armed"])
        is_offboard = (int(self.px4["main_mode"]) == 6)

        # Track anchor whenever NOT in Offboard or disarmed (seamless entry!)
        if not is_offboard or not armed or self.p_hold_ned is None:
            self.p_hold_ned = p_cur.copy()
            self.yaw_hold = yaw_px4
            self.landing_commit = False
            self.down_hold_start = None
        self.in_offboard = is_offboard

        # 1. Compute desired velocity in leveled BODY FRD (X=Fwd, Y=Right, Z=Down)
        cy, sy = math.cos(yaw_px4), math.sin(yaw_px4)
        if abs(pit_s) > 0.01 or abs(rol_s) > 0.01:
            vx_des = pit_s * self.max_xy
            vy_des = rol_s * self.max_xy
            self.p_hold_ned[0] = p_cur[0]
            self.p_hold_ned[1] = p_cur[1]
        else:
            err_n = self.p_hold_ned[0] - p_cur[0]
            err_e = self.p_hold_ned[1] - p_cur[1]
            # Rotate NED error into leveled body FRD
            vx_des = max(-1.0, min(1.0, self.k_hold_xy * (cy * err_n + sy * err_e)))
            vy_des = max(-1.0, min(1.0, self.k_hold_xy * (-sy * err_n + cy * err_e)))

        if abs(thr) > 0.01:
            vz_des = -thr * (self.max_z_up if thr > 0 else self.max_z_dn)
            self.p_hold_ned[2] = p_cur[2]
        else:
            vz_des = max(-0.8, min(0.8, self.k_hold_z * (self.p_hold_ned[2] - p_cur[2])))

        if abs(yaw_s) > 0.01:
            yaw_rate = yaw_s * self.max_yaw
            self.yaw_hold = yaw_px4
        else:
            yaw_rate = max(-0.8, min(0.8, 1.5 * wrap_pi(self.yaw_hold - yaw_px4)))

        v_des_bfrd = np.array([vx_des, vy_des, vz_des], dtype=np.float64)
        v_safe_bfrd = v_des_bfrd.copy()

        # 2. Query local 3D obstacle map in leveled BODY FRD (100% immune to GLIM-vs-PX4 yaw offset!)
        d_min = 99.0
        nearest_bfrd = None
        d_below = 99.0
        flat_std = 99.0
        state = "CLEAR"
        obs_bfrd_all = None

        if len(self.local_keys) > 0:
            keep = (now - self.local_ts) <= self.persist_s
            self.local_keys = self.local_keys[keep]
            self.local_ts = self.local_ts[keep]

        if len(self.local_keys) > 0:
            v_glim = unpack_vox(self.local_keys, self.vox_sz)
            rel_g = v_glim - self.p_g_b
            # Rotate into leveled body FRD: p_bfrd = rel_g @ R_g_lvl_bfrd
            obs_bfrd = rel_g @ self.R_g_lvl_bfrd
            obs_bfrd_all = obs_bfrd

            # 2a. Check surface directly underneath (for DJI-style landing)
            r_xy = np.hypot(obs_bfrd[:, 0], obs_bfrd[:, 1])
            under = (r_xy < 0.50) & (obs_bfrd[:, 2] > 0.15) & (obs_bfrd[:, 2] < 3.0)
            if np.sum(under) >= 3:
                z_u = obs_bfrd[under, 2]
                d_below = float(np.percentile(z_u, 15))
                flat_std = float(np.std(z_u))

            # DJI-style hold-down landing commit
            if thr < -0.25 and d_below < 1.25 and flat_std < 0.14:
                if self.down_hold_start is None:
                    self.down_hold_start = now
                elif now - self.down_hold_start >= 0.50:
                    self.landing_commit = True
            elif thr > -0.10:
                self.down_hold_start = None
                self.landing_commit = False

            # Downward ground safety cap (unless landing committed!)
            if self.landing_commit:
                v_safe_bfrd[2] = min(v_safe_bfrd[2], 0.40)  # gentle 0.4 m/s touchdown
                state = "LANDING"
            elif d_below < 1.60:
                max_vd = max(0.0, 1.2 * (d_below - 0.85))
                if v_safe_bfrd[2] > max_vd:
                    v_safe_bfrd[2] = max_vd

            # 2b. Horizontal + overhead 1.0m CBF sliding barrier!
            # Exclude flat ground below (d_below - 0.30m) so ground never triggers horizontal push
            z_floor_cut = min(0.55, d_below - 0.30) if d_below < 5.0 else 0.55
            band = (obs_bfrd[:, 2] > -1.00) & (obs_bfrd[:, 2] < z_floor_cut)
            if np.any(band):
                b_pts = obs_bfrd[band]
                b_d = np.linalg.norm(b_pts, axis=1)
                imin = int(np.argmin(b_d))
                d_min = float(b_d[imin])
                nearest_bfrd = b_pts[imin]

                active = b_d < self.r_slow
                if np.any(active):
                    a_pts = b_pts[active]
                    a_d = b_d[active]
                    # Closest obstacle per 30-deg azimuth sector
                    az_bin = np.floor((np.arctan2(a_pts[:, 1], a_pts[:, 0]) + math.pi) / (math.pi / 6.0)).astype(np.int32)
                    rep_pts = []
                    for sb in np.unique(az_bin):
                        m_s = (az_bin == sb)
                        i_s = int(np.argmin(a_d[m_s]))
                        rep_pts.append((float(a_d[m_s][i_s]), a_pts[m_s][i_s]))
                    rep_pts.sort(key=lambda x: x[0])

                    # Layer 1: Vector-summed rubber-band spring (1.2m -> 0.8m) -> auto-centers in corridors!
                    spring_vec = np.zeros(3, dtype=np.float64)
                    for d_i, pt_i in rep_pts[:8]:
                        if d_i < self.r_inflate:
                            d_c = max(d_i, 0.15)
                            n_out = -pt_i / d_c
                            # Horizontal-dominant gentle spring (keep Z mostly untouched unless directly overhead)
                            n_h = n_out.copy()
                            if abs(pt_i[2]) < 0.50:
                                n_h[2] = 0.0
                                nh_norm = np.linalg.norm(n_h)
                                if nh_norm > 1e-4:
                                    n_h /= nh_norm
                            mag = min(0.60, self.k_spring * (self.r_inflate - d_i))
                            spring_vec += n_h * mag
                    sp_norm = float(np.linalg.norm(spring_vec))
                    if sp_norm > 0.65:
                        spring_vec *= (0.65 / sp_norm)

                    # Add rubber-band spring to desired velocity (lets pilot push into 0.85-0.9m, glides back to 1.2m on release!)
                    v_safe_bfrd += spring_vec

                    # Layer 2: Approach speed cap (2.0m -> 0.8m) + hard inward wall at 0.80m (never fights opposite walls)
                    for d_i, pt_i in rep_pts[:8]:
                        d_c = max(d_i, 0.15)
                        n_out = -pt_i / d_c
                        max_inward = max(0.0, self.k_cbf * (d_i - self.r_hard))
                        vn = float(np.dot(v_safe_bfrd, n_out))
                        if vn < -max_inward:
                            v_safe_bfrd += (-max_inward - vn) * n_out

                    v_safe_bfrd[0] = max(-self.max_xy, min(self.max_xy, v_safe_bfrd[0]))
                    v_safe_bfrd[1] = max(-self.max_xy, min(self.max_xy, v_safe_bfrd[1]))
                    v_safe_bfrd[2] = max(-self.max_z_up, min(self.max_z_dn, v_safe_bfrd[2]))
                    if state != "LANDING":
                        if d_min <= self.r_hard + 0.05:
                            state = "HARD_0.8M"
                        elif d_min < self.r_inflate:
                            state = "CUSHION_1.2M"
                        else:
                            state = "SLOW_BARRIER"

                    # While inside the 1.2m rubber band, let hold anchor glide smoothly with the drone so it never fights the spring!
                    if sp_norm > 0.03 and abs(pit_s) < 0.01 and abs(rol_s) < 0.01:
                        self.p_hold_ned[0] = p_cur[0]
                        self.p_hold_ned[1] = p_cur[1]

        # 3. Rotate safe leveled BODY FRD velocity -> PX4 LOCAL_NED using PX4's own yaw!
        vn_cmd = cy * v_safe_bfrd[0] - sy * v_safe_bfrd[1]
        ve_cmd = sy * v_safe_bfrd[0] + cy * v_safe_bfrd[1]
        vd_cmd = v_safe_bfrd[2]

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = "px4_ned"
        cmd.twist.linear.x = float(vn_cmd)
        cmd.twist.linear.y = float(ve_cmd)
        cmd.twist.linear.z = float(vd_cmd)
        cmd.twist.angular.z = float(yaw_rate)
        self.pub_cmd.publish(cmd)

        # 4. Publish live status + Foxglove 3D markers (10 Hz)
        self.viz_tick += 1
        if self.viz_tick % 2 == 0:
            self.pub_dmin.publish(Float32(data=float(min(d_min, 6.0))))
            st = String()
            st.data = json.dumps({
                "state": state,
                "in_offboard": is_offboard,
                "armed": armed,
                "d_min": round(min(d_min, 9.9), 2),
                "d_below": round(min(d_below, 9.9), 2),
                "v_des": [round(float(x), 2) for x in v_des_bfrd],
                "v_safe": [round(float(x), 2) for x in v_safe_bfrd],
                "voxels": int(len(self.local_keys)),
            })
            self.pub_status.publish(st)
            self.publish_foxglove(state, d_min, v_des_bfrd, v_safe_bfrd, nearest_bfrd, obs_bfrd_all)

    def publish_foxglove(self, state, d_min, v_des_bfrd, v_safe_bfrd, nearest_bfrd, obs_bfrd_all):
        stamp = self.get_clock().now().to_msg()
        # Publish markers in glim_odom frame ("map" in Foxglove!)
        p0 = self.p_g_b
        R = self.R_g_lvl_bfrd
        v_des_g = R @ v_des_bfrd
        v_safe_g = R @ v_safe_bfrd

        ma = MarkerArray()
        m_sph = Marker()
        m_sph.header.stamp = stamp; m_sph.header.frame_id = "glim_odom"
        m_sph.ns = "safety_bubble"; m_sph.id = 0; m_sph.type = Marker.SPHERE; m_sph.action = Marker.ADD
        m_sph.pose.position = Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2]))
        m_sph.pose.orientation.w = 1.0
        m_sph.scale = Vector3(x=2.0*self.r_inflate, y=2.0*self.r_inflate, z=1.5)
        m_sph.color = (ColorRGBA(r=1.0,g=0.15,b=0.15,a=0.28) if state in ("HARD_0.8M", "CUSHION_1.2M") else
                       ColorRGBA(r=1.0,g=0.75,b=0.0,a=0.20) if state=="SLOW_BARRIER" else
                       ColorRGBA(r=0.2,g=0.6,b=1.0,a=0.22) if state=="LANDING" else
                       ColorRGBA(r=0.1,g=0.9,b=0.2,a=0.14))
        ma.markers.append(m_sph)

        def arrow(mid, ns, vec, col):
            mk = Marker()
            mk.header.stamp = stamp; mk.header.frame_id = "glim_odom"
            mk.ns = ns; mk.id = mid; mk.type = Marker.ARROW; mk.action = Marker.ADD
            mk.scale = Vector3(x=0.06, y=0.12, z=0.15); mk.color = col
            pe = p0 + vec * 1.2
            mk.points = [Point(x=float(p0[0]),y=float(p0[1]),z=float(p0[2])),
                         Point(x=float(pe[0]),y=float(pe[1]),z=float(pe[2]))]
            return mk

        ma.markers.append(arrow(1, "v_stick", v_des_g, ColorRGBA(r=0.1, g=0.5, b=1.0, a=0.95)))
        col_s = ColorRGBA(r=1.0,g=0.35,b=0.0,a=0.95) if state != "CLEAR" else ColorRGBA(r=0.1,g=0.95,b=0.25,a=0.95)
        ma.markers.append(arrow(2, "v_safe", v_safe_g, col_s))

        m_ln = Marker()
        m_ln.header.stamp = stamp; m_ln.header.frame_id = "glim_odom"
        m_ln.ns = "nearest"; m_ln.id = 3; m_ln.type = Marker.LINE_LIST
        if nearest_bfrd is not None and d_min < 4.0:
            p_obs = p0 + R @ nearest_bfrd
            m_ln.action = Marker.ADD; m_ln.scale.x = 0.04
            m_ln.color = ColorRGBA(r=1.0,g=0.1,b=0.1,a=0.95) if d_min <= self.r_inflate+0.15 else ColorRGBA(r=1.0,g=0.8,b=0.0,a=0.85)
            m_ln.points = [Point(x=float(p0[0]),y=float(p0[1]),z=float(p0[2])),
                           Point(x=float(p_obs[0]),y=float(p_obs[1]),z=float(p_obs[2]))]
        else:
            m_ln.action = Marker.DELETE
        ma.markers.append(m_ln)

        m_txt = Marker()
        m_txt.header.stamp = stamp; m_txt.header.frame_id = "glim_odom"
        m_txt.ns = "hud"; m_txt.id = 4; m_txt.type = Marker.TEXT_VIEW_FACING; m_txt.action = Marker.ADD
        m_txt.pose.position = Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2] + 0.9))
        m_txt.pose.orientation.w = 1.0; m_txt.scale.z = 0.22
        m_txt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        d_s = f"{d_min:.2f}m" if d_min < 20 else ">5m"
        m_txt.text = f"{'OFFB' if self.in_offboard else 'SHDW'} | {state} | d={d_s}"
        ma.markers.append(m_txt)
        self.pub_markers.publish(ma)

        if obs_bfrd_all is not None and len(obs_bfrd_all) > 0:
            obs_g = obs_bfrd_all @ R.T + p0
            dists = np.linalg.norm(obs_bfrd_all, axis=1)
            intens = np.clip(4.0 - dists, 0.0, 4.0)
            arr = np.column_stack([obs_g, intens]).astype(np.float32)
            pc = PointCloud2()
            pc.header.stamp = stamp; pc.header.frame_id = "glim_odom"
            pc.height = 1; pc.width = len(arr)
            pc.fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            pc.is_bigendian = False; pc.point_step = 16; pc.row_step = 16 * len(arr); pc.is_dense = True
            pc.data = arr.tobytes()
            self.pub_obs_pc.publish(pc)


def main():
    rclpy.init()
    node = SafePosNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
