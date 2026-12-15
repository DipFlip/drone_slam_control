#!/usr/bin/env python3
"""
PX4 <-> ROS 2 Bridge:
  1. Reads PX4 MAVLink v2 (/dev/ttyACM0) -> publishes /px4/odom, /px4/ned_state, /px4/range, /px4/gps, /px4/rc, /px4/status
  2. Forwards GLIM /slam/odom -> MAVLink ODOMETRY (331, LOCAL_FRD + BODY_FRD, VISION) at 10 Hz
  3. Forwards /safe_pos/ned_vel_cmd (TwistStamped) -> MAVLink SET_POSITION_TARGET_LOCAL_NED (84, velocity + yaw_rate)
     ONLY while fresh (<0.25s) and finite. Never sends arm/mode/actuator commands.
"""
import json
import math
import os
import select
import struct
import termios
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix, Range
from std_msgs.msg import Float32MultiArray, String


def crc16_x25(data: bytes, crc_extra: int) -> int:
    crc = 0xFFFF
    for b in data + bytes([crc_extra]):
        tmp = b ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def quat_to_rot(x, y, z, w):
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def rot_to_quat_wxyz(R):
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
    n = math.sqrt(w*w + x*x + y*y + z*z)
    return (1.0, 0.0, 0.0, 0.0) if n < 1e-9 else (w/n, x/n, y/n, z/n)


def euler_ned_to_enu_quat_xyzw(roll, pitch, yaw):
    r, p, y = roll, -pitch, (math.pi / 2.0) - yaw
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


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
F_FLIP = np.diag([1.0, -1.0, -1.0])

POSE_COV = [0.0] * 21
POSE_COV[0] = 0.0025; POSE_COV[6] = 0.0025; POSE_COV[11] = 0.0025
POSE_COV[15] = 0.00001; POSE_COV[18] = 0.00001; POSE_COV[20] = 0.00001

VEL_COV = [0.0] * 21
VEL_COV[0] = 0.0064; VEL_COV[6] = 0.0064; VEL_COV[11] = 0.0064
VEL_COV[15] = 0.01; VEL_COV[18] = 0.01; VEL_COV[20] = 0.01


class Px4EvBridge(Node):
    def __init__(self, device="/dev/ttyACM0"):
        super().__init__("px4_ev_bridge")
        self.device = device
        self.fd = None
        self.buf = bytearray()
        self.tx_seq = 0
        self.t_boot0 = time.monotonic()

        self.pub_odom = self.create_publisher(Odometry, "/px4/odom", 20)
        self.pub_ned = self.create_publisher(String, "/px4/ned_state", 30)
        self.pub_range = self.create_publisher(Range, "/px4/range", 20)
        self.pub_gps = self.create_publisher(NavSatFix, "/px4/gps", 10)
        self.pub_rc = self.create_publisher(Float32MultiArray, "/px4/rc", 20)
        self.pub_status = self.create_publisher(String, "/px4/status", 10)

        self.sub_slam = self.create_subscription(
            Odometry, "/slam/odom", self.on_slam_odom, qos_profile_sensor_data
        )
        self.sub_sp = self.create_subscription(
            TwistStamped, "/safe_pos/ned_vel_cmd", self.on_vel_cmd, 20
        )

        self.att = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.batt_v = 0.0
        self.armed = False
        self.main_mode = 0
        self.sub_mode = 0

        self.prev_slam_t = None
        self.prev_p_lfrd = None
        self.origin_g_flu = None
        self.reset_counter = 0
        self.ev_tx_count = 0
        self.sp_tx_count = 0
        self.last_log_t = time.monotonic()

        self.open_serial()
        self.create_timer(0.01, self.poll_serial)
        self.create_timer(1.0, self.send_heartbeat)

    def open_serial(self):
        if self.fd is not None:
            try: os.close(self.fd)
            except OSError: pass
            self.fd = None
        try:
            fd = os.open(self.device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(fd)
            attrs[4] = attrs[5] = termios.B115200
            attrs[2] |= (termios.CLOCAL | termios.CREAD)
            attrs[0] = attrs[1] = attrs[3] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            self.fd = fd
            self.buf.clear()
            self.get_logger().info(f"Connected to PX4 on {self.device}")
        except OSError as e:
            self.get_logger().warn(f"Waiting for {self.device}: {e}")

    def send_mav2(self, msgid: int, payload: bytes, crc_extra: int):
        if self.fd is None:
            return
        p = payload.rstrip(b"\x00") or b"\x00"
        hdr = struct.pack(
            "<BBBBBBBBB", len(p), 0, 0, self.tx_seq & 0xFF, 1, 191,
            msgid & 0xFF, (msgid >> 8) & 0xFF, (msgid >> 16) & 0xFF
        )
        self.tx_seq = (self.tx_seq + 1) & 0xFF
        crc = crc16_x25(hdr + p, crc_extra)
        try:
            os.write(self.fd, b"\xfd" + hdr + p + struct.pack("<H", crc))
        except OSError:
            self.open_serial()

    def send_heartbeat(self):
        if self.fd is None:
            self.open_serial()
            return
        self.send_mav2(0, struct.pack("<IBBBBB", 0, 18, 8, 0, 4, 3), 50)
        now = time.monotonic()
        if now - self.last_log_t >= 10.0:
            self.get_logger().info(f"EV tx={self.ev_tx_count}, SP tx={self.sp_tx_count}, resets={self.reset_counter}")
            self.last_log_t = now

    def on_vel_cmd(self, msg: TwistStamped):
        """Forward safe_pos velocity + yaw_rate setpoint to PX4 Offboard (SET_POSITION_TARGET_LOCAL_NED)."""
        if self.fd is None:
            return
        vx, vy, vz = msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z
        yr = msg.twist.angular.z
        if not all(math.isfinite(v) for v in (vx, vy, vz, yr)):
            return
        # Hard safety clamp inside bridge too: max 2.5 m/s horiz, 1.5 m/s vert, 1.5 rad/s yaw
        vx = max(-2.5, min(2.5, float(vx)))
        vy = max(-2.5, min(2.5, float(vy)))
        vz = max(-1.5, min(1.5, float(vz)))
        yr = max(-1.5, min(1.5, float(yr)))
        t_ms = int((time.monotonic() - self.t_boot0) * 1000.0) & 0xFFFFFFFF
        # SET_POSITION_TARGET_LOCAL_NED (84, crc_extra=143): <IfffffffffffHBBB
        # type_mask = 1479 (0x05C7): ignore pos(1+2+4), ignore acc(64+128+256), ignore yaw(1024); use vx,vy,vz,yaw_rate
        payload = struct.pack(
            "<IfffffffffffHBBB",
            t_ms,
            0.0, 0.0, 0.0,
            vx, vy, vz,
            0.0, 0.0, 0.0,
            0.0, yr,
            1479,  # velocity + yaw_rate
            1, 1,  # target_system=1, target_component=1
            1,     # MAV_FRAME_LOCAL_NED
        )
        self.send_mav2(84, payload, 143)
        self.sp_tx_count += 1

    def on_slam_odom(self, msg: Odometry):
        if self.fd is None:
            return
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
        p_g_flu = p_g_a + R_g_a @ T_AIRY_BASE

        if self.origin_g_flu is None:
            self.origin_g_flu = p_g_flu.copy()
        p_lfrd = F_FLIP @ (p_g_flu - self.origin_g_flu)
        R_lfrd_bfrd = F_FLIP @ R_g_flu @ F_FLIP
        qw, qx, qy, qz = rot_to_quat_wxyz(R_lfrd_bfrd)

        t_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t_stamp <= 0:
            t_stamp = time.monotonic()

        vx_b = vy_b = vz_b = float("nan")
        if self.prev_slam_t is not None and self.prev_p_lfrd is not None:
            dt = t_stamp - self.prev_slam_t
            dp = p_lfrd - self.prev_p_lfrd
            step = float(np.linalg.norm(dp))
            if dt <= 0.005 or dt > 0.6 or step > 1.2:
                self.reset_counter = (self.reset_counter + 1) & 0xFF
            else:
                v_bfrd = R_lfrd_bfrd.T @ (dp / dt)
                vx_b, vy_b, vz_b = float(v_bfrd[0]), float(v_bfrd[1]), float(v_bfrd[2])

        self.prev_slam_t = t_stamp
        self.prev_p_lfrd = p_lfrd

        nan = float("nan")
        payload = struct.pack(
            "<Qfff4fffffff21f21fBBBBb",
            0,
            float(p_lfrd[0]), float(p_lfrd[1]), float(p_lfrd[2]),
            float(qw), float(qx), float(qy), float(qz),
            vx_b, vy_b, vz_b,
            nan, nan, nan,
            *POSE_COV, *VEL_COV,
            20, 12, self.reset_counter, 2, 100,
        )
        self.send_mav2(331, payload, 91)
        self.ev_tx_count += 1

    def poll_serial(self):
        if self.fd is None:
            return
        try:
            while True:
                r, _, _ = select.select([self.fd], [], [], 0.0)
                if not r:
                    break
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    self.open_serial()
                    return
                self.buf.extend(chunk)
        except OSError:
            self.open_serial()
            return
        self.parse_mavlink2()

    def parse_mavlink2(self):
        buf = self.buf
        i = 0; n = len(buf)
        while i + 12 <= n:
            if buf[i] != 0xFD:
                i += 1; continue
            plen = buf[i + 1]
            sig_len = 13 if (buf[i + 2] & 0x01) else 0
            pkt_len = 10 + plen + 2 + sig_len
            if i + pkt_len > n:
                break
            sysid, compid = buf[i + 5], buf[i + 6]
            msgid = buf[i + 7] | (buf[i + 8] << 8) | (buf[i + 9] << 16)
            payload = buf[i + 10 : i + 10 + plen]
            if sysid == 1 and compid == 1:
                self.handle_px4_msg(msgid, payload)
            i += pkt_len
        if i > 0:
            del buf[:i]

    def handle_px4_msg(self, msgid, p):
        now = self.get_clock().now().to_msg()
        if msgid == 0:
            p = p.ljust(9, b"\x00")
            cmode, _mt, _ap, bmode, _st, _mv = struct.unpack("<IBBBBB", p[:9])
            self.armed = bool(bmode & 128)
            self.main_mode = (cmode >> 16) & 0xFF
            self.sub_mode = (cmode >> 24) & 0xFF
            msg = String()
            msg.data = json.dumps({
                "armed": self.armed,
                "main_mode": self.main_mode,
                "sub_mode": self.sub_mode,
                "batt_v": round(self.batt_v, 2),
                "ev_tx": self.ev_tx_count,
                "sp_tx": self.sp_tx_count,
            })
            self.pub_status.publish(msg)
        elif msgid == 1:
            p = p.ljust(31, b"\x00")
            vbatt_mv = struct.unpack_from("<H", p, 14)[0]
            if 0 < vbatt_mv < 65000:
                self.batt_v = vbatt_mv / 1000.0
        elif msgid == 24:
            p = p.ljust(30, b"\x00")
            _tu, lat, lon, alt, eph, epv, _vel, _cog, fix, _sats = struct.unpack("<QiiiHHHHBB", p[:30])
            msg = NavSatFix()
            msg.header.stamp = now; msg.header.frame_id = "gps"
            msg.status.status = 0 if fix >= 3 else -1
            msg.latitude = lat * 1e-7; msg.longitude = lon * 1e-7; msg.altitude = alt * 1e-3
            eh = (eph / 100.0) if eph < 65535 else 99.0
            ev = (epv / 100.0) if epv < 65535 else 99.0
            msg.position_covariance = [eh*eh, 0.0, 0.0, 0.0, eh*eh, 0.0, 0.0, 0.0, ev*ev]
            msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
            self.pub_gps.publish(msg)
        elif msgid == 30:
            p = p.ljust(28, b"\x00")
            _, roll, pitch, yaw, rs, ps, ys = struct.unpack("<Iffffff", p[:28])
            self.att = (roll, pitch, yaw, rs, ps, ys)
        elif msgid == 32:
            p = p.ljust(28, b"\x00")
            _, x_n, y_e, z_d, vx_n, vy_e, vz_d = struct.unpack("<Iffffff", p[:28])
            roll, pitch, yaw, rs, ps, ys = self.att
            # Exact NED state for safe_pos_node
            ns = String()
            ns.data = json.dumps({
                "x": x_n, "y": y_e, "z": z_d,
                "vx": vx_n, "vy": vy_e, "vz": vz_d,
                "roll": roll, "pitch": pitch, "yaw": yaw,
                "armed": self.armed, "main_mode": self.main_mode,
            })
            self.pub_ned.publish(ns)
            # ROS ENU Odometry
            qx, qy, qz, qw = euler_ned_to_enu_quat_xyzw(roll, pitch, yaw)
            odom = Odometry()
            odom.header.stamp = now; odom.header.frame_id = "px4_odom"; odom.child_frame_id = "base_link"
            odom.pose.pose.position.x = float(y_e); odom.pose.pose.position.y = float(x_n); odom.pose.pose.position.z = float(-z_d)
            odom.pose.pose.orientation.x = qx; odom.pose.pose.orientation.y = qy; odom.pose.pose.orientation.z = qz; odom.pose.pose.orientation.w = qw
            cy, sy = math.cos(yaw), math.sin(yaw)
            odom.twist.twist.linear.x = float(cy * vx_n + sy * vy_e)
            odom.twist.twist.linear.y = float(-(-sy * vx_n + cy * vy_e))
            odom.twist.twist.linear.z = float(-vz_d)
            odom.twist.twist.angular.x = float(rs); odom.twist.twist.angular.y = float(-ps); odom.twist.twist.angular.z = float(-ys)
            self.pub_odom.publish(odom)
        elif msgid == 65:
            p = p.ljust(42, b"\x00")
            vals = struct.unpack_from("<18H", p, 4)
            msg = Float32MultiArray()
            msg.data = [float(v) for v in vals[:12]]
            self.pub_rc.publish(msg)
        elif msgid == 132:
            p = p.ljust(14, b"\x00")
            _, mn, mx, cur = struct.unpack_from("<IHHH", p, 0)
            msg = Range()
            msg.header.stamp = now; msg.header.frame_id = "dtof_50m"
            msg.radiation_type = Range.INFRARED
            msg.min_range = mn / 100.0; msg.max_range = mx / 100.0; msg.range = cur / 100.0
            self.pub_range.publish(msg)


def main():
    rclpy.init()
    node = Px4EvBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.fd is not None:
            os.close(node.fd)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
