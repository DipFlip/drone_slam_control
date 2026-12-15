#!/usr/bin/env python3
"""Temporarily run EV bridge + NSH listener verification in the same serial session."""
import os, select, struct, sys, time
import rclpy
sys.path.insert(0, "/bin_dir")
import px4_ev_bridge as b

class Verifier(b.Px4EvBridge):
    def __init__(self):
        super().__init__()
        self.nsh_out = bytearray()

    def handle_px4_msg(self, msgid, p):
        if msgid == 126:  # SERIAL_CONTROL
            p = p.ljust(79, b"\x00")
            count = p[8]
            self.nsh_out.extend(p[9:9+count])
        else:
            super().handle_px4_msg(msgid, p)

    def run_nsh(self, cmd, wait=0.7):
        self.nsh_out.clear()
        data = (cmd + "\n").encode("ascii")[:70]
        # SERIAL_CONTROL (126, crc_extra=220): <IHBBB70s (baudrate, timeout, device=10 SHELL, flags=3 RESPOND|EXCLUSIVE, count, data)
        # Wait: verify exact MAVLink SERIAL_CONTROL format: baudrate(I), timeout(H), device(B), flags(B), count(B), data(70s)
        payload = struct.pack("<IHBBB70s", 0, 0, 10, 6, len(data), data.ljust(70, b"\x00"))
        self.send_mav2(126, payload, 220)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            rclpy.spin_once(self, timeout_sec=0.02)
        return self.nsh_out.decode("utf-8", errors="replace")

rclpy.init()
v = Verifier()
# Stream EV for 2.5s first so EKF2 settles cleanly
t0 = time.monotonic()
while time.monotonic() - t0 < 2.5:
    rclpy.spin_once(v, timeout_sec=0.02)
print(f"Streamed {v.ev_tx_count} EV ODOMETRY packets")

for cmd in [
    "listener vehicle_visual_odometry -n 1",
    "listener estimator_aid_src_ev_pos -n 1",
    "listener estimator_aid_src_ev_hgt -n 1",
    "listener estimator_aid_src_ev_vel -n 1",
    "listener estimator_status_flags -n 1",
    "listener health_report -n 1",
]:
    print(f"\n=== {cmd} ===")
    print(v.run_nsh(cmd, 0.8))

os.close(v.fd)
v.destroy_node()
rclpy.shutdown()
