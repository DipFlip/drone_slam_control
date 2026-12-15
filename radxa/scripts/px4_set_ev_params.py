#!/usr/bin/env python3
"""Set Step 1 PX4 EKF2 EV + Crossfire 3-pos switch + Offboard failsafe params via MAVLink v2."""
import os, select, struct, sys, termios, time

def crc16_x25(data: bytes, crc_extra: int) -> int:
    crc = 0xFFFF
    for b in data + bytes([crc_extra]):
        tmp = b ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc

seq = 0
def pack_mav2(msgid: int, payload: bytes, crc_extra: int, sysid=255, compid=190) -> bytes:
    global seq
    # Trim trailing zero bytes per MAVLink v2 spec (keep at least 1 byte)
    p = payload.rstrip(b"\x00") or b"\x00"
    hdr = struct.pack("<BBBBBBBBB", len(p), 0, 0, seq & 0xFF, sysid, compid,
                      msgid & 0xFF, (msgid >> 8) & 0xFF, (msgid >> 16) & 0xFF)
    seq = (seq + 1) & 0xFF
    crc = crc16_x25(hdr + p, crc_extra)
    return b"\xfd" + hdr + p + struct.pack("<H", crc)

fd = os.open("/dev/ttyACM0", os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
attrs = termios.tcgetattr(fd)
attrs[4] = attrs[5] = termios.B115200
attrs[2] |= (termios.CLOCAL | termios.CREAD)
attrs[0] = attrs[1] = attrs[3] = 0
termios.tcsetattr(fd, termios.TCSANOW, attrs)

buf = bytearray()
def recv_msgs(timeout=0.5):
    res = []
    t_end = time.time() + timeout
    while time.time() < t_end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            buf.extend(os.read(fd, 4096))
        i = 0; n = len(buf)
        while i + 12 <= n:
            if buf[i] != 0xFD:
                i += 1; continue
            plen = buf[i+1]; incompat = buf[i+2]
            sig = 13 if (incompat & 1) else 0
            pkt_len = 10 + plen + 2 + sig
            if i + pkt_len > n: break
            msgid = buf[i+7] | (buf[i+8]<<8) | (buf[i+9]<<16)
            res.append((buf[i+5], buf[i+6], msgid, bytes(buf[i+10:i+10+plen])))
            i += pkt_len
        if i > 0: del buf[:i]
        if res: return res
    return res

# Wait for autopilot heartbeat
t0 = time.time(); ok_hb = False
while time.time() - t0 < 6.0:
    for s, c, mid, _ in recv_msgs(0.3):
        if s == 1 and c == 1 and mid == 0:
            ok_hb = True; break
    if ok_hb: break
if not ok_hb:
    print("NO_AUTOPILOT_HB"); sys.exit(1)
print("Autopilot HB OK")

# (name, val, is_int)
params = [
    ("COM_FLTMODE6",    1,     True),   # Altitude (was Stabilized=8)
    ("COM_FLTMODE4",    2,     True),   # Position (was Altitude=1)
    ("COM_FLTMODE1",    7,     True),   # Offboard (was Position=2)
    ("COM_OBL_RC_ACT",  0,     True),   # Offboard loss -> Position mode
    ("COM_OF_LOSS_T",   0.5,   False),  # 0.5s offboard loss timeout
    ("EKF2_EV_CTRL",    7,     True),   # Horiz pos + Vert pos + 3D vel (Compass keeps yaw!)
    ("EKF2_EV_DELAY",   50.0,  False),  # 50ms scan-end latency (requires reboot)
    ("EKF2_EV_NOISE_MD",0,     True),   # Use reported ODOMETRY variance (floored by params)
    ("EKF2_EVP_NOISE",  0.05,  False),  # 5cm pos noise floor
    ("EKF2_EVV_NOISE",  0.08,  False),  # 8cm/s vel noise floor
    ("EKF2_EV_POS_X",   0.0,   False),  # Bridge transforms airy -> base_link already
    ("EKF2_EV_POS_Y",   0.0,   False),
    ("EKF2_EV_POS_Z",   0.0,   False),
    ("EKF2_HGT_REF",    3,     True),   # Vision height ref (auto-falls back to Baro/GPS/Range if EV absent)
    ("EKF2_RNG_NOISE",  0.20,  False),  # Prevents dToF ledge jumps from fighting 5cm GLIM Z, still beats 3.5m baro when EV off
]

all_ok = True
for name, val, is_int in params:
    if is_int:
        fval = struct.unpack("<f", struct.pack("<i", int(val)))[0]
        ptype = 6  # MAV_PARAM_TYPE_INT32
    else:
        fval = float(val)
        ptype = 9  # MAV_PARAM_TYPE_REAL32
    name_b = name.encode("ascii").ljust(16, b"\x00")[:16]
    payload = struct.pack("<fBB16sB", fval, 1, 1, name_b, ptype)
    pkt = pack_mav2(23, payload, 168)

    confirmed = None
    for _ in range(3):
        os.write(fd, pkt)
        ts = time.time()
        while time.time() - ts < 1.5:
            for s, c, mid, p in recv_msgs(0.2):
                if s == 1 and c == 1 and mid == 22:  # PARAM_VALUE
                    p = p.ljust(25, b"\x00")
                    rv, _cnt, _idx, rid, rtype = struct.unpack("<fHH16sB", p[:25])
                    rname = rid.split(b"\x00", 1)[0].decode("ascii", "ignore")
                    if rname == name:
                        confirmed = struct.unpack("<i", struct.pack("<f", rv))[0] if is_int else rv
                        break
            if confirmed is not None:
                break
        if confirmed is not None:
            break
    ok = confirmed is not None and (confirmed == val if is_int else abs(confirmed - val) < 1e-3)
    if not ok: all_ok = False
    print(f"  {name:18s} = {confirmed} (target {val}) -> {'OK' if ok else 'FAIL'}")

# Save params to flash: MAV_CMD_PREFLIGHT_STORAGE (245), param1=1
save_payload = struct.pack("<fffffffHBBB", 1.0, 0, 0, 0, 0, 0, 0, 245, 1, 1, 0)
os.write(fd, pack_mav2(76, save_payload, 152))
ack = None
ts = time.time()
while time.time() - ts < 3.0:
    for s, c, mid, p in recv_msgs(0.2):
        if s == 1 and c == 1 and mid == 77:  # COMMAND_ACK
            p = p.ljust(3, b"\x00")
            cmd, res = struct.unpack("<HB", p[:3])
            if cmd == 245:
                ack = res; break
    if ack is not None: break
print("Save ACK:", ack)

# Reboot autopilot so EKF2_EV_DELAY & EKF2_HGT_REF take effect: MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN (246), param1=1
if all_ok and ack == 0:
    reb_payload = struct.pack("<fffffffHBBB", 1.0, 0, 0, 0, 0, 0, 0, 246, 1, 1, 0)
    os.write(fd, pack_mav2(76, reb_payload, 152))
    print("Sent reboot command (EKF2_EV_DELAY & EKF2_HGT_REF require reboot)")
os.close(fd)
if not all_ok or ack != 0:
    sys.exit(1)
