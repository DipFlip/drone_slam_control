#!/usr/bin/env python3
"""Pull latest .ulg from PX4 /fs/microsd/log over /dev/ttyACM0 via MAVLink v2 FTP."""
import os, select, struct, sys, termios, time

def crc16_x25(data, crc_extra):
    crc = 0xFFFF
    for b in data + bytes([crc_extra]):
        tmp = b ^ (crc & 0xFF); tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc

mseq = 0
def pack_mav2(msgid, payload, crc_extra):
    global mseq
    p = payload.rstrip(b"\x00") or b"\x00"
    hdr = struct.pack("<BBBBBBBBB", len(p), 0, 0, mseq & 0xFF, 255, 190, msgid & 0xFF, (msgid>>8)&0xFF, (msgid>>16)&0xFF)
    mseq = (mseq + 1) & 0xFF
    return b"\xfd" + hdr + p + struct.pack("<H", crc16_x25(hdr + p, crc_extra))

fd = os.open("/dev/ttyACM0", os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
attrs = termios.tcgetattr(fd); attrs[4] = attrs[5] = termios.B115200
attrs[2] |= (termios.CLOCAL | termios.CREAD); attrs[0] = attrs[1] = attrs[3] = 0
termios.tcsetattr(fd, termios.TCSANOW, attrs)

buf = bytearray()
def recv_ftp_all(timeout=0.05):
    res = []; t_end = time.time() + timeout
    while time.time() < t_end:
        r, _, _ = select.select([fd], [], [], 0.02)
        if r: buf.extend(os.read(fd, 8192))
        i = 0; n = len(buf)
        while i + 12 <= n:
            if buf[i] != 0xFD: i += 1; continue
            plen = buf[i+1]; sig = 13 if (buf[i+2] & 1) else 0
            pkt_len = 10 + plen + 2 + sig
            if i + pkt_len > n: break
            mid = buf[i+7] | (buf[i+8]<<8) | (buf[i+9]<<16)
            if mid == 110 and buf[i+5] == 1 and buf[i+6] == 1:  # FILE_TRANSFER_PROTOCOL
                p = bytes(buf[i+10:i+10+plen]).ljust(254, b"\x00")
                res.append(p[3:254])
            i += pkt_len
        if i > 0: del buf[:i]
        if res: return res
    return res

fseq = 0
# FILE_TRANSFER_PROTOCOL (110, crc_extra=84): target_network(B), target_system(B), target_component(B), payload(251B)
def ftp_send(opcode, session=0, offset=0, data=b"", size=None):
    global fseq
    fseq = (fseq + 1) & 0xFFFF
    sz = len(data) if size is None else size
    fp = struct.pack("<HBBBBBBI", fseq, session, opcode, sz, 0, 0, 0, offset) + data
    fp = fp.ljust(251, b"\x00")
    os.write(fd, pack_mav2(110, bytes([0, 1, 1]) + fp, 84))
    return fseq

def ftp_req(opcode, session=0, offset=0, data=b"", size=None):
    s = ftp_send(opcode, session, offset, data, size)
    exp = (s + 1) & 0xFFFF
    t_end = time.time() + 2.0
    while time.time() < t_end:
        for raw in recv_ftp_all(0.1):
            rseq, rses, rop, rsz, rreqop, rburst, rpad, roff = struct.unpack("<HBBBBBBI", raw[:12])
            if rseq == exp:
                return rop, rses, roff, raw[12:12+rsz]
    return None, None, None, None

def list_dir(path):
    out = []; off = 0
    while True:
        rop, _, _, rdata = ftp_req(3, offset=off, data=path.encode())
        if rop != 128: break
        parts = [p.decode("utf-8", "replace") for p in rdata.split(b"\x00") if p]
        if not parts: break
        out.extend(parts); off += len(parts)
    return out

ftp_req(2)
dirs = sorted([d[1:] for d in list_dir("/fs/microsd/log") if d.startswith("D") and d[1:] not in (".", "..")])
latest_dir = dirs[-1]
files = []
for e in list_dir(f"/fs/microsd/log/{latest_dir}"):
    if e.startswith("F"):
        n, s = e[1:].split("\t")
        files.append((n, int(s)))
files.sort()
print(f"Latest dir {latest_dir}, newest 5:", [(n, round(s/1024,1)) for n,s in files[-5:]])
# Pick newest > 200 KB
cands = [(n, s) for n, s in files if s > 200000]
name, sz = cands[-1]
remote = f"/fs/microsd/log/{latest_dir}/{name}"
rop, ses, _, rdata = ftp_req(4, data=remote.encode())
file_size = struct.unpack("<I", rdata[:4])[0]
fbuf = bytearray(file_size); got = bytearray(file_size)
t0 = time.time(); off = 0
while off < file_size:
    ftp_send(15, session=ses, offset=off, size=239)
    bt0 = time.time()
    while time.time() - bt0 < 0.8:
        msgs = recv_ftp_all(0.15)
        if not msgs: continue
        done = False
        for raw in msgs:
            rseq, rses, rop, rsz, rreqop, rburst, rpad, roff = struct.unpack("<HBBBBBBI", raw[:12])
            if rop == 128 and rsz > 0 and roff < file_size:
                end = min(file_size, roff + rsz)
                fbuf[roff:end] = raw[12:12+(end-roff)]
                got[roff:end] = b"\x01" * (end - roff)
                bt0 = time.time()
                if rburst == 1: done = True
            elif rop == 129:
                done = True
        if done: break
    try: off = got.index(0, off)
    except ValueError: break
ftp_req(1, session=ses)
os.close(fd)
out_path = f"/home/emil/recordings/{latest_dir}_{name}"
with open(out_path, "wb") as f:
    f.write(fbuf)
print(f"SAVED={out_path} ({file_size/1024:.1f} KB, missing={got.count(0)}) in {time.time()-t0:.1f}s")
