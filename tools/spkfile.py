"""The .spk format (version 1), little-endian.

A 64-byte header:
  magic "SPKM" | version u32 | n_tensors u32 | table_off u32 | data_off u32 | data_size u32 | crc32 u32 | model_id 36 B
crc32 (zlib/IEEE) covers everything after the header (table + data). File size = data_off + data_size.
An entry of the table:
  name_len u16 | name | dtype u8 | ndim u8 | dims u32*ndim | offset u32 (from data_off) | nbytes u32
dtype: 0 = f32; 1 = int8 symmetric along axis 0: f32 scale[dims[0]], then int8 values; 2 = f16.
Every tensor and data_off are aligned to 16 bytes.
"""
import struct, zlib
import numpy as np

MAGIC = b"SPKM"
VERSION = 1
HDR = struct.Struct("<4sIIIIII36s")
DT_F32, DT_I8, DT_F16 = 0, 1, 2
assert HDR.size == 64

def _al(n, a=16):
    return (n + a - 1) // a * a

def quant_i8(w):
    w2 = w.reshape(w.shape[0], -1).astype(np.float64)
    amax = np.abs(w2).max(1)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.round(w2 / scale[:, None]), -127, 127).astype(np.int8)
    return scale.astype(np.float32), q.reshape(w.shape)

def write(path, tensors, model_id):
    """tensors: list of (name, ndarray float32, dtype)"""
    table = bytearray(); blobs = []; off = 0
    for name, arr, dt in tensors:
        arr = np.asarray(arr, dtype=np.float32, order="C")  # (ascontiguousarray makes 0-d arrays 1-d)
        if dt == DT_F32:
            blob = arr.tobytes()
        elif dt == DT_F16:
            blob = arr.astype(np.float16).tobytes()
        elif dt == DT_I8:
            sc, q = quant_i8(arr)
            blob = sc.tobytes() + q.tobytes()
        else:
            raise ValueError(dt)
        nb = name.encode()
        table += struct.pack("<H", len(nb)) + nb + struct.pack("<BB", dt, arr.ndim)
        table += struct.pack("<%dI" % arr.ndim, *arr.shape) + struct.pack("<II", off, len(blob))
        pad = _al(len(blob)) - len(blob)
        blobs.append(blob + b"\0" * pad); off += len(blob) + pad
    data_off = _al(HDR.size + len(table))
    body = bytes(table) + b"\0" * (data_off - HDR.size - len(table)) + b"".join(blobs)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    hdr = HDR.pack(MAGIC, VERSION, len(tensors), HDR.size, data_off, off, crc, model_id.encode()[:36].ljust(36, b"\0"))
    with open(path, "wb") as f:
        f.write(hdr + body)
    return crc

def read(path):
    buf = open(path, "rb").read()
    magic, ver, n, toff, doff, dsize, crc, mid = HDR.unpack_from(buf, 0)
    if magic != MAGIC or ver != VERSION: raise ValueError("bad magic/version")
    if doff + dsize != len(buf): raise ValueError("bad size")
    if zlib.crc32(buf[HDR.size:]) & 0xFFFFFFFF != crc: raise ValueError("bad crc")
    p = toff; out = {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<H", buf, p); p += 2
        name = buf[p:p + ln].decode(); p += ln
        dt, nd = struct.unpack_from("<BB", buf, p); p += 2
        dims = struct.unpack_from("<%dI" % nd, buf, p); p += 4 * nd
        o, nb = struct.unpack_from("<II", buf, p); p += 8
        raw = buf[doff + o: doff + o + nb]
        if dt == DT_F32: a = np.frombuffer(raw, np.float32).reshape(dims)
        elif dt == DT_F16: a = np.frombuffer(raw, np.float16).astype(np.float32).reshape(dims)
        else:
            sc = np.frombuffer(raw[:4 * dims[0]], np.float32)
            q = np.frombuffer(raw[4 * dims[0]:], np.int8).reshape(dims[0], -1).astype(np.float32)
            a = (q * sc[:, None]).reshape(dims)
        if nd == 0: a = np.array(a.reshape(-1)[0], dtype=np.float32)
        out[name] = (dt, a)
    return mid.rstrip(b"\0").decode(), crc, out
