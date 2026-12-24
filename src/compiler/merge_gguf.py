"""Put Doom's experts into a chat model's GGUF file.

Every Doom tensor becomes a typed metadata array (doom.*). llama.cpp keeps
unknown metadata without complaint, so the result still loads anywhere as the
same chat model; the original tensors are copied byte for byte.
Usage: merge_gguf.py chat.gguf doom.safetensors out.gguf
"""
import os
import struct
import sys

from safetensors import safe_open

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE = {"uint8": 0, "uint16": 2, "uint32": 4, "float32": 6, "float64": 12}


def skip_value(f, t):
    if t == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif t == 9:
        st, n = struct.unpack("<IQ", f.read(12))
        if st in SIZE:
            f.seek(SIZE[st] * n, 1)
        else:
            for _ in range(n):
                skip_value(f, st)
    else:
        f.seek(SIZE[t], 1)


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def main(src, doom, dst):
    assert not (os.path.exists(dst) and os.path.samefile(src, dst)), f"{dst} is the chat model itself (perhaps through a link): the copy would be written right over it"
    f = open(src, "rb")
    magic, ver, nt, nk = struct.unpack("<4sIQQ", f.read(24))
    assert magic == b"GGUF" and ver == 3
    align = 32
    for _ in range(nk):
        key = f.read(struct.unpack("<Q", f.read(8))[0]).decode()
        assert not key.startswith("doom."), "already has Doom"
        t, = struct.unpack("<I", f.read(4))
        if key == "general.alignment":
            align, = struct.unpack("<I", f.read(4))
            f.seek(-4, 1)
        skip_value(f, t)
    kv_end = f.tell()
    for _ in range(nt):
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        nd, = struct.unpack("<I", f.read(4))
        f.seek(8 * nd + 4 + 8, 1)
    ti_end = f.tell()
    data = (ti_end + align - 1) // align * align

    st = safe_open(doom, "np")
    kv = []
    for k, v in sorted(st.metadata().items()):
        if v.isdigit():
            kv.append(string("doom." + k) + struct.pack("<II", 4, int(v)))
    for k in st.keys():
        a = st.get_tensor(k)
        kv.append(string("doom." + k) + struct.pack("<IIQ", 9, TYPE[a.dtype.name], a.size) + a.tobytes())
    extra = b"".join(kv)

    with open(dst, "wb") as o:
        o.write(struct.pack("<4sIQQ", magic, ver, nt, nk + len(kv)))
        f.seek(24)
        o.write(f.read(kv_end - 24))
        o.write(extra)
        o.write(f.read(ti_end - kv_end))
        o.write(b"\0" * (-o.tell() % align))
        f.seek(data)
        while b := f.read(1 << 24):
            o.write(b)
    print(f"{dst}: {os.path.getsize(dst) / 1e9:.2f} GB, {len(kv)} Doom entries, {len(extra) / 1e6:.1f} MB "
          f"({100 * len(extra) / os.path.getsize(dst):.2f}% of the file)")


if __name__ == "__main__":
    main(*sys.argv[1:])
