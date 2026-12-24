"""Unpack a zip: unpack.py FILE.zip DIR. The ROCm archives hold most libraries two or three times over; each is kept once."""
import os
import sys
import zipfile

z, to, have = zipfile.ZipFile(sys.argv[1]), sys.argv[2], {}
for i in z.infolist():
    p = os.path.join(to, i.filename)
    if i.is_dir() or i.filename.startswith("/") or ".." in i.filename.split("/"):
        continue
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.lexists(p):
        os.remove(p)
    try:
        os.link(have[i.CRC, i.file_size], p)
    except (KeyError, OSError):  # the first one, or a disk that has no links
        have[i.CRC, i.file_size] = z.extract(i, to)
        os.chmod(p, 0o755)
