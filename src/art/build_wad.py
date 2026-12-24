"""Doom's data with the lab's own things in it: build_wad.py doom1.wad out.wad"""
import os
import sys

import cast
import faces
import titles
import voices
from wad import Wad

ROOMS, HANDS, BAND = (os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)) for f in ("wickmere.py", "hands.py", "music.py"))


TOUR = 4  # after this level it starts again at the front door, a little harder (lab.c)


def main(src, out):
    w = Wad(src)
    if ROOMS and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mansion.py")):
        import mansion
        import wickmere
        mansion.install(w)
        wickmere.install(w)
        titles.install(w)
    faces.install(w)
    cast.install(w)
    if HANDS:
        import hands
        if hasattr(hands, "install"):
            hands.install(w)
    voices.install(w)
    if BAND:
        import music
        song = music.song()
        for l in w.lumps:
            if l[0].startswith("D_"):
                l[1] = song
    w.lumps.append(["ELYAN", b"tour %d\nElyan Labs edition: Elya, Totally Not Skynet, Boris Volkov, AutomatedJanitor.\n" % TOUR])
    n = w.save(out)
    print(f"{out}: {n:,} bytes, {n - os.path.getsize(src):+,} against the original")
    assert n < 0x500000, "it has to fit between 0xA00000 and 0xF00000"


if __name__ == "__main__":
    main(*sys.argv[1:])
