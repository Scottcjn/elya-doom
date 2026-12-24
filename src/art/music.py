"""Elya's theme: early-90s shooter metal at a Victorian party, with "Daisy Bell" (Harry Dacre, 1892) as the hook.

song() -> the bytes of a standard MIDI file in General MIDI, for band.py or any ordinary player.
  python3 music.py OUT.mid

E minor, 168 a minute, 4/4. Two bars of music box, then the loop (marker "loop"): riff; riff with harpsichord;
organ break; the first half of the chorus on the music box over chugs, in E major, bent from three into four as
3+3+2 eighths; the second half on the guitars with a string quartet; a half-time breakdown with the opening line in
E minor; back to the riff. The riff's accents are the tune's first four notes in minor, with a tritone at the end.
"""
import struct
import sys

BPM, Q = 168, 96
BAR, S, E8 = 4 * Q, Q // 4, Q // 2
PM = 16  # a palm-muted chug is shorter than any open note: that is how band.py tells them apart
GTR, LEAD, BASS, HARP, ORGAN, BOX, PIANO, STRINGS, DRUMS = 0, 1, 2, 3, 4, 5, 6, 7, 9
SETUP = {  # channel: General MIDI program, volume, pan, reverb send, name
    GTR: (30, 100, 64, 16, "Rhythm guitars"), LEAD: (29, 104, 64, 40, "Lead guitar"), BASS: (34, 100, 64, 0, "Bass"),
    HARP: (6, 96, 56, 36, "Harpsichord"), ORGAN: (19, 92, 64, 52, "Small pipe organ"), BOX: (10, 112, 64, 30, "Music box"),
    PIANO: (0, 90, 64, 40, "Parlour piano"), STRINGS: (48, 90, 60, 56, "String quartet"), DRUMS: (0, 104, 64, 28, "Drums")}
KICK, SNARE, HAT, PEDAL, OPEN, CRASH, RIDE, CHINA, CRASH2 = 36, 38, 42, 44, 46, 49, 51, 52, 57
TOMS = 50, 48, 47, 45, 43, 41  # high to floor
HIT = {"X": 122, "x": 100, "o": 72, "g": 44}

# The chorus as printed in 1892 (G major, 3/4): (bar, beat, beats, semitones from the tonic). Checked against the
# T. B. Harms edition, p. 5 (engraved anew by sylphe.ch, CC0) and an independent transcription: they agree note for note.
DAISY = [(0, 0, 3, 7), (1, 0, 3, 4), (2, 0, 3, 0), (3, 0, 2, -5),                                   # Dai-sy, Dai-sy,
         (4, 0, 1, -3), (4, 1, 1, -1), (4, 2, 1, 0), (5, 0, 2, -3), (5, 2, 1, 0), (6, 0, 5, -5),     # give me your answer, do!
         (8, 0, 3, 2), (9, 0, 3, 7), (10, 0, 3, 4), (11, 0, 2, 0),                                  # I'm half crazy,
         (12, 0, 1, -3), (12, 1, 1, -1), (12, 2, 1, 0), (13, 0, 2, 2), (13, 2, 1, 4), (14, 0, 4, 2),  # all for the love of you!
         (15, 2, 1, 4), (16, 0, 1, 5), (16, 1, 1, 4), (16, 2, 1, 2), (17, 0, 2, 7), (17, 2, 1, 4),    # It won't be a stylish
         (18, 0, 1 / 3, 2), (18, 1 / 3, 1 / 3, 4), (18, 2 / 3, 1 / 3, 2), (18, 1, 4, 0),              # marriage,
         (19, 2, 1, 2), (20, 0, 2, 4), (20, 2, 1, 0), (21, 0, 2, -3), (21, 2, 1, 0), (22, 0, 1, -3), (22, 1, 3, -5),  # I can't afford a carriage,
         (23, 2, 1, -5), (24, 0, 2, 0), (24, 2, 1, 4), (25, 0, 1, 2),                               # But you'll look sweet
         (26, 0, 2, 0), (26, 2, 1, 4), (27, 0, 1, 2), (27, 2, .5, 4), (27, 2.5, .5, 5),              # On the seat Of a
         (28, 0, 1, 7), (28, 1, 1, 4), (28, 2, 1, 0), (29, 0, 2, 2), (29, 2, 1, -5), (30, 0, 4, 0)]   # bicycle built for two!
HARMONY = "E E E E A A E E B7 B7 E E F#7 F#7 B B B7 B7 E E C#m A E B7 E B7 E B7 E B7 E E".split()  # the printed chords, in E
MINOR = {0: 0, 2: 2, 4: 3, 5: 5, 7: 7, 9: 8, 11: 10}

ROOT = {"E": 40, "F": 41, "f": 42, "G": 43, "g": 44, "A": 45, "t": 46, "b": 46, "B": 47, "C": 48, "c": 49, "D": 50, "d": 51}
RIFF = ["B-xxxxG-x-xxE-xx", "F-xxxxt---xxA-G-", "B-xxxxG-x-xxE-xx", "F-xxF-xxG-g-A-b-"]
RIFF2 = ["E-ooE-ooC-ooD-oo", "E-ooE-ooF---E---"]
RUN = "E4 D#4 C4 B3 A3 G3 F#3 E3 D#3 C3 B2 A2 G2 F#2"
HARPSICHORD = ["E6 B5 G5 B5 E6 B5 G5 B5 E6 C6 A5 C6 B5 G5 E5 G5", "F5 A5 C6 A5 F5 A5 Bb5 G5 E5 C#5 E5 G5 A5 E5 G5 D5",
               "E6 B5 G5 B5 E6 B5 G5 B5 E6 C6 A5 C6 B5 G5 E5 B4", "F5 A5 C6 A5 F5 C5 A4 C5 C5 C6 C#5 C#6 D5 D6 D#5 D#6",
               "E5 G5 B5 G5 E6 B5 G5 B5 C6 G5 E5 G5 D6 A5 F#5 A5", "E5 G5 B5 E6 B5 G5 E5 G5 F5 A5 C6 A5 E5 G5 B5 G5"]
CHORALE = ["E3 E4 G4 B4", "C3 E4 G4 C5", "A2 E4 A4 C5", "F#2 E4 A4 C5", "B2 E4 G4 B4", "B2 E4 F#4 A4", "B2 D#4 F#4 A4"]
PARLOUR = {"E": ("E2", "G#3 B3 E4"), "A": ("A2", "A3 C#4 E4"), "B7": ("B2", "A3 D#4 F#4"), "F#7": ("F#2", "A#3 C#4 E4"), "B": ("B2", "B3 D#4 F#4")}
QUARTET = {"B7": "B2 A3 D#4 F#4", "B7'": "B2 A3 D#4 A4", "E": "E3 B3 E4 G#4", "E'": "E3 B3 E4 B4", "C#m": "C#3 G#3 E4 G#4", "A": "A2 A3 E4 C#5", "E!": "E3 B3 G#4 E5"}
LAMENT = [("E", "E3 G3 B3 E4"), ("D", "D3 G3 B3 D4"), ("C", "C3 G3 C4 E4"), ("B", "B2 F#3 B3 D#4"),
          ("A", "A2 E3 A3 C4"), ("A", "A2 E3 A3 C4"), ("E", "E3 G3 B3 E4"), ("B", "B2 F#3 B3 D#4")]


def n(name):
    """'E2', 'F#3', 'Bb4' -> MIDI key number"""
    return 12 * int(name.lstrip("ABCDEFG#b")) + 12 + "C D EF G A B".index(name[0]) + name.count("#") - name[1:].count("b")


def keys(names):
    return [n(x) for x in names.split()]


def hum(t, w=5):
    """A small wobble in loudness that is the same every time, so that no two hits are quite alike."""
    return (t * 2654435761 >> 9) % (2 * w + 1) - w


def bend(bar, beat):
    """A place in the waltz -> ticks in four: each bar of three becomes a bar of four, its beats on eighths 0, 3 and 6."""
    bar, beat = bar + int(beat // 3), beat % 3
    k = int(beat)
    return bar * BAR + round(((0, 3, 6)[k] + (beat - k) * (3, 3, 2)[k]) * E8)


class Score:
    def __init__(self):
        self.ev = {c: [] for c in SETUP}

    def note(self, ch, t, d, key, vel):
        self.ev[ch] += [(t, 2, bytes((0x90 | ch, key, max(1, min(127, vel))))), (t + d, 0, bytes((0x90 | ch, key, 0)))]

    def cc(self, ch, t, c, v):
        self.ev[ch].append((t, 1, bytes((0xB0 | ch, c, v))))

    def drums(self, bar, **rows):
        """Rows of sixteenths: X accent, x hit, o soft, g ghost."""
        for name, row in rows.items():
            k = globals()[name.upper()] if not name.startswith("tom") else TOMS[int(name[3])]
            for i, c in enumerate(row):
                if c in HIT:
                    t = bar * BAR + i * S
                    self.note(DRUMS, t, 12, k, HIT[c] + hum(t + k, 4))

    def daisy(self, ch, bar0, notes, tonic, vel, minor=False, vibrato=False):
        for bar, beat, beats, st in notes:
            if minor:
                st = st // 12 * 12 + MINOR[st % 12]
            t, end = bend(bar0 + bar, beat), bend(bar0 + bar, beat + beats)
            if vibrato:
                self.cc(ch, t, 1, 0)
                if end - t >= 3 * E8:
                    self.cc(ch, t + E8, 1, min(90, 40 + (end - t) // 12))
            self.note(ch, t, end - t - 4, tonic + st, vel + (8 if beat == 0 else 0) + hum(t, 3))


def riff(sc, bar, row, vel=(118, 92)):
    """One bar of guitars and bass in sixteenths: a letter is a power chord (t: an octave, the tritone stab) held while
    '-' follows; x is a palm-muted low E, o a palm-muted root and fifth of the last chord."""
    t0, last = bar * BAR, 40
    for i, c in enumerate(row):
        t = t0 + i * S
        if c in "xo":
            r, v = (40 if c == "x" else last), vel[1] + hum(t)
            sc.note(GTR, t, PM, r, v)
            if c == "o":
                sc.note(GTR, t, PM, r + 7, v - 6)
            sc.note(BASS, t, PM + 4, r - 12, v + hum(t + 1))
        elif c != "-":
            last, d = ROOT[c], 1
            while i + d < 16 and row[i + d] == "-":
                d += 1
            for k in ((last, last + 12) if c == "t" else (last, last + 7, last + 12)):
                sc.note(GTR, t, d * S - 6, k, vel[0] + hum(t + k))
            sc.note(BASS, t, d * S - 6, last - 12, vel[0] + hum(t + 1))


def intro(sc):
    """A music box plays the riff's accents, and the drummer counts in under it."""
    for e, d, k, v in ((0, 3, "B5", 96), (0, 3, "E4", 58), (3, 3, "G5", 86), (6, 2, "E5", 84),
                       (8, 3, "F5", 94), (11, 3, "Bb5", 88), (14, 1, "A5", 80), (15, 1, "G5", 82)):
        sc.note(BOX, e * E8, d * E8 - 4, n(k), v)
    sc.drums(1, pedal="o...o...x...x...")


def riffs(sc, b):
    """Eight bars of riff, then eight with a harpsichord, the last four on a second riff that ends in a run."""
    for i in range(8):
        riff(sc, b + i, RIFF[i % 4])
        fill, first = i % 4 == 3, i % 4 == 0
        sc.drums(b + i, kick="X.xx..xxX.X.X.X." if fill else "X.xx..X.x.xxx.xx" if i % 2 == 0 else "X.xx..X...xxX.X.",
                 snare="....X.......xxxX" if i == 7 else "....X..........." if fill else "....X.......X...",
                 hat="x.o.x.o........." if fill else "..o.x.o.x.o.x.o." if first else "x.o.x.o.x.o.x.o.",
                 crash="X..............." if first else "", china="......x........." if i % 4 == 1 else "",
                 **({"tom0": "........xx......", "tom2": "..........xx....", "tom3": "............xx..", "tom5": "..............xx"} if i == 3 else {}))
    b += 8
    for i in range(7):
        riff(sc, b + i, RIFF[i] if i < 3 else "F-xxF-xxC-c-D-d-" if i == 3 else RIFF2[i == 5])
        for j, k in enumerate(keys(HARPSICHORD[i if i < 4 else 4 + (i == 5)])):
            sc.note(HARP, (b + i) * BAR + j * S, S - 2, k, 84 + (j % 4 == 0) * 12 + hum(j + i * 16, 4))
        sc.drums(b + i, kick="X.xxx.xxX.xxx.xx" if i >= 4 else "X.xx..xxX.X.X.X." if i == 3 else "X.xx..X.x.xxx.xx" if i % 2 == 0 else "X.xx..X...xxX.X.",
                 snare="....X.......xxxx" if i == 3 else "....X.......X...",
                 ride="..x.x.x.x.x.x.x." if i in (0, 4) else "x.x.x.x.....x.x." if i == 5 else "x.x.x.x.x.x.x.x.",
                 crash="X..............." if i in (0, 4) else "........X......." if i == 5 else "", china="......x........." if i == 1 else "")
    t0 = (b + 7) * BAR
    for j, k in enumerate(keys(RUN) + [40]):
        d = S - 2 if j < 14 else E8 - 4
        sc.note(GTR, t0 + j * S, d, k, 112 + hum(j))
        sc.note(BASS, t0 + j * S, d, k - 12, 112 + hum(j + 1))
        sc.note(HARP, t0 + j * S, d, k + 12, 96 + hum(j + 2))
    sc.drums(b + 7, tom0="xx............", tom1="..xx..........", tom2="....xx........", tom3="......xx......", tom4="........xx....",
             tom5="..........xx..", snare="............xX", kick="x.x.x.x.x.x.x.X.", crash="..............X.")


def organ(sc, b):
    """The band stops; a small chapel organ makes a pious cadence, and the drums wind it back up."""
    for i, ch in enumerate(CHORALE):
        t, d = b * BAR + i * 2 * Q, (2 * Q if i < 6 else 4 * Q) - 4
        ks = keys(ch)
        for j, k in enumerate(ks):
            sc.note(ORGAN, t, d, k, 82 + 6 * (j == 3))
        sc.note(ORGAN, t, d, ks[0] - 12, 70)
    sc.drums(b + 2, tom5="o...o...x...x...", kick="o...o...x...x...")
    sc.drums(b + 3, snare="ggggoooooxxxxXXX", kick="x...x...x...x...", crash="")
    for i in range(16):
        t = (b + 3) * BAR + i * S
        sc.note(GTR, t, PM, n("B2"), 56 + 4 * i)
        if i % 2 == 0:
            sc.note(BASS, t, E8 - 6, n("B1"), 70 + 3 * i)


def box(sc, b):
    """Daisy Bell's first half on the music box, over palm-muted chugs and a parlour piano going oom-pah-pah."""
    sc.daisy(BOX, b, DAISY[:20], n("E5"), 98)
    for m in range(16):
        h, t0 = HARMONY[m], (b + m) * BAR
        r = {"E": 40, "A": 45, "B7": 47, "B": 47, "F#7": 42}[h]
        for i in (0, 2, 3, 6, 8, 9, 12, 14, 15):
            v = (100 if i % 6 == 0 else 76) + hum(t0 + i)
            for k in (r, r + 7):
                sc.note(GTR, t0 + i * S, PM, k, v - 4 * (k != r))
            sc.note(BASS, t0 + i * S, PM + 6 if i % 6 else E8 - 6, r - 12, v + 6)
        lo, hi = PARLOUR[h]
        sc.note(PIANO, t0, 3 * E8 - 6, n(lo), 82 + hum(t0))
        for e in (3, 6):
            for k in keys(hi):
                sc.note(PIANO, t0 + e * E8, 2 * E8 - 12, k, 62 + hum(t0 + e + k))
        last = m == 15
        sc.drums(b + m, kick="X.....X.....X.x." if not last else "X.....X.X.......", snare="....x.......x..." if not last else "....x...goox....",
                 hat="o.o.o.o.o.o.o.o." if m % 4 else "..o.o.o.o.o.o.o.", crash="x..............." if m % 4 == 0 else "",
                 **({"tom1": "............xx..", "tom3": "..............xx"} if last else {}))


def guitars(sc, b):
    """The second half on the lead guitar, with the string quartet, full band and two stops for the punch line."""
    sc.daisy(LEAD, b - 16, DAISY[20:], n("E5"), 104, vibrato=True)
    strings = ["B7", "B7'", "E", "E", "C#m", "A", "E", "B7", "E", "B7", "E", "B7", "E'", "B7'", "E!", None]
    for i in range(16):
        h, t0 = HARMONY[16 + i], (b + i) * BAR
        r = {"B7": 47, "E": 40, "C#m": 49, "A": 45}[h]
        stop, held = i in (9, 11), i == 14
        for e in ([] if i == 15 else [0] if stop or held else range(8)):
            d = 2 * E8 - 6 if stop else 12 * E8 if held else E8 - 4
            accent = e in (0, 3, 6)
            for k in (r, r + 7, r + 12) if accent else (r, r + 7):
                sc.note(GTR, t0 + e * E8, d, k, (116 if accent else 96) + hum(t0 + e * E8 + k))
            sc.note(BASS, t0 + e * E8, d, r - 12, (112 if accent else 100) + hum(t0 + e))
        if strings[i]:
            d = 2 * E8 - 6 if stop else int(1.5 * BAR) if held else BAR - 8
            for k in keys(QUARTET[strings[i]]):
                sc.note(STRINGS, t0, d, k, 88 + 10 * stop)
        if stop:
            sc.drums(b + i, kick="X...............", crash="X...............", snare="X..........." + ("gxxX" if i == 11 else "...."), pedal="....o...o..." + ("" if i == 11 else "o..."))
        elif i == 14:
            sc.drums(b + i, kick="X.......x.x.....", crash="X...............", ride="....x...x...x...", snare="........X.......")
        elif i == 15:
            sc.drums(b + i, ride="x...x...", snare="........xxxx", tom2="............xx", tom4="..............xx", kick="x.......x...x.x.")
        else:
            sc.drums(b + i, kick="X.x.x.X.x.x.X.x.", snare="....X.......X..." if i != 7 else "....X.......XxxX",
                     **({"crash": "X..............."} if i % 2 == 0 else {}), ride="....x...x...x..." if i % 2 == 0 else "x...x...x...x...")


def breakdown(sc, b):
    """Half time, E minor: the tune's opening line on the lead guitar, organ above, the bass walking down, then the turn back."""
    sc.daisy(LEAD, b, DAISY[:10], n("E5"), 108, minor=True, vibrato=True)
    for i, (root, chord) in enumerate(LAMENT):
        t0, r = (b + i) * BAR, ROOT[root]
        last = i == 7
        hits = [(0, 6 if not last else 8, 1)] + ([(6, 0, 0), (7, 0, 0), (10, 6, 1)] if not last else [(8, 2, 2), (10, 2, 2), (12, 2, 2), (14, 2, 2)])
        for j, (p, d, kind) in enumerate(hits):
            rr = r if kind < 2 else ROOT["GgAb"[j - 1]]
            for k in (rr, rr + 7, rr + 12) if kind else (rr, rr + 7):
                sc.note(GTR, t0 + p * S, d * S - 6 if kind else PM, k, (118 if kind else 98) + hum(t0 + p + k))
            sc.note(BASS, t0 + p * S, d * S - 6 if kind else PM + 6, rr - 12, 112 + hum(t0 + p))
        for k in keys(chord):
            sc.note(ORGAN, t0, (BAR if not last else BAR // 2) - 6, k, 84)
        for k in (r - 12, r):
            sc.note(PIANO, t0, 12 * S, k, 104 + hum(t0 + k))
        if last:
            sc.drums(b + i, kick="X.......x.x.x.x.", snare="....ggoox.x.X.X.", tom5=".........x.x.x.x")
        else:
            sc.drums(b + i, kick="X.....xx..x.....", snare="........X.......", open="....o.......o...",
                     **({"crash": "X..............."} if i == 0 else {"china": "x..............."}))


def song():
    sc = Score()
    intro(sc)
    riffs(sc, 2)
    organ(sc, 18)
    box(sc, 22)
    guitars(sc, 38)
    breakdown(sc, 54)
    end = 62 * BAR
    tempo = struct.pack(">I", round(60e6 / BPM))[1:]
    head = [(0, -1, meta(3, b"Elya's theme")), (0, -1, meta(1, b"Daisy Bell: Harry Dacre, 1892, public domain")),
            (0, -1, meta(0x51, tempo)), (0, -1, meta(0x58, bytes((4, 2, 24, 8)))), (0, -1, meta(0x59, bytes((1, 1)))),
            (2 * BAR, -1, meta(6, b"loop"))]
    tracks = [track(head, end)]
    for ch, (prog, vol, pan, rev, name) in SETUP.items():
        setup = [(0, -1, meta(3, name.encode()))] + [(0, 1, bytes(m)) for m in ((0xC0 | ch, prog), (0xB0 | ch, 7, vol), (0xB0 | ch, 10, pan), (0xB0 | ch, 91, rev))]
        tracks.append(track(setup + sc.ev[ch], end))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), Q) + b"".join(tracks)


def vlq(x):
    b = [x & 127]
    while x > 127:
        x >>= 7
        b.append(128 | x & 127)
    return bytes(b[::-1])


def meta(kind, data):
    return bytes((0xFF, kind)) + vlq(len(data)) + data


def track(ev, end):
    out, now, run = bytearray(), 0, None
    for t, _, m in sorted(ev, key=lambda e: e[:2]):
        out += vlq(t - now) + (m[1:] if m[0] == run else m)
        now, run = t, m[0] if m[0] < 0xF0 else None
    out += vlq(end - now) + meta(0x2F, b"")
    return b"MTrk" + struct.pack(">I", len(out)) + out


if __name__ == "__main__":
    b = song()
    open(sys.argv[1], "wb").write(b)
    print(f"{sys.argv[1]}: {len(b):,} bytes")
