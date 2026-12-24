"""Wickmere: Doom's walls, floors and sky as a Victorian mansion in Louisiana, with its grounds, stables and cellars and a paddle steamer.

Drawn here in Doom's own 256 colours, lit from above; only Elya's portrait starts from a picture of hers.
A material is a list of colours from light to dark, and a drawing says how dark every spot is (tone).
NEW are the walls with names of their own, OLD what the textures of id's levels wear now, dress() the few places where
one of those levels wants something else: siding and lawn outdoors, wood on the ceilings, stable doors in E1M8 and E1M9.
  python3 mansion.py --preview DIR    contact sheets of all of it
"""
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw

from cast import PUPCOL, PUPPY, TOASTER, art
from wad import Wad, patch, read_patch, to_rgba

OAK = list(range(62, 80))
WALNUT = list(range(68, 80)) + [2]
WHITE = list(range(80, 104))
COPPER = [51, 55, 58, 60, 62, 64, 66, 68, 71, 74, 76]
BRASS = [225, 160, 161, 162, 163, 164, 165, 166, 167, 79]
IRON = [92, 96, 99, 101, 103, 105, 106, 107, 108, 109, 110, 111, 6]
WEATHERED = [131, 133, 135, 137, 138, 139, 140, 141, 142, 143, 237, 238]
STONE = [128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 237]


def tone(R, v):
    """How dark (0 = light, 1 = dark) -> colours of one material."""
    R = np.asarray(R)
    return R[np.clip((np.asarray(v) * len(R)).astype(int), 0, len(R) - 1)]


def fuzz(w, h, sx, sy, seed):
    """Soft noise that wraps around, about -1..1."""
    a = np.random.default_rng(seed).normal(size=(h, w))
    k = np.exp(-19.7 * ((np.fft.fftfreq(w)[None] * sx) ** 2 + (np.fft.fftfreq(h)[:, None] * sy) ** 2))
    a = np.fft.ifft2(np.fft.fft2(a) * k).real
    return a / (a.std() * 2.5)


def shape(w, h, draw, k=8, cut=.5):
    """Draw big with PIL, look at it from far away: a crisp small mask. draw(d, s) gets a pen and the scale."""
    im = Image.new("L", (w * k, h * k))
    draw(ImageDraw.Draw(im), k)
    return np.asarray(im.resize((w, h), Image.BOX)) > 255 * cut


def lay(a, b, x, y):
    """Picture b over a, going round the edges, so that what is seamless stays so."""
    j, i = np.nonzero(b >= 0)
    a[(y + j) % a.shape[0], (x + i) % a.shape[1]] = b[j, i]
    return a


def edge(v, x0, y0, x1, y1, by=.15, n=1):
    """The rim of a box, lit from above: raised (by > 0) or sunk (by < 0)."""
    for i in range(n):
        a, b, c, d = x0 + i, y0 + i, x1 - 1 - i, y1 - 1 - i
        v[b, a:c + 1] -= by
        v[d, a:c + 1] += by
        v[b + 1:d, a] -= by * .5
        v[b + 1:d, c] += by * .5
    return v


def panel(v, x0, y0, x1, y1):
    """A raised panel in a groove."""
    edge(v, x0, y0, x1, y1, -.26)
    edge(v, x0 + 1, y0 + 1, x1 - 1, y1 - 1, .2, 2)
    return v


def wood(w, h, seed, base=.4, by=.07, along="v"):
    """Grain, standing or lying."""
    g = fuzz(w, h, .7, 13, seed) if along == "v" else fuzz(w, h, 13, .7, seed)
    return base + by * g


PALMETTE = """
..........#
.........##
.........##
........###
....#...##o
...##...##o
..###..##oo
..##.#.##oo
.##..#.##oo
.#..##.##oo
...###.##oo
..###.#.##o
.###.##.##o
.##.##...##
##.###.#.##
#..##.##..#
..##.###.##
..#.###.##o
....##.##oo
.##...##ooo
####.##.##o
#..###.#.##
#...#.##..#
..#..##..##
...##...###
......###.#
........###
..........#
"""
FLEUR = """
....#....
...###...
...###...
.#.###.#.
##.###.##
#.#.#.#.#
..#####..
...###...
..#.#.#..
....#....
"""


MAGNOLIA = """
.......gg......
..gG..wwww..dg.
.gGGgwwwwwwdggd
.gGgwwcwwcwwgd.
..gwwcwwwwcwws.
.wwwwcwyywcwwws
wwwcwwyyyywwcws
wwcccwyttywcccs
swwwwwwyywwwwws
.swwcwwwwwwcws.
..swwcwssswwsd.
.Ggswwws.swsdg.
GGgdsss...ddggd
gg.dd.......dd.
"""
BUD = """
...ww..
..wwws.
.wwcwws
.wwcwws
.swwws.
..sssd.
.gGgdd.
gG.gd..
"""
SPRIG = """
..b..
.b.b.
b.b.b
.b.b.
..b..
"""
LEAF = """
.....gG.
...gGGGg
.gGGGGgd
gGGGggd.
.dgggd..
..ddd...
"""


BINDINGS = ((33, 36, 39, 43), (120, 122, 123, 125), (205, 206, 240, 243), (130, 134, 138, 142), (65, 68, 71, 75), (99, 103, 106, 109), (163, 164, 165, 166), (152, 154, 156, 158))
GLOBE = """
....kkkkk....
..kkbbgbbkk..
.kbbgggbbbbk.
.kbgGGggbbbb.
kbbgGgggbbbdb
kbbbgggbbgbdb
kbbbbggbbggdb
kbbbbbgbbgddb
.kbbbbbbbdddb
.kbbbbbbdddb.
..bbdddddbb..
....bbbbb....
......b......
.....bBb.....
...bbBBBbb...
"""
VASE = """
...ww.p....
..wwwwpp.w.
.pwwyww.www
pppwwwg.wyw
.pg.wgggwww
..ggdgdgg..
...ddgd....
...BBBB....
....bB.....
...bBBb....
..bBwBBd...
..bwwwBd...
..bBwBBd...
...bBBd....
....bb.....
"""
CLOCK = """
.....g.....
....ggg....
..gGGGGGd..
.gGwwwwwGd.
.GwwwkwwwG.
.GwwwkwwwG.
.GwwwkkkwG.
.GwwwwwwwG.
.gGwwwwwGd.
..gGGGGGd..
.gGGgggGGd.
gGGGGGGGGGd
"""


CUP = """
...k..
.wwww.
bwwwsb
bwbws.
.wwss.
"""
JUG = """
..bbb...
.wwwws..
wwwwws..
.wwwwsb.
.wwwws.b
wwbbwwsb
wbwwbwsb
wbwwbwb.
wwbbwws.
wwwwwws.
.wwwws..
.bbbbb..
..www...
.wwwss..
"""
GENTLEMAN = """
.......kkkkkkkk.......
.......khhhhHHk.......
.......khhhhHHk.......
.......khhhhHHk.......
.......krrrrrrk.......
.....kkkkkkkkkkkk.....
......gwwwwwwggd......
......wwwwwwwwgd......
......wkkkwwkkkd......
......wkRkwwkRkd......
......wkkkwwkkkd......
......gwwwggwwgd......
......mgwwggwwdm......
......mmmmwgmmmm......
.......gmmmmmmd.......
.......gwkwkwkd.......
........gggddd........
.........gGd..........
......WWWbbbWWW.......
...kkkWWbbbbbWWkkk....
..khhkkWWbbbWWkkhHk...
.khhhhkkWWWWWkkhhHHk..
.khhhhhkkWWWkkhhhHHk..
khhhhhhhkkWkkhhhhhHHk.
khhhhhhhhkkkhhhhhhHHk.
"""
STEAMER = """
......mm......mm............
...mmmmM...mmmmM............
.mmMMM...mmMMM..............
.....kk......kk.............
.....kk......kk.............
.....kk......kk.............
.....kk......kk....y........
.....kk......kk...www.......
...wwwwwwwwwwwwwwwwwww......
...wowowowowowowowowos..rrrr
...wwwwwwwwwwwwwwwwwwwsrRrRr
..wwwwwwwwwwwwwwwwwwwwwsrrrr
..wowowowowowowowowowowsrRrR
..wwwwwwwwwwwwwwwwwwwwwsrrrr
.dddddddddddddddddddddddrRrR
..ddddddddddddddddddddddrrrr
"""
WAITING = """
...kkkkk....
..kkkkkkk...
.dkkkkkkkd..
.dkkkkkkkd..
.dd.kkk.dd..
.d..kkk..d..
...kkkkk....
..kkkkkkk...
..kkkkkkkk..
.kkkkkkkkkk.
.kkkkkkkkkk.
"""
AZALEA = """
.Pp.
PpPp
pdpp
.pp.
"""
W = """
###.###.###
.##..#...#.
.##..##..#.
.###.##.#..
..##.##.#..
..######...
...##.##...
...##.##...
...#...#...
"""
LANTERN = """
....kkk....
...k...k...
...k...k...
....kkk....
...kKKKk...
..kKKKKKk..
.kkkkkkkkk.
..kyyYyyk..
..kyYYYyk..
..kyYoYyk..
..kyYoYyk..
..kyYYYyk..
..kyyyyyk..
.kKKKKKKKk.
.kkkkkkkkk.
"""
HORSESHOE = """
..iII....IIi..
.iKIi....iIKi.
.iIi......iIi.
iIi........iIi
iKi........iKi
iIi........iIi
iIi........iIi
iKi........iKi
.iIi......iIi.
.iKIi....iIKi.
..iIIiiiiIIi..
...iiIKKIii...
.....iiii.....
"""
HALTER = """
.......kk......
......llll.....
.....l....l....
....l......l...
...l........l..
...L........l..
..L..........l.
..L..........l.
..Lgllllllllgl.
..L.L......l.l.
..L..L....l..l.
..L...L..l...l.
..Lgllllllllgl.
...L........l..
...Lgllllllgl..
....d.gg.......
......g........
......l........
......L........
.....L.........
.....L.........
.....L.........
......L........
......l........
"""
SERIF = {"W": "##..#..##/.#..#..#./.#..#..#./.#.###.#./.#.#.#.#./.###.###./..#...#../..#...#../..#...#..", "I": "###/.#./.#./.#./.#./.#./.#./.#./###", "C": ".####/##..#/#..../#..../#..../#..../#..../##..#/.###.",
         "K": "##.##/.#.#./.##../.##../.##../.#.#./.#.#./.#..#/##.##", "M": "##...##/.##.##./.##.##./.#.#.#./.#.#.#./.#.#.#./.#...#./.#...#./###.###", "E": "#####/.#..#/.#.../.#.#./.###./.#.#./.#.../.#..#/#####",
         "R": "####./.#..#/.#..#/.#..#/.###./.#.#./.#.#./.#..#/##.##"}
LILY = """
...p.p...
.pPpPpPp.
.dPwPwPd.
pPwwywwPp
.dPwywPd.
.dpPwPpd.
..dpdpd..
"""
CUCKOO = """
.............g..............
............ggg.............
.........gg.gRg.gg..........
..........ggRRRgg...........
...........RRrRR............
.........RRRrrrRRR..........
.......RRRrrkkkrrRRR........
.....RRRrrrkkkkkrrrRRR......
...RRRrrrrrkkyykrrrrrRRR....
..RRrrrrrrrkyyyokrrrrrrRR...
.BB.bbbbbbbkkyykkbbbbbb.BB..
....bbbbbbbbbbbbbbbbbbb.....
....bbbbbbbwwwwwbbbbbbb.....
....bgbbbwwwwkwwwwbbbgb.....
....gggbwwwwwkwwwwwbggg.....
....bgbbwwwwwkwwwwwbbgb.....
....bbbbwwwwwkkkkwwbbbb.....
....bbbbwwwwwwwwwwwbbbb.....
....bbbbbwwwwwwwwwbbbbb.....
....bbbbbbbwwwwwbbbbbbb.....
...BBBBBBBBBBBBBBBBBBBBB....
....g..dc.........cd..g.....
.......c...........c........
.......c.....c.....c........
.......c.....c.....c........
.......c.....c.....c........
......ddd....c.....c........
.....ddddd..ccc....c........
.....dBdBd..ccc....c........
......ddd..........c........
......dBd.........ddd.......
.......d.........ddddd......
.................dBdBd......
..................ddd.......
..................dBd.......
...................d........
"""
BIG = {"E": "#####/##.../##.../####./##.../##.../#####", "X": "##..##/##..##/.####./..##../.####./##..##/##..##", "I": "##/##/##/##/##/##/##", "T": "######/..##../..##../..##../..##../..##../..##.."}
SCONCE = """
....ggggg....
...gGGGGGd...
...wwwwwww...
..Ywyyyyywo..
..Yyywwwyyo..
.Yyywwwwwyyo.
.Yyywwwwwyyo.
.Yyywwwwwyyo.
.Yyyywwwyyyo.
..Yyyywyyyo..
..YYyyyyyoo..
...YYyyyoo...
...gggggdd...
....gGGgd....
......G......
......G......
.....gGg.....
..ggggGggdd..
.gg...G...dd.
.gd...G...gd.
......G......
.....gGd.....
....ggGgd....
.....ggd.....
......g......
"""
SPEAR = """
.i..
.Ik.
iIkk
iIkk
iIkk
.Ik.
iikk
.Ik.
.Ik.
.Ik.
"""
LION = """
......dddddddddddd......
....ddbbabbaabbabbdd....
...dbbabdbbaabbdbabbd...
..dbabbdbaaaaaabdbbabd..
..bbdbbaaaaaaaaaabbdbb..
.dbabdaaabbaabbaaadbabd.
.dbbdaabbbbaabbbbaadbbd.
.bbdbabddddaaddddbabdbb.
.dbdbbdkwkdaadkwkdbbdbd.
.dbbdbbddcaaaacddbbdbbd.
.bbdbbbbbcaaaacbbbbbdbb.
.dbbdbbbccaaaaccbbbdbbd.
.dbdbbbccakkkkaccbbbdbd.
..dbbdbcaaakkaaacbdbbd..
..dbdbbcbbakkabbcbbdbd..
...dbbdcdbbaabbdcdbbd...
...dbdbccdkkkkdccbdbd...
....dbbdkkkkkkkkdbbd....
....ddbdkkeeeekkdbdd....
.....ddbdkeeeekdbdd.....
......dddkeeeekddd......
........ddeeeedd........
"""
GATOR = """
...................GG...................
..................GywG..................
....G.G.G.G......GGkGG..................
...GgGgGgGgGGGGGGGgggGGGGGGGGGGGGG......
.GGgggggggggggggggggggggggggggggggGG....
gggggggggggggggggggggggwgwgwgwgwgwgk....
..dddddggggggggggggdddddddddddddddd.....
......dgg.dddddgg.......................
......gg......gg........................
"""
SAUCER = """
....gGGGd....
gggggGGGGGGdd
.gGGGGGGGGdd.
...dddddd....
"""
SWASH = """
..gggg...........
.gGGGGgd.........
gGd..gGGd.....G..
gG....gGGd...gGd.
gGd.G..gGGgdgGGGd
.gGGd...gGGGGGd..
..dd......gGgd...
......gGd........
.....gGGGd.......
......dGd........
.......d.........
"""
GINGER = """
ssssssssssssssss
wwwwwwwwwwwwwwww
wwwwwwwwwwwwwwww
ssssssssssssssss
wwwwwwwwwwwwwwww
wwww...ww...wwww
www..........www
www..........www
wwww........wwww
wwwww......wwwww
wwwwww....wwwwww
swwwwww..wwwwwws
.swwwwwwwwwwwws.
..swwwwwwwwwws..
...sswwwwwwss...
.....swwwws.....
......swws......
.......ss.......
"""
TABLELAMP = """
.....ww......
.....ww......
....yyyy.....
...yYYYYo....
..yYYYYYYo...
..yYWWWYYo...
.yYYWWWYYYo..
.yYYWWWYYYo..
yYYYYYYYYYYo.
ooooooooooooo
....gGGd.....
.....Gd......
....gGGd.....
...gGGGGd....
..gGGGGGGd...
..gGGGGGGd...
...gGGGGd....
....gGGd.....
.....Gd......
....gGGd.....
..gGGGGGGd...
.ggggggggdd..
"""
CREST = """
...........g............
..........gGg...........
......gg.gGGGd.gg.......
....gGGGdgGGGdgGGGd.....
..gGGgdGGdgGdgGGgdGGd...
.gGgd.dgGGgggGGgd.dgGd..
.gGd...ddgGGGgdd...gGd..
..dd......dgd......dd...
"""
POT = """
.....k........
....kKk.......
...hhhhh......
..hHHhhhh..ss.
..hHhhhhhsss..
dd.hHhhhhss...
d.dhHhhhhs....
d..hHhhhhh....
d.hHhhhhhhd...
dhhHhhhhhhd...
.hHHhhhhhhd...
.hHhhhhhhhhd..
.hHhhhhhhhhd..
hHHhhhhhhhhdd.
hhhhhhhhhdddd.
.dddddddddd...
"""
SYRUP = """
..kkk....
..kKk....
..Ccd.dd.
..Ccdd..d
.Ccccdd.d
CccccccdD
CwwwwwcdD
CwwwlwcD.
CwwllwcD.
CwllwwcD.
CwwwwwcD.
CcccccdD.
.cccddD..
"""
BEIGNETS = """
..........wwwwww..........
.........wwWwwwbw.........
........wwwwWwbbd..www....
....wwwwwbbbbbbdwwwwwbw...
...wwWwwwbbbbddwwWwwwbbd..
..wwwwWwbbwwwwwwwwwWbbbd..
..wbbbbbbwwWwwwbbbbbbbdd..
.wwwwwbbwwwwWwbbwwwwbbw...
.wwWwwwbbbbbbbdwwWwwbbbd..
pPbbbbbdbbbbbddbbbbbbbddPp
.ppPPPPPPPPPPPPPPPPPPPPpp.
...pppppppppppppppppppp...
......ssssssssssssss......
"""
PIROGUE = """
............................
............................
.......mm...................
......mmmm...m..........mmm.
.......mm...mm..........m.m.
......mmmmmmm...........m...
.....mmmmmmm............m...
.....mmmmm.m............m...
.....mmmmm.m............m...
.....mmmmmm.............m...
......mmmm.m............m...
......mmmm.m............m...
......mm.mm.............m...
......mm.mm.............m...
......mm.mm.............m...
kk....mm.mmm............m.kk
hkkk..mm.mmm...........kkkkh
.hkkkkkkkkkkkkkkkkkkkkkkkkh.
...hkkkkkkkkkkkkkkkkkkkkh...
.....hhhhhhhhhhhhhhhhhh.....
"""
BALUSTER = """
..wwwwwwwwwwwd..
..WwwwwwwwwwwD..
...wwwwwwwwwd...
....wwwwwwwd....
.....wwwwwd.....
....Wwwwwwwd....
...Wwwwwwwwwd...
..Wwww..w..wwd..
..Www.......wd..
..Www.......wd..
..Wwww.....wwd..
..Wwwww...wwwd..
..Wwwwww.wwwwd..
...wwwwwwwwwd...
....wwwwwwwd....
.....wwwwwd.....
......wwwd......
......Wwwd......
......Wwwd......
.....WwwwwD.....
....Wwwwwwwd....
...Wwwwwwwwwd...
..Wwwwwwwwwwwd..
..Wwwwww.wwwwd..
..Wwwww...wwwd..
..Wwwwww.wwwwd..
...wwwwwwwwwd...
....wwwwwwwd....
.....wwwwwd.....
....wwwwwwwd....
"""
CREEL = """
...rr..............rr...
..rRr..............rRr..
..rr.r............r.rr..
..rrrr....kr.rk...rrrr..
....rrrrrrrrrrrrrrrr....
......rRRRRRRRRRRr......
.....rrrrrrrrrrrrrr.....
bbbbbbbbbbbbbbbbbbbbbbbb
bBBBBBBBBBBBBBBBBBBBBBBd
.bBbdBbdBbdBbdBbdBbdBbd.
.dbBbdbBdbBdbBdbBdbBdbd.
.bBbdBbdBbdBbdBbdBbdBbd.
.dbBbdbBdbBdbBdbBdbBdbd.
..bbdBbdBbdBbdBbdBbdBd..
..dbbdbBdbBdbBdbBdbBdd..
...bdbbdbbdbbdbbdbbdd...
...dddddddddddddddddd...
"""
FLOWER = """
...w...
..wgw..
.l.w.l.
l.....l
"""
CORNER = """
.yyg.
yygdg
ygkdg
gddgd
.ggd.
"""
CAMEO = """
.GGg.
GkwkG
gwwkg
gkwwg
gwwwd
.gdd.
"""
CANDLE = """
....y....
...yy....
...yoy...
...yoy...
....y....
...www...
...wws...
...wws...
...wws...
...wws...
...wws...
...wws...
...wws...
..gGGGd..
...gGd...
....G....
...gGd...
....G....
....G....
...gGd...
....G....
...gGd...
..gGGGd..
.gGGGGGd.
gGGGGGGGd
"""


LETTERS = {"A": ".#./#.#/###/#.#/#.#", "B": "##./#.#/##./#.#/##.", "C": ".##/#../#../#../.##", "D": "##./#.#/#.#/#.#/##.", "E": "###/#../##./#../###", "G": ".##/#../#.#/#.#/.##", "H": "#.#/#.#/###/#.#/#.#",
           "I": "#/#/#/#/#", "K": "#.#/#.#/##./#.#/#.#", "L": "#../#../#../#../###", "M": "#...#/##.##/#.#.#/#...#/#...#", "N": "#..#/##.#/#.##/#..#/#..#", "O": ".#./#.#/#.#/#.#/.#.", "P": "##./#.#/##./#../#..",
           "R": "##./#.#/##./#.#/#.#", "S": ".##/#../.#./..#/##.", "T": "###/.#./.#./.#./.#.", "U": "#.#/#.#/#.#/#.#/###", "W": "#...#/#...#/#.#.#/#.#.#/.#.#.", "X": "#.#/#.#/.#./#.#/#.#", "Y": "#.#/#.#/.#./.#./.#.", " ": "././././."}


def write(s, colour, letters=LETTERS):
    """Small letters."""
    rows = zip(*(letters[c].split("/") for c in s))
    return art("\n".join(".".join(r) for r in rows), {"#": colour})


class House:
    def __init__(self, wad):
        self.pal = wad.pal
        self.cmap = np.frombuffer(wad["COLORMAP"], np.uint8).reshape(-1, 256).astype(int)

    def shade(self, a, k):
        """The same, further from the lamp (Doom's own darkening, 0..31)."""
        return np.where(a < 0, a, self.cmap[k][a])

    def gloom(self, a, k):
        """Darker as in a cellar: what Doom would make red stays brown."""
        a = self.shade(a, k)
        light = self.pal[np.maximum(a, 0)] @ (.3, .59, .11)
        return np.where(((a > 31) & (a < 48)) | (a == 167) | ((a > 231) & (a < 236)), tone(OAK[8:], 1.02 - light / 82), a)

    # ---- wallpapers, 64 wide, seamless both ways every 38 rows (roses: 76) ----
    def damask(self, h):
        """Wickmere's green."""
        y, x = np.mgrid[0:h, 0:64]
        a = np.full((h, 64), 123)
        for k in range(-1, 5):
            c = 16 * k + 8 * np.cos(2 * np.pi * (y - 9) / 38) * (-1) ** k
            a[(abs(x - c - .5) < 1.1) & ((y - 9) % 19 > 1)] = 122
        half = art(PALMETTE, {"#": 121, "o": 120})
        m = np.concatenate([half, half[:, ::-1]], 1)
        for j in range(-1, h // 38 + 1):
            for i in range(2):
                for dx, dy in ((8, 28), (24, 9)):
                    self.clip(a, m, 32 * i + dx - 11, 38 * j + dy - 14)
        return a

    def clip(self, a, b, x, y):
        """Round the sides, but not over the top or the bottom."""
        j, i = np.nonzero(b >= 0)
        k = (y + j >= 0) & (y + j < a.shape[0])
        a[(y + j)[k], (x + i)[k] % a.shape[1]] = b[j[k], i[k]]
        return a

    def stripes(self, h):
        """Burgundy, with fleurs-de-lis."""
        a = np.full((h, 64), 41)
        x = np.arange(64) % 32
        a[:, (x >= 16)] = 37
        a[:, (x == 15) | (x == 0)] = 164
        a[:, (x == 14) | (x == 1)] = 45
        f = art(FLEUR, {"#": 163})
        for j in range(-1, h // 19 + 1):
            for i in range(2):
                self.clip(a, f, 32 * i + 20, 19 * j + 5)
        return a

    def roses(self, h):
        """Magnolias on navy."""
        a = np.full((h, 64), 207)
        for j in range(3, h, 19):
            for i in range(4):
                self.clip(a, art(SPRIG, {"b": 205}), 16 * i + (0 if j % 2 else 8), j)
        green = {"g": 120, "G": 118, "d": 123}
        big, bud = art(MAGNOLIA, {"w": 80, "c": 48, "s": 87, "t": 131, "y": 162, **green}), art(BUD, {"w": 80, "c": 48, "s": 87, **green})
        leaf = art(LEAF, green)
        x = lambda j, p: p // 38 * 32 + 16 + 9 * np.sin(2 * np.pi * (j - p) / 76)
        for r in range(-1, h // 76 + 1):
            for p in (0, 38):
                for j in range(76):
                    self.clip(a, np.full((2, 1), 122), int(round(x(j, p))), 76 * r + j)
                for n, j in enumerate(range(4, 76, 9)):
                    side = n % 2
                    self.clip(a, leaf if side else leaf[:, ::-1], int(round(x(j, p))) + (1 if side else -7), 76 * r + j - 4)
                self.clip(a, big, int(x(p + 19, p)) - 7, 76 * r + (p + 19) % 76 - 7)
                self.clip(a, bud, int(x(p + 57, p)) - 3, 76 * r + (p + 57) % 76 - 4)
        return a

    # ---- joinery ----
    def wainscot(self, w=64, R=OAK, base=.56, seed=3):
        """Dado rail, raised panels, skirting: 44 rows."""
        v = wood(w, 44, seed, base)
        v[0], v[1:4], v[4], v[5] = v[0] - .28, v[1:4] - .08, v[4] + .18, v[5] + .3
        for x in range(0, w, 32):
            panel(v, x + 4, 9, x + 28, 33)
            v[6:35, x] += .16
        v[35], v[36], v[37:42], v[42], v[43] = v[35] + .2, v[36] - .25, v[37:42] - .04, v[42] + .1, v[43] + .34
        return tone(R, v)

    def cornice(self, a):
        """Plaster along the ceiling, a gilt picture rail, and their shadow on the paper."""
        a[:8] = np.array([84, 82, 86, 92, 98, 161, 164, 166])[:, None]
        a[8], a[9] = self.shade(a[8], 9), self.shade(a[9], 5)
        return a

    def papered(self, paper, w=64):
        """A whole wall: cornice, paper, wainscot."""
        return self.cornice(np.concatenate([np.tile(paper(84), (1, w // 64)), self.wainscot(w)]))

    def panelled(self, w=64, R=OAK, base=.42, seed=4):
        """Panels up to the ceiling: a frieze, tall ones, and the wainscot of the papered rooms."""
        v = wood(w, 84, seed, base)
        for j, d in enumerate((-.16, -.28, -.1, .06, .2, -.12, .1, .3)):
            v[j] += d
        for x in range(0, w, 32):
            panel(v, x + 4, 11, x + 28, 25)
            panel(v, x + 4, 31, x + 28, 80)
            v[8:, x] += .16
        v[27], v[28] = v[27] - .12, v[28] + .12
        return np.concatenate([tone(R, v), self.wainscot(w, R, base, seed + 1)])

    def shelf(self, w, h, rng, things=()):
        """A row of books on a board (its last 4 rows), with a curio here and there: [(picture, x)]."""
        a = np.full((h, w), 78)
        a[:2], a[2:4] = 2, 79
        floor = h - 4
        taken = np.zeros(w, bool)
        for q, x in things:
            taken[x - 1:x + q.shape[1] + 1] = True
        x = 0
        while x < w:
            free = next((i for i in range(w - x) if taken[x + i]), w - x)
            if free < 3:
                x += free + 1
                continue
            n, B, hh, k = min(free, int(rng.integers(3, 7))), BINDINGS[int(rng.integers(0, len(BINDINGS)))], int(rng.integers(h - 14, h - 7)), int(rng.integers(2, 6))
            band, gilt = int(rng.integers(2, 5)), 162 if rng.random() < .7 else B[0]
            for _ in range(min(k, free // n)):  # a few volumes of one work
                b = np.array([B[1], B[0], *[B[1]] * (n - 4), B[2], B[3]] if n > 3 else [B[0], B[1], B[3]])
                b = np.tile(b, (hh, 1))
                b[0], b[band:band + 2, :-1], b[-band - 2, :-1] = B[0], gilt, gilt
                if n > 4:
                    b[band + 4:band + 8, 1:-1] = B[3]
                a[floor - hh:floor, x:x + n] = b
                x += n
            x += int(rng.random() < .25)
        for q, x in things:
            lay(a, q, x, floor - q.shape[0])
        a[floor:] = np.array([64, 68, 71, 77])[:, None]
        return a

    def curios(self):
        """What stands between the books."""
        gold = {"g": 161, "G": 163, "d": 166, "w": 81, "k": 0}
        pile = np.concatenate([np.tile(np.array(B)[[0, 1, 1, 2]][:, None], (1, 17)) for B in (BINDINGS[0], BINDINGS[1], BINDINGS[4])])
        pile[:4, 15:], pile[4:8, :2], pile[1::4, 3], pile[1::4, 13] = -1, -1, 162, 162
        return dict(toaster=TOASTER, puppy=art(PUPPY, PUPCOL), clock=art(CLOCK, gold), pile=pile,
                    globe=art(GLOBE, {"k": 195, "b": 203, "d": 206, "g": 118, "G": 114, "B": 161}),
                    vase=art(VASE, {"w": 80, "y": 162, "p": 27, "g": 118, "d": 123, "b": 200, "B": 196}))

    def books(self, w=128, h=32, n=4, seed=1, things={}):
        """Shelves from floor to ceiling, n boards h rows apart; things: {shelf: ((curio, x), ...)}"""
        rng, c, out = np.random.default_rng(seed), self.curios(), []
        for i in range(n):
            row = np.zeros((h, w), int)
            for x in range(0, w, 64):
                row[:, x:x + 64] = np.array([66, 69, 72, 75] + [0] * 56 + [66, 69, 72, 75])[None]
                row[:, x + 4:x + 60] = self.shelf(56, h, rng, [(c[q], u - x) for q, u in things.get(i, ()) if x <= u < x + 60])
                row[:-4, x + 4] = self.shade(row[:-4, x + 4], 10)
            out.append(row)
        return np.concatenate(out)

    def library(self):
        """One bookcase, with a cornice and a plinth."""
        a = np.concatenate([np.zeros((8, 128), int), self.books(128, 28, 4, 11, {0: (("globe", 40), ("pile", 70)), 1: (("clock", 88),), 2: (("toaster", 20), ("vase", 108)), 3: (("puppy", 72),)}), np.zeros((8, 128), int)])
        v = wood(128, 16, 5, .4, .05, "h")
        for j, d in enumerate((-.2, -.34, -.12, .08, .16, -.1, .14, .3, -.3, -.12, -.06, -.02, .02, .06, .1, .4)):
            v[j] += d
        a[:8], a[120:] = tone(OAK, v[:8]), tone(OAK, v[8:])
        return a

    # ---- the fireplace ----
    def fire(self, f, w=44, h=36, frames=4, logs=1):
        """One of the pictures of a fire that never quite repeats itself, on its logs."""
        y, x = np.mgrid[0:h, 0:w]
        up = (h - 6 - y) / h
        n = np.roll(fuzz(w, h * 2, 2.2, 4, 21), -f * h * 2 // frames, 0)[:h] + .6 * np.roll(fuzz(w, h * 2, 1.1, 2, 22), -f * h * 2 // frames, 0)[:h]
        hot = 1.02 - 1.25 * up - 1.5 * (abs(x - w / 2 + .5) / (w / 2)) ** 2.4 + n * (.12 + .5 * up.clip(0, 1))
        a = np.full((h, w), -1)
        for t, c in ((.12, 235), (.2, 222), (.32, 218), (.46, 216), (.6, 249), (.78, 160), (.95, 226)):
            a[hot > t] = c
        a[(y > h - 5)] = -1
        for x0, y0, n in ((4, h - 6, 36), (9, h - 10, 26)) * logs:  # logs, and embers between them
            b = np.full((5, n), 76)
            b[0], b[1], b[4] = 72, 74, 1
            b[1:4, :3], b[2, 1] = 134, 138
            b[1:4, 5::7] = 222 if (f + y0) % 2 else 234
            lay(a, b, x0, y0)
        return a

    def hearth(self):
        """White marble, brass firedogs, a clock and two candles; the fire itself is laid in later."""
        a = self.papered(self.damask, 128)
        y, x = np.mgrid[0:128, 0:128]
        vein = abs(fuzz(128, 128, 7, 3, 31) + .5 * fuzz(128, 128, 2, 2, 32))
        v = .16 + .2 * (vein < .08) + .05 * fuzz(128, 128, 9, 9, 33)  # white marble
        def slab(x0, y0, x1, y1, by=.14, n=1):
            edge(v, x0, y0, x1, y1, by, n)
            a[y0:y1, x0:x1] = tone(WHITE, v[y0:y1, x0:x1])
        a[56:60, 12:116] = self.shade(a[56:60, 12:116], 8)
        slab(18, 60, 110, 128)
        slab(20, 62, 36, 122)
        slab(92, 62, 108, 122)
        for x0 in (22, 94):  # fluted pilasters
            for i in range(0, 12, 4):
                a[72:116, x0 + i + 1], a[72:116, x0 + i + 2] = 98, 82
        slab(18, 118, 38, 128)
        slab(90, 118, 110, 128)
        slab(38, 62, 90, 76)
        for i in range(-3, 4):  # a garland
            q = art(BUD, {"w": 80, "c": 82, "s": 92, "g": 96, "G": 90, "d": 100})
            lay(a, q, 61 + 7 * i, 65 - abs(i) // 2 + (1 if i % 2 else 0))
        slab(12, 52, 116, 57, .16)
        a[57, 13:115], a[58, 16:112], a[59, 17:111] = 100, 88, 98
        hole = ((x - 63.5) / 26) ** 2 + ((y - 92) / 15.) ** 2 < 1
        hole = (hole | ((y >= 92) & (abs(x - 63.5) < 26))) & (y < 124)
        brick = self.shade(self.brick(128, 128), 14)
        brick[(brick >= 32) & (brick < 48)] = 78  # soot
        a[hole] = brick[hole]
        rim = hole & ~(np.roll(hole, 2, 0) & np.roll(hole, 2, 1) & np.roll(hole, -2, 1))
        a[rim] = 1
        a[124:128, 6:122] = np.array([82, 88, 93, 99])[:, None]
        for x0 in (41, 84):
            a[108:124, x0:x0 + 2] = [161, 164]
            a[105:108, x0 - 1:x0 + 3] = [[161, 160, 162, 165], [161, 160, 163, 166], [162, 162, 164, 166]]
        lay(a, self.mantel_clock(), 53, 25)
        for x0 in (22, 99):
            lay(a, art(CANDLE, {"y": 226, "o": 216, "w": 81, "s": 88, "g": 161, "G": 163, "d": 166}), x0, 27)
        return a

    def mantel_clock(self):
        """A round dial in a gilt case; it is five to nine."""
        y, x = np.mgrid[0:27, 0:22]
        a = np.full((27, 22), -1)
        r = np.hypot(x - 10.5, y - 10.5)
        a[(y > 9) & (abs(x - 10.5) < 9 - 3 * np.sin((y - 9) / 16 * np.pi))] = 163
        a[(y > 9) & (abs(x - 10.5) < 9 - 3 * np.sin((y - 9) / 16 * np.pi)) & (x > 13)] = 165
        a[r < 10.5] = 164
        a[(r < 10.5) & (x + y < 19)] = 161
        a[r < 8.2] = 166
        a[r < 7.4] = 81
        for t in range(12):
            a[int(round(10.5 + 6.3 * np.sin(t * np.pi / 6))), int(round(10.5 + 6.3 * np.cos(t * np.pi / 6)))] = 104
        a[5:11, 9], a[10, 5:11], a[9, 7:10] = 0, 0, 0
        a[24], a[25], a[26] = 161, 163, 166
        a[0, 9:13], a[22, 8:14] = 160, 161
        return a

    def brick(self, w=64, h=128, seed=9, sets=((65, 166, 72, 74), (66, 70, 72, 75), (64, 165, 166, 74), (65, 68, 70, 73))):
        """Old New Orleans brick of many fires, 16 by 8, laid in running bond."""
        rng, g = np.random.default_rng(seed), fuzz(w, h, 2.4, 1, seed)
        a = np.zeros((h, w), int)
        for j in range(h // 8):
            for i in range(w // 16):
                R = sets[int(rng.choice(4, p=(.4, .25, .2, .15)))]  # reds would glow in the dark
                b = np.full((8, 16), 138)
                b[7], b[:, 15] = 141, 141
                b[:7, :15] = np.where(g[j * 8:j * 8 + 7, i * 16:i * 16 + 15] > .65, R[2], R[1])
                b[0, :15], b[6, :15], b[1:6, 14] = R[0], R[3], R[3]
                lay(a, b, 16 * i + 8 * (j % 2), 8 * j)
        return a

    # ---- what is outside: dusk ----
    def blend(self, rgb, w, among=None):
        """One colour per row -> rows of w pixels that average to it, out of Doom's palette (ordered dither)."""
        among = np.array(list(among or [*range(16, 60), *range(205, 224), *range(224, 228), *range(240, 247), 254, 255]))
        P, out = self.pal[among], np.zeros((len(rgb), w), int)
        B = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
        for y, c in enumerate(rgb):
            e, got = np.zeros(3), []
            for _ in range(8):
                i = (((c + e * .8 - P) ** 2) * (3, 5, 2)).sum(1).argmin()
                got.append(i)
                e += c - P[i]
            got = among[sorted(got, key=lambda i: P[i] @ (3, 6, 1))]
            out[y] = got[B[y % 4][np.arange(w) % 4] // 2]
        return out

    def dusk(self, w, h, stops=((0, (0, 0, 40)), (.3, (4, 0, 82)), (.5, (76, 18, 92)), (.66, (150, 58, 80)), (.8, (214, 100, 62)), (.92, (246, 156, 84)), (1, (255, 214, 140)))):
        t = np.linspace(0, 1, h)
        return self.blend(np.stack([np.interp(t, [s[0] for s in stops], [s[1][k] for s in stops]) for k in range(3)], 1), w)

    def moon(self, r):
        """Big and a little orange, as it is when it has just come up."""
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        d = np.hypot(x, y)
        a = np.where(d < r + .3, 225, -1)
        a[(d < r + .3) & (x * .6 + y * .8 > r * .45)] = 49
        a[(d < r + .3) & (x * .6 + y * .8 > r * .78)] = 51
        for cx, cy, q in ((-.35, -.3, .24), (.25, .15, .3), (-.15, .5, .17), (.45, -.4, .15)):
            a[(np.hypot(x - cx * r, y - cy * r) < q * r) & (d < r - .5)] = 51
        return a

    def far_trees(self, w, h, seed, c=241):
        """A dark line of trees that wraps around."""
        y = np.arange(h)[:, None]
        t = h * (.45 + .22 * fuzz(w, 1, 9, 1, seed)[0] + .16 * fuzz(w, 1, 1.6, 1, seed + 1)[0])
        return np.where(y >= t[None], c, -1)

    # ---- windows and pictures ----
    def window(self):
        """A tall sash window, the evening behind it, red drapes tied back."""
        a = self.papered(self.damask)
        s = self.dusk(32, 72)
        lay(s, self.moon(6), 14, 10)
        for x, y in ((3, 6), (9, 20), (28, 4), (5, 33)):
            s[y, x] = 4
        t = self.far_trees(64, 22, 5, 243)[:, 10:42]
        s[50:] = np.where(t >= 0, t, s[50:])
        a[14:92, 13:51] = 90
        a[16:88, 16:48] = s
        for x0, y0, x1, y1 in ((13, 14, 51, 16), (13, 14, 16, 92), (48, 14, 51, 92), (16, 50, 48, 54), (31, 16, 33, 88)):
            a[y0:y1, x0:x1] = 84
            a[y0, x0:x1], a[y1 - 1, x0:x1], a[y0:y1, x1 - 1] = 80, 96, 94
        a[32, 16:48], a[70, 16:48] = 86, 86
        a[88, 11:53], a[89:91, 11:53], a[91, 11:53], a[92, 12:52] = 80, 84, 96, self.shade(a[92, 12:52], 10)
        y, x = np.mgrid[0:112, 0:22]  # one drape; the other is its mirror
        inner = np.where(y < 62, 7 + 14 * np.cos(np.clip(y / 62, 0, 1) * np.pi / 2) ** .8, 7 + 5 * np.sin(np.clip((y - 62) / 48, 0, 1) * np.pi / 2))
        fold = np.sin(x * 1.75 + .4 * np.sin(y / 17) + (y > 62) * .6)
        d = np.where(x < inner, tone([33, 35, 37, 39, 41, 43, 45], .45 - .36 * fold + .1 * (x > inner - 2)), -1)
        d[61:65] = np.where(d[61:65] >= 0, np.array([161, 163, 164, 166])[:, None], -1)
        d[65:71, 5:8] = np.array([163, 161, 163, 165, 163, 165])[:, None]
        lay(a, d, 3, 14)
        lay(a, d[:, ::-1], 39, 14)
        px = np.arange(62)  # the pelmet
        p = np.tile(tone([33, 35, 37, 39, 41, 43], .45 - .3 * np.sin(px * 1.2)), (12, 1))
        cut = 8 + 3 * np.abs(np.sin(px * np.pi / 12.4))
        p[np.arange(12)[:, None] > cut[None]] = -1
        for i in px:
            p[int(cut[i]), i] = 162
        p[0], p[1] = 161, 165
        lay(a, p, 1, 9)
        return a

    def framed(self, q, m=4):
        """A gilt frame, m wide, round a picture."""
        h, w = q.shape[0] + 2 * m, q.shape[1] + 2 * m
        y, x = np.mgrid[0:h, 0:w]
        d = np.minimum.reduce([x, y, w - 1 - x, h - 1 - y])
        up = (y <= x) & (y <= w - 1 - x) & (y < h / 2)
        lo = (h - 1 - y <= x) & (h - 1 - y <= w - 1 - x) & (y >= h / 2)
        prof = np.array(((160, 162, 161, 164, 167), (163, 164, 162, 165, 167), (165, 166, 164, 166, 79)))  # lit from above, sides, below
        k = np.minimum(d * 4 // m, 3) if m > 4 else np.minimum(d, 3)
        a = np.where(up, prof[0][k], np.where(lo, prof[2][k], prof[1][k]))
        a[(d == 1) & ((x + y) % 4 == 0)] = 166
        a[m - 1:h - m + 1, m - 1:w - m + 1] = 79
        a[m:h - m, m:w - m] = q
        for cy in (0, h - 5):
            for cx in (0, w - 5):
                lay(a, art(CORNER, {"y": 160, "g": 162, "d": 165, "k": 167}), cx, cy)
        return a

    def hang(self, a, q, x, y):
        """Put a picture on a wall, with its shadow."""
        h, w = q.shape
        s = a[y + 2:y + h + 2, x + 1:x + w + 2]
        s[:] = self.shade(s, 9)
        return lay(a, q, x, y)

    def elya(self, w=40, h=52):
        """Her portrait: the face she has in the status bar, her own hair and dress, the red curtain behind."""
        from common import picture, shrink
        from faces import HAIR, Face
        k, f = 281 / 33, Face()
        x0, y0 = 107 - 4 * k, 42 - 5 * k
        im = picture("elya_portrait")
        s = np.asarray(shrink(im.crop((int(x0), int(y0), int(x0 + w * k), int(y0 + h * k))), w, h, 90, 1.1, 1.05)).astype(float)
        r, g, b, al = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        lum = .3 * r + .59 * g + .11 * b
        x = np.arange(w)[None] + np.zeros((h, 1))
        a = tone([38, 40, 42, 43, 45, 46, 47], .45 - .4 * np.sin(x * 1.1 + .5 * np.sin(x)) + .012 * abs(x - w / 2))
        hair = (al > 110) & (g < r + 8)
        a[hair] = tone(HAIR, np.clip((205 - np.clip(lum * 1.15 + 22, 0, 235)) / 185, 0, .999) ** .8)[hair]
        dress = (al > 110) & (g >= r + 8)
        a[dress] = tone([117, 118, 119, 120, 121, 122, 123, 124, 125], 1 - lum / 135)[dress]
        q = f.base.copy()
        f.eyes(q)
        f.brows(q, "calm")
        f.mouth(q, "smile")
        lay(a, q, 4, 5)
        lay(a, art(CAMEO, {"g": 162, "G": 160, "d": 165, "w": 81, "k": 236}), 17, 41)
        return a

    def portrait(self):
        """She hangs in the hall."""
        a = self.papered(self.damask)
        self.hang(a, self.framed(self.elya(), 5), 7, 14)
        t = np.full((7, 21), 163)
        t[0], t[-1], t[:, -1] = 160, 166, 165
        lay(t, write("ELYA", 79), 3, 1)
        return lay(a, t, 21, 71)

    # ---- the kitchen ----
    def tiles(self, w=128, h=128, n=8):
        """White glazed tiles, one here and there a little off."""
        rng = np.random.default_rng(6)
        a = np.full((h, w), 91)
        for y in range(0, h, n):
            for x in range(0, w, n):
                c = (81, 81, 81, 82, 82, 81, 82, 83, 83, 49)[int(rng.integers(0, 10))]
                a[y:y + n - 1, x:x + n - 1] = c
                a[y, x:x + n - 1], a[y + n - 2, x + 1:x + n - 1] = 80, 85
        return a

    def ball(self, r, R, squash=1.):
        """Something round and shiny."""
        n = int(r + 1)
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        d = np.hypot(x, y / squash) / r
        z = np.sqrt(np.clip(1 - d ** 2, 0, 1))
        v = .74 - .62 * np.clip((-.45 * x - .7 * y / squash) / r + .55 * z, -.4, 1)
        return np.where(d <= 1, tone(R, v), -1)

    def pan(self, r, handle):
        """A copper pan hanging by its handle."""
        q = self.ball(r, COPPER)
        n = q.shape[0]
        a = np.full((n + handle, n), -1)
        c = n // 2
        a[2:handle + 2, c - 1:c + 1] = [104, 108]
        a[0, c - 1:c + 1], a[1, c - 2], a[1, c + 1], a[2, c - 1:c + 1] = 104, 104, 108, 106
        lay(a, q, 0, handle)
        y, x = np.mgrid[0:n, 0:n] - c
        d = np.hypot(x, y)
        a[handle:][(d <= r) & (d > r - 1.2) & (y > -x)] = 74
        a[handle:][(d <= r) & (d > r - 1.2) & (y <= -x)] = 52
        return a

    def plate(self, r=8):
        """Blue and white."""
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        d = np.hypot(x, y)
        a = np.where(d <= r + .3, 81, -1)
        a[(d <= r + .3) & (d > r - .8)] = 197
        a[(d <= r + .3) & (d > r - .8) & (y > 2)] = 200
        a[(d > r - 3.4) & (d < r - 2.2)] = 86
        a[(d < 2.6) | ((abs(x) + abs(y) == 4))] = 198
        a[(d < 1.2)] = 81
        return a

    def kitchen(self):
        """Copper pans over the range, and a dresser full of china."""
        a, iron = self.tiles(), [99, 102, 105, 107, 108, 109, 110, 111, 7]
        a[:7] = np.where((a[:7] == 91) | (np.arange(128) // 8 % 2 == 1), a[:7], np.where(a[:7] > 84, 206, np.where(a[:7] == 80, 201, 204)))
        a[14], a[15], a[16], a[17, 2:62] = 104, 109, 111, 87  # an iron rail
        a[14:18, 64:] = self.tiles()[14:18, 64:]
        for x, r, hh in ((3, 9, 16), (23, 7, 13), (39, 6, 11), (52, 5, 9)):
            q = self.pan(r, hh)
            s = a[20:14 + q.shape[0] + 3, x + 2:x + q.shape[1] + 2]
            s[:] = np.where(np.isin(s, (81, 82, 83, 80, 49)), 87, s)
            lay(a, q, x, 14)
        st = tone(iron, edge(np.full((50, 60), .5), 0, 0, 60, 50, .3))  # the range
        st[0:3], st[3], st[4] = 101, 88, 6
        for x0, y0, x1, y1 in ((4, 8, 36, 40), (40, 8, 56, 22), (40, 26, 56, 40)):
            st[y0:y1, x0:x1] = tone(iron, panel(np.full((50, 60), .55), x0, y0, x1, y1))[y0:y1, x0:x1]
        st[12:14, 12:28], st[14, 12:28] = 161, 166
        st[30:32, 43:53], st[29, 45:51] = 161, 163
        st[11:20, 43:53] = 235
        st[12:19:2, 43:53], st[14:18, 45:51] = 216, 231
        st[11:20, 46], st[11:20, 49] = 110, 110
        st[42:44], st[44:] = 99, 108
        st[46:, 6:54] = 6
        lay(a, st, 2, 78)
        lay(a, self.ball(8, COPPER, .8), 4, 63)  # the kettle
        a[76:78, 7:20] = 74
        a[61:63, 11:15], a[60, 12:14] = 163, 161
        for i, (dx, dy) in enumerate(((17, 71), (18, 70), (19, 69), (20, 68), (21, 67), (21, 66), (22, 65))):
            a[dy:dy + 2, 2 + dx] = 62 if i % 2 else 60
        a[57, 8:18], a[58:64, 7], a[58:64, 18] = 109, 109, 109
        lay(a, TOASTER, 38, 68)
        d = wood(60, 116, 12, .4)  # the dresser
        for j, e in enumerate((-.2, -.34, -.14, .06, .24)):
            d[j] += e
        for x in (0, 57):
            edge(d, x, 5, x + 3, 116, .12)
        q = tone(OAK, d)
        q[5:58, 3:57] = tone(OAK, wood(54, 53, 13, .72, .04))
        q[5:7, 3:57] = 78
        for y0 in (29, 55):
            q[y0], q[y0 + 1], q[y0 + 2], q[y0 + 3:y0 + 5, 3:57] = 64, 67, 73, 78
        for x in (4, 21, 38):
            lay(q, self.plate(), x, 12)
        for x in (18, 31):
            lay(q, art(JUG, {"w": 81, "s": 88, "b": 198}), x, 41)
        for x in (5, 14, 30, 39, 48):
            lay(q, art(CUP, {"w": 81, "s": 88, "b": 198, "k": 104}), x, 34)
        for x in (4, 44):
            lay(q, self.plate(5), x, 44)
        q[58], q[59], q[60], q[61], q[62] = 62, 65, 67, 74, 77
        v = wood(60, 116, 12, .42)
        for x0 in (4, 31):
            panel(v, x0, 65, x0 + 25, 77)
            panel(v, x0, 81, x0 + 25, 109)
        v[79] += .2
        v[111], v[112] = v[111] + .2, v[112] - .2
        q[63:, 2:58] = tone(OAK, v)[63:, 2:58]
        for x, y in ((16, 71), (43, 71), (26, 94), (33, 94)):
            q[y - 1:y + 1, x - 1:x + 1] = [[160, 162], [163, 166]]
        q[115] = 79
        a[14:128, 126:128] = self.shade(a[14:128, 126:128], 8)
        return lay(a, q, 66, 12)

    # ---- the family pictures, 36 by 28 ----
    def pictures(self):
        """Breakfast by an old master, the puppy, a gentleman nobody remembers hanging, the steamboat, the bayou, Biscuit."""
        w, h = 36, 28
        def ground(wall, floor, at=20):
            y, x = np.mgrid[0:h, 0:w]
            a = tone(wall, .15 + .5 * np.hypot((x - 15) / 22, (y - 10) / 18))
            a[at:] = tone(floor, (.1 + .6 * (y[at:] - at) / (h - at)))
            return a
        still = ground([139, 141, 143, 237, 238, 239], [36, 39, 41, 44, 46])
        lay(still, np.kron(TOASTER, np.ones((2, 2), int)), 3, 4)
        lay(still, self.ball(4, [173, 176, 179, 182, 185, 188, 190]), 27, 16)
        lay(still, art("k.\n.k", {"k": 76}), 31, 14)
        pup = ground([153, 155, 156, 157, 158, 159], [66, 69, 71, 73, 76], 23)
        lay(pup, np.kron(art(PUPPY, PUPCOL)[:14], np.ones((2, 2), int)), 2, 0)
        gent = ground([166, 167, 234, 235, 45, 47], [166, 167, 235, 45, 47], 27)
        lay(gent, art(GENTLEMAN, {"k": 0, "h": 104, "H": 108, "r": 41, "w": 84, "g": 92, "G": 98, "d": 104, "R": 176, "y": 231, "W": 4, "m": 236, "b": 185}), 7, 1)
        ship = self.dusk(w, 17)
        ship = np.concatenate([ship, np.repeat(self.blend(((210, 110, 70), (150, 70, 70), (90, 44, 84), (60, 24, 84), (30, 10, 80), (14, 4, 70), (10, 2, 64), (8, 0, 60), (4, 0, 50), (0, 0, 45), (0, 0, 40)), w // 2), 2, 1)])
        lay(ship, self.far_trees(36, 8, 8, 122), 0, 10)
        lay(ship, art(STEAMER, {"w": 81, "s": 90, "k": 5, "K": 108, "r": 178, "R": 184, "y": 160, "m": 95, "M": 103, "d": 72, "o": 218}), 3, 3)
        bayou = self.sky()[8:64:2, 152:224:2]
        horse = ground([144, 146, 148, 149, 150, 151], [120, 122, 123, 124], 25)
        lay(horse, self.horse()[2:30], 0, 0)
        return still, pup, gent, ship, bayou, horse

    def cypress(self, h, r, seed, c=(126, 124)):
        """A bald cypress against the light: slim, wide at the water, its boughs in flat clouds with moss hanging down."""
        rng = np.random.default_rng(seed)
        w, m = 2 * r + 9, r + 4
        a = np.full((h, w), -1)
        j, i = np.mgrid[0:h, 0:w]
        half = .5 + h / 90 * j / h * 1.6 + h / 26 * np.clip((j / h - .74) / .26, 0, 1) ** 2.2
        bend = m + 1.4 * np.sin(j / h * 5 + seed)
        a[(abs(i - bend) < half) & (j > 3)] = c[0]
        a[(i - bend < -half + 1) & (i - bend > -half) & (j > h * .5)] = c[1]
        n = 5 + r // 4
        for k in range(n):
            q = k / (n - 1)
            side = 0 if k == 0 else 1 if k % 2 else -1
            reach = r * (.42 + .62 * np.sin(np.pi * (.12 + .8 * q)))
            y0, x0 = 3 + q * h * .6 + rng.uniform(-1, 1), m + side * reach * .56
            rx, ry = reach * (.62 if side else .8), 1.6 + r * .1 + rng.uniform(0, 1.2)
            for t in np.linspace(0, 1, 12):  # the bough
                a[min(h - 1, int(y0 + 2 + 3 * (1 - t))), int(m + (x0 - m) * t)] = c[0]
            top = ry * (1 + .5 * np.sin(i * 1.9 + k) + .3 * np.sin(i * .9 + 2 * k))
            d = abs(i - x0) / rx
            puff = (d < 1) & (j > y0 - top * np.sqrt(np.clip(1 - d ** 2, 0, 1))) & (j < y0 + 1.5 + .8 * np.sin(i * 1.3 + k))
            a[puff] = c[0]
            a[puff & (j < y0 - top * np.sqrt(np.clip(1 - d ** 2, 0, 1)) + 1.6)] = c[1]
            for x in range(int(x0 - rx), int(x0 + rx) + 1):
                if rng.random() < .55 and 0 <= x < w:
                    z = int(rng.integers(2, 3 + int(h * .11)))
                    a[int(y0) + 1:int(y0) + 1 + z, x] = c[0]
        return a

    # ---- the sky ----
    def sky(self):
        """Dusk over the bayou; 256 wide, goes round. The house is at home."""
        w, hz = 256, 98
        y, x = np.mgrid[0:hz, 0:w]
        mx, my = 188, 33
        dist = np.hypot((x - mx + 128) % 256 - 128, y - my)
        cloud = fuzz(w, 128, 24, 1.7, 41)[:hz] + .5 * fuzz(w, 128, 7, .9, 42)[:hz]
        lift = np.where(dist < 19, 3, np.where(dist < 24, 2, np.where(dist < 31, 1, 0)))
        lift = np.maximum(lift, np.where((cloud > .72) & (y > 12), 2, np.where((cloud > .5) & (y > 12), 1, 0)))
        stops = ((0, (0, 0, 38)), (.24, (2, 0, 74)), (.42, (52, 8, 90)), (.58, (124, 42, 84)), (.73, (196, 84, 64)), (.87, (240, 140, 76)), (1, (255, 206, 130)))
        rows = np.stack([np.interp(np.linspace(0, 1, hz), [s[0] for s in stops], [s[1][k] for s in stops]) for k in range(3)], 1)
        a = np.zeros((128, w), int)
        for k in range(4):
            a[:hz] = np.where(lift == k, self.blend(np.clip(rows + np.array((30, 13, 9)) * k, 0, 255), w), a[:hz])
        rng = np.random.default_rng(12)
        for _ in range(46):
            i, j = int(rng.integers(0, w)), int(rng.integers(0, 46) ** .97)
            if lift[j, i] == 0:
                a[j, i] = (4, 82, 90, 195)[int(rng.integers(0, 4))]
        lay(a, self.moon(14), mx - 14, my - 14)
        lay(a, self.far_trees(w, 30, 14, 240), 0, 74)
        lay(a, self.far_trees(w, 20, 24, 242), 0, 84)
        lay(a, self.manor(), 36, 40)
        for x0, h, r, n in ((-13, 92, 17, 1), (118, 70, 12, 5), (146, 56, 9, 3), (206, 84, 15, 4), (238, 60, 9, 8)):
            lay(a, self.cypress(h, r, n), x0, 103 - h)
        for j in range(99, 128):  # the water has it all again, darker and in ripples
            k = 98 - int((j - 98) * 1.9)
            a[j] = self.shade(np.roll(a[max(0, k)], int(round(1.6 * np.sin(j * 1.7)))), 7 + (j - 99) // 5)
            if j % 3 == 0:
                a[j] = self.shade(a[j], 5)
        for j in range(100, 128, 2):
            n = int(rng.integers(3, 12))
            i = mx - n // 2 + int(rng.integers(-3, 4))
            a[j, i:i + n] = (225, 51, 55)[int(rng.integers(0, 3))]
        return a

    def manor(self):
        """Wickmere's roofs, from the garden side, with somebody still up."""
        w, h = 84, 60
        def roofs(d, k):
            p = lambda *q: d.polygon([(int(u * k), int(v * k)) for u, v in q], fill=255)
            p((6, 60), (6, 34), (78, 34), (78, 60))
            p((2, 35), (14, 20), (70, 20), (82, 35))      # the big hipped roof
            p((14, 36), (24, 13), (34, 36))               # gables
            p((52, 36), (61, 15), (70, 36))
            p((37, 60), (37, 12), (49, 12), (49, 60))     # the turret
            p((34, 13), (43, -4), (52, 13))
            for u, v in ((17, 9), (72, 11), (56, 8)):     # chimneys
                p((u, 30), (u, v), (u + 4, v), (u + 4, 30))
                p((u - 1, v + 2), (u - 1, v), (u + 5, v), (u + 5, v + 2))
        m = shape(w, h, roofs)
        a = np.where(m, 243, -1)
        a[m & ~np.roll(m, 1, 0)] = 240
        for u, v, n, q in ((41, 18, 4, 5), (22, 26, 4, 5), (59, 27, 4, 5), (10, 40, 3, 7), (18, 40, 3, 7), (27, 40, 3, 7), (55, 40, 3, 7), (64, 40, 3, 7), (72, 40, 3, 7), (41, 30, 4, 6), (41, 44, 4, 8)):
            lit = u not in (18, 64, 72)
            a[v:v + q, u:u + n] = 161 if lit else 207
            if lit:
                a[v, u:u + n], a[v + q // 2, u:u + n] = 225, 164
        a[37:39, 4:80] = 241
        for u in range(6, 80, 8):  # the gallery's posts
            a[39:, u] = 241
        a[0:2, 43] = 243
        return a

    # ---- outdoors ----
    def siding(self, w=128, h=128):
        """White clapboards. Their seams are soft, or they would flicker far away."""
        g, rng = fuzz(w, h, 9, 1.2, 51), np.random.default_rng(5)
        y = np.arange(h) % 8
        v = np.array([.07, .1, .11, .12, .14, .16, .2, .28])[y][:, None] + .05 * g
        for j in range(0, h, 8):
            x = int(rng.integers(0, w))
            v[j + 1:j + 7, x] += .14  # where two boards meet
        return tone(WHITE, v)

    def shutters(self):
        """A lit window between green shutters, 76 by 82; somebody waits there."""
        a = np.full((82, 76), -1)
        a[2:80, 18:58] = 84
        a[0:4, 15:61], a[0, 15:61], a[4, 16:60] = 83, 80, 97
        a[76:80, 14:62], a[76, 14:62], a[80, 15:61] = 84, 80, 98
        y, x = np.mgrid[0:66, 0:32]
        glass = tone([164, 163, 162, 161, 161, 160, 160, 226, 226], 1 - np.hypot((x - 15.5) / 26, (y - 30) / 44))
        side = np.where(y < 40, 3 + 9.5 * np.sin(y / 40 * np.pi / 2), 12.5 - 3 * np.clip((y - 40) / 26, 0, 1))
        lace = abs(x - 15.5) > side
        glass[lace] = np.where((x + 2 * y) % 5 == 0, 86, np.where(abs(x - 15.5) > side + 1.2, 81, 80))[lace]
        lay(glass, art(WAITING, {"k": 76, "d": 78}), 17, 55)
        a[7:73, 22:54] = glass
        for j in (22, 38, 39, 40, 41, 57):
            a[j, 22:54] = 80 if j in (38, 22, 57) else 90 if j == 41 else 84
        a[7:73, 37:39] = [81, 88]
        a[7:73, 21], a[7, 22:54] = 98, 99
        for x0 in (0, 59):  # louvres
            q = np.full((76, 17), 122)
            for j in range(76):
                q[j, 3:14] = (119, 121, 125)[j % 3]
            for j0, j1 in ((0, 4), (36, 40), (72, 76)):
                q[j0:j1] = 121
                q[j0], q[j1 - 1] = 118, 124
            q[:, 0], q[:, 2], q[:, 14], q[:, 16] = 119, 124, 120, 125
            a[3:79, x0:x0 + 17] = q
        return a

    def leaves(self, w, h, n, seed, layers=((123, 124), (121, 123), (119, 122)), under=126):
        """Foliage, clipped: small leaves over small leaves, the topmost in the light."""
        rng = np.random.default_rng(seed)
        a = np.full((h, w), under)
        kinds = [art(t, {"a": 0, "b": 1}) for t in ("aa.\nabb\n.b.", ".aa\nbba\n.b.", "a.\nab\nbb", ".a\nba\nbb", "aab\n.bb")]
        for k, L in enumerate(layers):
            for _ in range(int(n * (1, .8, .42)[k])):
                q = kinds[int(rng.integers(0, 5))]
                lay(a, np.where(q < 0, -1, np.array(L)[q]), int(rng.integers(0, w)), int(rng.integers(0, h)))
        return a

    def hedge(self, h=128, top=True):
        """Clipped, with azaleas; without its top it can go on upwards."""
        a = self.leaves(64, h, 1500, 61)
        y = np.arange(h)[:, None]
        if top:  # cut flat, the evening on its top, dark feet
            lift = np.where(y < 3, 3, np.where(y < 7, 2, np.where(y < 16, 1, 0)))
            a = np.where(a >= 118, np.maximum(a - lift, 116), a)
            a[h - 26:] = self.shade(a[h - 26:], 5)
            a[h - 10:] = self.shade(a[h - 10:], 6)
        lump = fuzz(64, h, 5, 4, 63)
        a = np.where((lump > .45) & (a > 118) & (a < 124), a - 1, np.where(lump < -.5, self.shade(a, 5), a))
        near = np.median([np.roll(a, (j, i), (0, 1)) for j in (-1, 0, 1) for i in (-1, 0, 1)], 0).astype(int)
        a = np.where((a > 115) & (a < 128), np.clip(a, near - 1, near + 1), a)  # no leaf stands out alone: that would flicker far away
        for x, j in ((8, 22), (40, 34), (25, 52), (55, 63), (12, 82), (46, 96), (30, 14), (60, 104)):
            lay(a, art(AZALEA, {"p": 171, "P": 169, "d": 28}), x, j)
        return a

    def rubble(self, w=64, h=128, seed=71, moss=0.):
        """A garden wall of squared stones."""
        rng, g = np.random.default_rng(seed), fuzz(w, h, 1.5, 1.1, seed)
        a = np.full((h, w), 142)
        warm, grey = [128, 130, 132, 134, 136, 138, 140, 142], [88, 91, 94, 97, 100, 102, 104, 106]
        for j in range(0, h, 16):
            cuts = [int(c) for c in np.cumsum([int(rng.integers(13, 25)) for _ in range(9)]) if c < w - 11]
            x0 = int(rng.integers(0, w))
            for p, q in zip([0] + cuts, cuts + [w]):
                n = q - p - 1
                R, base = (warm, grey)[int(rng.random() < .42)], rng.uniform(.32, .52)
                v = base + .1 * np.roll(g, (int(rng.integers(0, h)), int(rng.integers(0, w))), (0, 1))[:15, :n]
                edge(v, 0, 0, n, 15, .24)
                edge(v, 1, 1, n - 1, 14, .08)
                b = tone(R, v)
                b[0, 0] = b[0, -1] = b[-1, 0] = b[-1, -1] = 142
                lay(a, b, x0 + p, j)
        if moss:
            m = fuzz(w, h, 5, 2.4, seed + 5) + .5 * fuzz(w, h, 1.2, 1.2, seed + 6) + np.where(np.arange(h) % 16 < 4, .5, -.1)[:, None]
            a = np.where(m > 1.25 - moss, np.where((m > 1.75 - moss), 121, 123), a)
            a = np.where((m > 1.1 - moss) & (m <= 1.25 - moss), 157, a)
        return a

    def boards(self, w=128, h=128, seed=81, R=WEATHERED, beam=True):
        """Weathered upright boards, and the beam they are nailed to."""
        v = np.zeros((h, w))
        rng, g = np.random.default_rng(seed), fuzz(w, h, .7, 17, seed) * .1 + fuzz(w, h, 2, 40, seed + 1) * .05
        for x in range(0, w, 16):
            v[:, x:x + 16] = rng.uniform(.36, .56) + g[:, x:x + 16]
            v[:, x] -= .16
            v[:, x + 14] += .14
            v[:, x + 15] += .5
            for _ in range(2):  # knots
                i, j = x + int(rng.integers(4, 11)), int(rng.integers(20, h - 6))
                v[j - 2:j + 3, i], v[j - 1:j + 2, i - 1:i + 2], v[j, i] = v[j, i] + .1, v[j, i] + .24, .95
        if beam:
            b = wood(w, 12, seed + 3, .34, .06, "h")
            b[0], b[1], b[10], b[11] = b[0] - .2, b[1] - .1, b[10] + .16, b[11] + .36
            v[:12] = b
            v[12:14] += .3
            v[14:16] += .12
            for x in range(7, w, 16):
                v[4:6, x:x + 2] = [[.9, .9], [.7, .95]]
        return tone(R, v)

    def stable(self):
        """A halter, a horseshoe, a lantern."""
        a = self.boards()
        for t, x, y in ((LANTERN, 98, 22), (HORSESHOE, 57, 24), (HALTER, 20, 22)):
            q = art(t, {"k": 5, "K": 106, "i": 98, "I": 88, "y": 160, "Y": 226, "o": 216, "g": 163, "l": 41, "L": 37, "d": 45, "r": 176})
            s = a[y + 1:y + q.shape[0] + 1, x + 1:x + q.shape[1] + 1]
            s[q >= 0] = self.shade(s[q >= 0], 10)
            lay(a, q, x, y)
        return a

    def horse(self):
        """Biscuit, from the front, 36 by 58."""
        w, h = 36, 58
        P = lambda pts: shape(w, h, lambda d, k: d.polygon([(u * k, v * k) for u, v in pts], fill=255))
        O = lambda x, y, rx, ry: shape(w, h, lambda d, k: d.ellipse(((x - rx) * k, (y - ry) * k, (x + rx) * k, (y + ry) * k), fill=255))
        y, x = np.mgrid[0:h, 0:w]
        bay = [60, 62, 64, 65, 67, 69, 71, 73, 75, 77]
        a = np.full((h, w), -1)
        neck = P(((8, 58), (6, 40), (9, 18), (27, 18), (30, 40), (28, 58)))
        a[neck] = tone([70, 72, 74, 76, 77, 78], .3 + .02 * (x - 6) + .006 * y)[neck]
        for q in (P(((9, 15), (7, 6), (9, 0), (13, 5), (15, 13))), P(((21, 13), (23, 5), (27, 0), (29, 6), (27, 15)))):
            a[q] = 68
        for q in (P(((10, 12), (9, 6), (10, 3), (12, 7), (13, 12))), P(((23, 12), (24, 7), (26, 3), (27, 6), (26, 12)))):
            a[q] = 77
        head = O(18, 20, 10, 10) | P(((8.3, 22), (27.7, 22), (24, 42), (12, 42))) | O(18, 45, 8, 8.5)
        v = .3 + .04 * abs(x - 17) + .012 * (x - 18) + .003 * y
        a[head] = tone(bay, v)[head]
        rim = head & ~(np.roll(head, 1, 1) & np.roll(head, -1, 1) & np.roll(head, -1, 0))
        a[rim] = 75
        nose = O(18, 47, 7, 6.2)
        a[nose] = tone([134, 136, 138, 140, 142, 237], .15 + .05 * abs(x - 17) + .02 * (y - 42))[nose]
        blaze = P(((16.4, 11), (19.6, 11), (21.4, 26), (20.4, 36), (22, 43), (14, 43), (15.6, 36), (14.6, 26)))
        a[blaze] = np.where(x > 18, 84, 80)[blaze]
        for q, s in ((O(10.6, 23.5, 2.4, 2.6), 9), (O(25.4, 23.5, 2.4, 2.6), 24)):  # kind eyes
            a[q] = 0
            a[22, s + 1], a[23, s + 1], a[25, s + 2] = 4, 90, 72
        a[20, 8:13], a[20, 23:28] = 76, 76
        for q in (O(14.4, 47, 1.5, 2), O(21.6, 47, 1.5, 2)):
            a[q] = 1
        a[52, 14:22], a[51, 13], a[51, 22] = 238, 238, 238
        lock = P(((13, 6), (23, 6), (21.5, 14), (20, 22), (18.4, 15), (16.4, 20), (15, 13)))
        a[lock] = np.where((x + y // 3) % 3 == 0, 77, 2)[lock]
        a[15:17, 8:15], a[15:17, 22:28] = np.array([37, 41])[:, None], np.array([37, 41])[:, None]  # the bridle
        a[36:39, 11:25] = np.array([35, 38, 42])[:, None]
        for j in range(17, 37):
            i = 8.4 + (j - 17) * .16
            a[j, int(i)], a[j, int(35.4 - i)] = 38, 42
        for i in (10, 24):
            a[36:39, i:i + 2] = np.array([160, 162, 165])[:, None]
        return a

    def stall(self):
        """Biscuit looks out over his door."""
        a = self.boards(64, 128, 83)
        a[12:68, 6:58] = tone([76, 77, 78, 79, 2, 1], .1 + np.linspace(0, .8, 56)[::-1, None] + .1 * fuzz(52, 56, 1, 9, 7))
        a[12:15, 6:58] = 1
        for x in (0, 58):  # posts
            v = wood(6, 128, 84 + x, .3)
            edge(v, 0, 0, 6, 128, .2)
            a[:, x:x + 6] = tone(OAK, v)
        v = wood(52, 62, 87, .42)
        for x in range(0, 52, 13):
            v[:, x], v[:, x + 12] = v[:, x] - .1, v[:, x + 12] + .3
        q = tone(OAK, v)
        cross = shape(52, 62, lambda d, k: (d.line((3 * k, 17 * k, 49 * k, 58 * k), fill=255, width=7 * k), d.line((49 * k, 17 * k, 3 * k, 58 * k), fill=255, width=7 * k)))
        up = cross & ~np.roll(cross, 1, 0)
        q[cross], q[up], q[cross & ~np.roll(cross, -1, 0)] = 66, 62, 75
        for y0, y1 in ((0, 14), (54, 62)):
            t = wood(52, y1 - y0, 88 + y0, .3, .05, "h")
            t[0], t[-1] = t[0] - .2, t[-1] + .4
            q[y0:y1] = tone(OAK, t)
        q[14:16] = np.where(q[14:16] > 0, self.shade(q[14:16], 8), 0)
        for y0 in (5, 57):  # strap hinges
            q[y0:y0 + 3, :10] = np.array([98, 104, 109])[:, None]
            q[y0 + 1, 2:9:3] = 88
        a[66:128, 6:58] = q
        lay(a, self.horse()[:54], 14, 16)
        t = np.full((9, 31), 163)
        t[0], t[-1], t[:, -1], t[4, 1], t[4, -2] = 160, 166, 165, 166, 166
        lay(t, write("BISCUIT", 79), 3, 2)
        return lay(a, t, 17, 71)

    def gate(self):
        """Between brick posts, the drive and the evening behind."""
        a = np.zeros((128, 128), int)
        a[:88] = self.dusk(128, 88)
        for i, j in ((36, 9), (70, 5), (91, 17), (50, 20), (27, 26), (84, 30)):
            a[j, i] = 4
        lay(a, self.far_trees(128, 18, 91, 242), 0, 80)
        lay(a, self.manor()[:54], 22, 42)
        y, x = np.mgrid[0:32, 0:128]
        lawn = tone([121, 122, 123, 124, 125], .1 + y / 40 + .12 * fuzz(128, 32, 3, .8, 92))
        drive = abs(x - 63.5) < 4 + y * 1.15
        a[96:] = np.where(drive, tone([132, 135, 137, 139, 141], .15 + y / 50 + .16 * fuzz(128, 32, 1.4, .7, 93)), lawn)
        iron = np.zeros((128, 128), bool)
        X = np.arange(128)
        top = 34 - (13 * np.cos((X - 63.5) / 43 * np.pi / 2)).round().astype(int)
        for i in range(24, 106, 8):
            for z in (0, 1):
                iron[top[i + z] - 8:122, i + z] = True
            iron[top[i] - 7:top[i] - 3, i - 1:i + 3] = True
            iron[top[i] - 10:top[i] - 7, i:i + 2] = True
        for i in range(20, 108):
            iron[top[i]:top[i] + 3, i] = True
            for j in (58, 59, 68, 69, 118, 119, 120):
                iron[j, i] = True
        for i in range(24, 104, 8):
            iron |= shape(128, 128, lambda d, k: d.ellipse(((i + 1.4) * k, 60 * k, (i + 8.6) * k, 68 * k), outline=255, width=int(1.3 * k)), cut=.4)
        iron[:, 63:65] |= (np.arange(128) > 20)[:, None] & (np.arange(128) < 122)[:, None]
        a[iron] = 5
        a[iron & ~np.roll(iron, 1, 1)] = 104
        a[iron & ~np.roll(iron, 1, 0)] = 96
        lay(a, self.medal(), 52, 78)
        for x0 in (0, 108):
            p = self.brick(32, 128, 95)[:, :20]
            p[:, 0], p[:, 18:] = 64, self.shade(p[:, 18:], 10)
            p[:9], p[9:16] = -1, tone(STONE, np.linspace(.05, .5, 7))[:, None]
            p[16:18] = self.shade(p[16:18], 12)
            p[120:] = tone(STONE, np.linspace(.2, .6, 8))[:, None]
            lay(p, self.ball(4.4, STONE[:14]), 5, 0)
            lay(a, p, x0, 0)
        return a

    def medal(self):
        """The W of the house, in gilt."""
        y, x = np.mgrid[-11:12, -11:12]
        d = np.hypot(x, y)
        a = np.where(d < 11.4, 163, -1)
        a[(d < 11.4) & (y - x * .3 < -4)] = 161
        a[(d < 11.4) & (y > 6)] = 165
        a[d < 9] = 43
        return lay(a, art(W, {"#": 161}), 5, 7)

    # ---- doors: whole when 128 high, and still a door when only the lower 72 rows show ----
    def fanlight(self, w, h, R):
        """An arched window of coloured glass over a door."""
        y, x = np.mgrid[0:h, 0:w]
        cx, cy = (w - 1) / 2, h - 5
        rx, ry = w / 2 - 7, h - 9
        d, t = np.hypot((x - cx) / rx, (y - cy) / ry), np.degrees(np.arctan2(cy - y, (x - cx) * ry / rx))
        v = wood(w, h, 101, .42)
        ring = lambda q, n: abs(d - q) < n / max(rx, ry)
        v[(d > 1) & (d < 1.13) & (y <= cy)] -= .2
        v[(d > 1.13) & (d < 1.2) & (y <= cy)] += .24
        a = tone(R, v)
        n = 9 if w > 64 else 5
        k = np.clip((t / 180 * n).astype(int), 0, n - 1)
        glass = np.array([161, 119, 26, 81, 163, 81, 26, 119, 161] if n == 9 else [161, 119, 81, 26, 163])[k]
        glow = np.array([225, 117, 24, 80, 161, 80, 24, 117, 225] if n == 9 else [225, 117, 80, 24, 161])[k]
        pane = (d < 1) & (y <= cy)
        a[pane] = np.where((d > .5) & (d < .74), glow, glass)[pane]
        a[pane & (d < .34)] = 160
        a[pane & (d < .22)] = 226
        lead = pane & (ring(.34, .7) | ring(.97, .8) | ((abs((t / 180 * n) % 1 - .5) > .5 - .055 / np.maximum(d, .2)) & (d > .34)))
        a[lead] = 79
        a[cy + 1:cy + 3, 6:w - 6] = [[64], [74]]
        return a

    def leaf(self, w, h, R, seed, knob, base=.42):
        """One leaf of a panelled door; knob: the side its handle is on (1 right, -1 left)."""
        v = wood(w, h, seed, base)
        edge(v, 0, 0, w, h, .14)
        mid = h * 52 // 100
        for x0, x1 in ((6, w // 2 - 2), (w // 2 + 2, w - 6)) if w > 48 else ((7, w - 7),):
            panel(v, x0, 6, x1, mid - 6)
            panel(v, x0, mid + 5, x1, h - 13)
        a = tone(R, v)
        a[h - 9:h - 1, 2:w - 2] = np.array([160, 162, 162, 163, 163, 163, 164, 166])[:, None]  # brass to be kicked
        a[h - 8:h - 1, 4:w - 3:9] = 164
        x = w - 6 if knob > 0 else 2
        a[mid - 9:mid + 5, x:x + 4] = np.array([162, 161, 163, 165])[None]
        a[mid - 9, x:x + 4], a[mid + 4, x:x + 4], a[mid + 1, x + 1:x + 3] = 160, 166, 79
        lay(a, self.ball(2.6, BRASS[:9]), x - 1, mid - 7)
        return a

    def door(self, w=128, h=128, R=OAK, seed=111, base=.42):
        """Fanlight, beam, and one leaf or two; the lower h rows of it."""
        a = np.zeros((128, w), int)
        a[:48] = self.fanlight(w, 48, R)
        v = wood(w, 8, seed, base - .1, .05, "h")
        for j, d in enumerate((-.22, -.32, -.1, 0, .06, .12, .24, .42)):
            v[j] += d
        a[48:56] = tone(R, v)
        if w > 64:
            a[56:] = np.concatenate([self.leaf(w // 2, 72, R, seed + 1, 1, base), self.leaf(w // 2, 72, R, seed + 2, -1, base)], 1)
            a[56:, w // 2 - 1:w // 2 + 1] = [79, R[1]]
        else:
            a[56:, 4:w - 4] = self.leaf(w - 8, 72, R, seed + 1, 1, base)
            for x in (0, w - 4):
                t = wood(4, 72, seed + 5 + x, base - .08)
                edge(t, 0, 0, 4, 72, .16)
                a[56:, x:x + 4] = tone(R, t)
        a[56] = self.shade(a[56], 14)
        return a[128 - h:]

    def barn_door(self):
        """Two leaves of boards, a white cross on each."""
        a = self.boards(128, 128, 85, OAK[4:], beam=False)
        for x0 in (0, 64):
            white = shape(64, 72, lambda d, k: (d.rectangle((0, 0, 64 * k, 72 * k), outline=255, width=6 * k), d.line((3 * k, 3 * k, 61 * k, 69 * k), fill=255, width=6 * k), d.line((61 * k, 3 * k, 3 * k, 69 * k), fill=255, width=6 * k)))
            q = np.full((72, 64), -1)
            q[white] = tone(WHITE, .16 + .06 * fuzz(64, 72, 2, 3, 121 + x0))[white]
            q[white & ~np.roll(white, 1, 0)] = 80
            q[white & ~np.roll(white, -1, 0)] = 97
            q[0], q[71], q[:, 0], q[:, 63] = 80, 100, 82, 98
            s = a[57:128, x0:x0 + 64]
            s[white[:71] & (q[1:] < 0)] = 78
            hole = np.roll(white, 1, 0) & ~white
            a[56:, x0:x0 + 64][hole] = 78
            lay(a, q, x0, 56)
        a[56:, 63:65] = 79
        a[44:49] = np.array([98, 104, 107, 109, 111])[:, None]  # the rail it hangs on
        for x in (10, 48, 74, 112):
            a[42:58, x:x + 5] = np.array([98, 104, 106, 108, 111])[None]
            a[53:55, x + 1:x + 4] = 90
        for x in (54, 69):
            a[88:102, x:x + 4] = np.array([98, 104, 107, 110])[None]
            a[91:99, x + 1:x + 3] = 6
        a[36:42] = tone(OAK, wood(128, 6, 122, .5, .06, "h") + np.array([-.24, -.1, 0, .04, .14, .4])[:, None])
        return lay(a, art(HORSESHOE, {"K": 106, "i": 98, "I": 88})[::-1], 57, 16)

    def trim(self, w=16, R=WALNUT, base=.4):
        """A post of dark wood with a bead down the middle."""
        v = wood(w, 128, 131, base)
        for x in range(0, w, 16):
            v[:, x] -= .2
            v[:, x + 1] -= .06
            v[:, x + 5], v[:, x + 6], v[:, x + 7:x + 9], v[:, x + 9], v[:, x + 10] = v[:, x + 5] + .3, v[:, x + 6] - .24, v[:, x + 7:x + 9] - .1, v[:, x + 9] + .1, v[:, x + 10] - .1
            v[:, x + 14] += .1
            v[:, x + 15] += .34
        return tone(R, v)

    def riser(self, w, h, R=OAK, base=.5, seed=141):
        """The front of a step, its nose in the light."""
        v = wood(w, h, seed, base, .05, "h")
        v[0], v[1], v[2], v[3] = v[0] - .42, v[1] - .24, v[2] + .1, v[3] + .3
        v[-1] += .2
        return tone(R, v)

    def sign(self):
        """Brass, for the gate post."""
        y, x = np.mgrid[0:32, 0:64]
        a = tone([161, 162, 162, 163, 163, 164], .1 + y / 38 + .1 * np.sin((x + y) / 9))
        for n, (c, d) in enumerate(((160, 166), (162, 165), (166, 160))):
            m = 31 - n
            a[n, n:64 - n], a[m, n:64 - n], a[n:32 - n, n], a[n:32 - n, 63 - n] = c, d, c, d
        for i, j in ((5, 5), (57, 5), (5, 25), (57, 25)):
            a[j:j + 2, i:i + 2] = [[160, 165], [165, 79]]
        q = write("WICKMERE", 79, SERIF)
        lay(a, np.where(q >= 0, 160, -1), (64 - q.shape[1]) // 2, 12)
        return lay(a, q, (64 - q.shape[1]) // 2, 11)

    # ---- floors and ceilings, 64 by 64, seamless ----
    def parquet(self, R=OAK, seed=201, base=.42):
        """Herringbone, planks 32 by 8."""
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:64, 0:64]
        i, j = x // 8, y // 8
        s = (i - j) % 8
        flat = s < 4
        name = np.where(flat, j * 8 + (i - s) % 8, 64 + i * 8 + (j - (7 - s)) % 8)
        v = base + rng.uniform(-.13, .13, 128)[name] + np.where(flat, fuzz(64, 64, 9, .8, seed), fuzz(64, 64, .8, 9, seed + 1)) * .07
        side, end = np.where(flat, y % 8, x % 8), np.where(flat, s * 8 + x % 8, (7 - s) * 8 + y % 8)
        v[side == 7] += .22
        v[side == 0] -= .07
        v[end == 31] += .2
        return tone(R, v)

    def weave(self, sets, seed=211, k=2, joint=.24, base=.42, by=.12, wear=.05):
        """Squares of k strips, one lying, one standing: garden bricks, or old parquet. sets: the colours a strip may have."""
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:64, 0:64]
        flat = (x // 16 + y // 16) % 2 == 0
        t = 16 // k
        name = (y // 16 * 4 + x // 16) * k + np.where(flat, y, x) % 16 // t
        v = base + rng.uniform(-by, by, 16 * k)[name] + fuzz(64, 64, 1.6, 1.6, seed) * wear
        v[np.where(flat, y, x) % t == t - 1] += joint
        v[np.where(flat, x, y) % 16 == 15] += joint
        v[np.where(flat, y, x) % t == 0] -= .07
        return np.choose(rng.integers(0, len(sets), 16 * k)[name], [tone(R, v) for R in sets])

    def planks(self, R=OAK, seed=221, base=.46, nails=True):
        """Boards 16 wide."""
        rng, g = np.random.default_rng(seed), fuzz(64, 64, 11, .8, seed) * .08
        v = np.zeros((64, 64))
        for j in range(0, 64, 16):
            cut = int(rng.integers(0, 64))
            b = np.where(np.arange(64) < cut, *(rng.uniform(base - .1, base + .1, 2)))
            v[j:j + 16] = b[None] + g[j:j + 16]
            v[j] -= .1
            v[j + 15] += .32
            v[j:j + 15, cut] += .3
            if nails:
                for i in (cut - 3, cut + 3):
                    v[j + 3, i % 64] += .4
                    v[j + 11, i % 64] += .4
        return tone(R, v)

    def carpet(self, red=42, blue=206):
        """Persian: a medallion in the middle, another over the corners."""
        q = np.arange(32) + .5
        u, v = np.meshgrid(q[::-1], q[::-1])  # one quarter, the rest is its mirror
        step = lambda a, b: a // 2 * 2 + b // 2 * 2
        s, t = step(u, v), step(32 - u, 32 - v)
        a = np.full((32, 32), red)
        for m, rings in ((s, ((24, 162), (22, blue), (16, 164), (14, red), (10, 131), (8, blue), (4, 162), (2, red))), (t, ((22, 131), (20, red - 2), (14, 163), (12, blue), (6, 27), (4, 163), (2, blue)))):
            for n, c in rings:
                a[m < n] = c
        for x, y, c in ((26, 4, 131), (4, 26, 131), (28, 9, 163), (9, 28, 163), (17, 13, 163), (13, 17, 163)):  # little flowers
            d = abs(u - x) + abs(v - y)
            a[(d < 3) & np.isin(a, (red, red - 2))] = c
            a[d < 1.2] = blue
        a[(abs(u - v) < 1) & (s > 24) & (t > 22)] = 163
        a = np.concatenate([a, a[:, ::-1]], 1)
        a = np.concatenate([a, a[::-1]])
        pile = (np.arange(64)[:, None] % 2 == 1) & (fuzz(64, 64, 3, 1, 231) > .2)  # the nap, worn a little
        return np.where(pile, self.shade(a, 3), a)

    def checks(self):
        """Black and white marble, 32 to a square."""
        y, x = np.mgrid[0:64, 0:64]
        a, b = (abs(fuzz(64, 64, 6, 6, k) + .4 * fuzz(64, 64, 2, 2, k + 1)) for k in (241, 245))
        white = tone([80, 81, 82, 83, 85, 88, 92], .22 + .06 * fuzz(64, 64, 8, 8, 249) + .34 * (a < .05) + .16 * (a < .12))
        black = tone([98, 102, 105, 107, 109, 110, 111, 7], .6 + .06 * fuzz(64, 64, 8, 8, 250) - .24 * (b < .05) - .12 * (b < .12))
        out = np.where((x // 32 + y // 32) % 2 == 0, white, black)
        out[(x % 32 == 31) | (y % 32 == 31)] = 100
        out[((x % 32 == 0) | (y % 32 == 0)) & (out < 98)] = 80
        return out

    def octagons(self):
        """Cream tiles with small blue ones between their corners."""
        y, x = np.mgrid[0:64, 0:64]
        u, v = np.minimum(x % 16, 15 - x % 16), np.minimum(y % 16, 15 - y % 16)
        a = tone([81, 82, 83, 84, 86], .4 + .5 * np.random.default_rng(251).uniform(-.6, .6, (4, 4)).repeat(16, 0).repeat(16, 1))
        a[(x % 16 == 0) | (y % 16 == 0) | (u + v < 6)] = 92
        a[u + v < 5], a[u + v < 3] = 203, 198
        return a

    def hexagons(self, R=(63, 65, 66, 67, 68, 69, 70, 72, 74, 76)):
        """Six-sided clay tiles, 16 wide."""
        y, x = np.mgrid[0:64, 0:64].astype(float)
        best, who = np.full((2, 64, 64), 1e9), np.zeros((64, 64), int)
        for j in range(-1, 5):
            for i in range(-1, 5):
                cx, cy = 16 * i + 8 * (j % 2), 16 * j
                dx, dy = abs(x - cx), abs(y - cy) * 1.08
                d = np.maximum(dx, dx * .5 + dy * .866)
                near = d < best[0]
                best[1] = np.where(near, best[0], np.minimum(best[1], d))
                best[0] = np.where(near, d, best[0])
                who = np.where(near, i % 4 * 4 + j % 4, who)
        v = np.random.default_rng(261).uniform(.28, .5, 16)[who] + .07 * fuzz(64, 64, 2, 2, 262)
        v[best[1] - best[0] < 1.4] = .95
        return tone(R, v)

    def flags(self, seed=271):
        """Big worn flagstones."""
        rng, g = np.random.default_rng(seed), fuzz(64, 64, 2.4, 2.4, seed)
        a = np.full((64, 64), 142)
        for y0, h, cuts in ((0, 22, (0, 27, 64)), (22, 18, (0, 40, 64)), (40, 24, (0, 21, 44, 64))):
            off = int(rng.integers(0, 64))
            for p, q in zip(cuts, cuts[1:]):
                n = q - p - 1
                v = rng.uniform(.3, .48) + .1 * np.roll(g, int(rng.integers(0, 64)), 1)[:h - 1, :n]
                edge(v, 0, 0, n, h - 1, .12)
                R = [130, 132, 133, 135, 136, 138, 140, 142] if rng.random() < .62 else [90, 93, 95, 97, 99, 101, 103, 105]
                lay(a, tone(R, v), off + p, y0)
        return a

    def lawn(self):
        """Mown, with a few daisies."""
        g = fuzz(64, 64, 7, 7, 281) * .5 + fuzz(64, 64, .8, 1.5, 282) * .55
        a = tone([120, 121, 122, 122, 123, 124], .5 + .3 * g)
        rng = np.random.default_rng(283)
        for _ in range(34):  # blades
            lay(a, art("b\nc", {"b": 119, "c": 121}), *(int(k) for k in rng.integers(0, 64, 2)))
        for x, y in ((9, 13), (39, 50), (52, 22)):
            lay(a, art(".w.\nwyw\n.w.", {"w": 82, "y": 162}), x, y)
        return a

    def pebbles(self, R=(131, 132, 133, 134, 135, 136, 137, 138, 139), n=420, seed=291):
        """A garden path."""
        rng = np.random.default_rng(seed)
        a = np.full((64, 64), R[-1])
        for _ in range(n):
            q = self.ball(rng.uniform(1.4, 3.2), R[:-1], rng.uniform(.65, 1))
            lay(a, q, *(int(k) for k in rng.integers(0, 64, 2)))
        return a

    def straw(self, seed=301, n=560):
        """Hay, the last of it on top."""
        rng = np.random.default_rng(seed)
        a = np.full((64, 64), 147)
        for k in range(n):
            t, m = rng.uniform(0, np.pi), int(rng.integers(5, 13))
            c = ((148, 149), (146, 148), (164, 147), (145, 164), (163, 145), (162, 163))[min(5, int(k / n * 5 + rng.uniform(0, .8)))]
            x, y = rng.integers(0, 64, 2)
            for i in range(m):
                a[int(y + i * np.sin(t)) % 64, int(x + i * np.cos(t)) % 64] = c[i % 7 == 5]
        return a

    def earth(self, hoofs=True):
        """Bare ground; Biscuit was here."""
        g = fuzz(64, 64, 4, 4, 311) * .5 + fuzz(64, 64, 1.1, 1.1, 312) * .5
        a = tone([68, 70, 71, 72, 73, 74, 75, 76, 77], .45 + .26 * g)
        rng = np.random.default_rng(313)
        for _ in range(26):
            lay(a, art("ab\ncc", {"a": 134, "b": 138, "c": 76}), *(int(k) for k in rng.integers(0, 64, 2)))
        if hoofs:
            for x, y in ((8, 10), (24, 40), (43, 20), (54, 50)):
                lay(a, art(".kk.kk.\nkk...kk\nk.....k\nk.....k\nkk...kk\n.kl.lk.", {"k": 77, "l": 70}), x, y)
        return a

    def coffers(self, base=.5):
        """Sunk panels between beams, seen from below."""
        v = np.full((32, 32), base - .12)
        v[5:27, 5:27] = base + .2
        edge(v, 5, 5, 27, 27, -.24)
        edge(v, 6, 6, 26, 26, .14)
        v[0] += .22
        v[:, 0] += .22
        edge(v, 11, 11, 21, 21, .12)
        v[14:18, 14:18] -= .2
        return tone(OAK, np.tile(v, (2, 2)) + fuzz(64, 64, .8, 10, 321) * .06)

    def plaster(self):
        """White, with a small moulding round every square."""
        v = .3 + .05 * fuzz(64, 64, 9, 9, 331)
        edge(v, 0, 0, 64, 64, .1)
        edge(v, 3, 3, 61, 61, -.16)
        edge(v, 4, 4, 60, 60, .1)
        for x in (10, 53):
            for y in (10, 53):
                v[y - 1:y + 2, x], v[y, x - 1:x + 2] = .16, .16
                v[y + 1, x + 1] = .5
        for i in (9, 54):
            v[i, 14:50] += .14
            v[14:50, i] += .14
        return tone([82, 84, 86, 88, 90, 92, 94, 96, 98], v)

    def tin(self, R=(152, 153, 154, 155, 156, 157, 158, 159)):
        """A pressed-tin ceiling, painted sage."""
        y, x = np.mgrid[0:32, 0:32] - 15.5
        d, t = np.hypot(x, y), np.arctan2(y, x)
        v = np.full((32, 32), .5)
        edge(v, 0, 0, 32, 32, .2)
        edge(v, 2, 2, 30, 30, -.24)
        petal = 9.5 + 3.2 * np.cos(8 * t)
        lit = (x + y) / 30
        v[d < petal] = .38 + lit[d < petal]
        v[abs(d - petal) < .8] = .72 + lit[abs(d - petal) < .8] * .6
        v[d < 3.6] = .2 + lit[d < 3.6] * 2
        for cx in (-12, 12):
            for cy in (-12, 12):
                q = np.hypot(x - cx, y - cy)
                v[q < 2.6] = .34 + (x + y - cx - cy)[q < 2.6] * .13
        return np.tile(tone(R, v), (2, 2))

    def lamps(self, under, kind):
        """Lights in a ceiling: 4 globes, a lantern, a dome of coloured glass, a skylight, a red lamp."""
        a = under.copy()
        y, x = np.mgrid[0:64, 0:64]
        if kind == 4:
            for cx in (16, 48):
                for cy in (16, 48):
                    d = np.hypot(x - cx, y - cy)
                    for r, c in ((8.4, 166), (7.6, 162), (6.6, 164), (5.8, 160), (4.6, 226), (2.6, 4)):
                        a[d < r] = c
            return a
        d = np.hypot(x - 31.5, y - 31.5)
        t = (np.degrees(np.arctan2(y - 31.5, x - 31.5)) + 360) % 360
        if kind == "lantern":
            s = abs(x - 31.5) + abs(y - 31.5)
            for r, c in ((23, 166), (21, 161), (19, 164), (17.5, 160), (13, 225), (7, 4)):
                a[s < r] = c
            a[(abs(abs(x - 31.5) - abs(y - 31.5)) < 1) & (s < 18) & (s > 5)] = 163
        elif kind == "dome":
            k = (t // 30).astype(int) % 2
            for r, c, e in ((29, 166, 166), (27.6, 162, 162), (26, 206, 203), (18, 118, 163), (10, 26, 81), (4, 226, 226)):
                a[d < r] = np.where(k == 0, c, e)[d < r]
            for r in (26, 18, 10):
                a[abs(d - r) < .8] = 79
            a[(t % 30 < 60 / np.maximum(d, 1)) & (d < 26) & (d > 4)] = 79
        elif kind == "skylight":
            m = np.maximum(abs(x - 31.5), abs(y - 31.5))
            a[m < 20], a[m < 18] = 82, 98
            a[(m < 17)] = tone([225, 226, 160, 161, 162], d / 26)[m < 17]
            a[((abs(x - 31.5) < 1) | (abs(y - 31.5) < 1)) & (m < 17)] = 84
        elif kind == "red":
            for r, c in ((25, 166), (23, 162), (21, 185), (17, 179), (12, 175), (6, 170)):
                a[np.maximum(abs(x - 31.5), abs(y - 31.5) * 1.8) < r] = c
        return a

    def pond(self, f):
        """Green water with lily pads, one of three pictures that follow each other."""
        t = 2 * np.pi * f / 3
        wave = lambda sx, sy, k: fuzz(64, 64, sx, sy, k) * np.cos(t) + fuzz(64, 64, sx, sy, k + 1) * np.sin(t)
        a = tone([122, 123, 124, 125, 126], .5 + .22 * fuzz(64, 64, 10, 7, 341) + .12 * wave(6, 3, 342))
        g = wave(4.5, .9, 344)
        a[g < -.72], a[g > .78], a[g > 1.02] = 240, 121, 119
        j, i = np.mgrid[-10:11, -10:11]
        d, q = np.hypot(i, j * 1.12), np.arctan2(j, i)
        for x, y, r, n in ((14, 15, 8, .6), (29, 23, 5.4, 2.5), (47, 47, 8.6, 4.), (33, 56, 5, 5.5), (57, 7, 4.6, 1.7)):
            turn = (q - n) % (2 * np.pi)
            on = (d < r) & ~((turn < .5) & (d > 1.2))
            lay(a, np.where(on, 126, -1), x - 9, y - 8)
            p = np.where(on, 119, -1)
            p[on & (turn % 1.05 < .13)] = 121
            p[on & (d > r - 1.1)] = 117
            p[on & (d > r - 1.1) & (i + j > 0)] = 122
            lay(a, p, x - 10, y - 10)
        lay(a, art(LILY, {"p": 171, "P": 169, "w": 4, "y": 161, "d": 27}), 42, 43)
        return a

    def velvet(self, R=(37, 38, 40, 41, 43), gold=164, sign=FLEUR):
        """Carpet of one colour with small gilt figures."""
        a = tone(R, .5 + .2 * fuzz(64, 64, 3, 1.2, 351) + .12 * (np.arange(64) % 2)[:, None])
        q = art(sign, {"#": gold, "b": gold})
        for x, y in ((0, 0), (32, 32)):
            lay(a, q, x + 16 - q.shape[1] // 2, y + 16 - q.shape[0] // 2)
        return a

    def monogram(self):
        """The same W on a blue carpet."""
        a = self.velvet((204, 205, 206, 207), 205, SPRIG)
        y, x = np.mgrid[0:64, 0:64] - 31.5
        d = np.hypot(x, y)
        a[d < 28], a[d < 26.5], a[d < 24], a[d < 22.8] = 163, 206, 164, 207
        return lay(a, np.kron(art(W, {"#": 162}), np.ones((3, 3), int)), 14, 19)

    def desk(self, turn=0):
        """The top of a writing desk: blotter, letters, ink, a lamp, and tea."""
        a = np.pad(self.planks(OAK[3:], 361, .4, False)[3:61, 3:61], 3, constant_values=72)
        a[14:52, 12:52], a[15:51, 13:51] = 163, tone([121, 122, 123, 124], .5 + .3 * fuzz(38, 36, 4, 4, 362))
        for x, y, w, h, c in ((18, 20, 17, 22, 81), (31, 25, 14, 18, 49), (22, 17, 13, 9, 83)):
            a[y + 1:y + h + 1, x + 1:x + w + 1] = 125
            a[y:y + h, x:x + w] = c
            a[y + 3:y + h - 2:3, x + 2:x + w - 2] = 98
        a[28:32, 36:40] = 178  # sealing wax
        y, x = np.mgrid[0:64, 0:64]
        for cx, cy, rings in ((54, 10, ((7, 166), (6, 118), (4.4, 114), (2.4, 226))), (8, 9, ((4.6, 200), (3.6, 81), (2.6, 70))), (55, 54, ((4, 5), (2.4, 206)))):
            d = np.hypot(x - cx, y - cy)
            for r, c in rings:
                a[d < r] = c
        for i in range(12):  # a quill
            a[53 - i, 52 - i // 2] = 82
            a[53 - i, 51 - i // 2] = 88
        return np.rot90(a, turn).copy()

    def grate(self, turn=0):
        """An iron grating in the floor, warm air comes up."""
        y, x = np.mgrid[0:64, 0:64]
        a = np.full((64, 64), 7)
        u, v = x % 32, y
        bar = (u % 6 < 2) | (v % 16 < 2)
        a[bar] = 104
        a[(u % 6 == 1) & bar], a[(v % 16 == 1) & bar] = 109, 109
        rim = (u < 3) | (u > 28) | (v < 3) | (v > 60)
        a[rim] = 165
        a[(u == 0) | (v == 0)], a[(u == 31) | (v == 63) | (((u == 2) | (v == 2)) & rim)] = 163, 167
        return np.rot90(a, turn).copy()

    def glass_roof(self):
        """The roof of the winter garden, with the evening above it."""
        y, x = np.mgrid[0:64, 0:64]
        g = fuzz(64, 64, 9, 5, 371) + .4 * fuzz(64, 64, 2.5, 1.5, 372)
        a = tone([206, 207, 240, 241, 242, 243], .5 - .28 * g)
        for j, i in ((9, 22), (40, 11), (52, 47), (22, 53)):
            a[j, i] = 90
        a[((x - y) % 32 < 2) & (y % 32 > 4) & (y % 32 < 16)] = 205
        a[(x % 16 < 2)], a[x % 16 == 1] = 96, 104
        a[(y % 32 < 3)], a[y % 32 == 0], a[y % 32 == 2] = 92, 86, 104
        return a

    def mosaic(self):
        """128 by 128 of marble in front of the way out: what everybody here lives for."""
        y, x = np.mgrid[0:128, 0:128] - 63.5
        d, t = np.hypot(x, y), np.arctan2(y, x)
        g = fuzz(128, 128, 3, 3, 381)
        a = tone([128, 130, 131, 133, 135], .5 + .2 * g)
        star = d < 61 / (1 + 1.5 * abs(((t / (np.pi / 4) + .5) % 1) - .5) * 2)
        a[star] = np.where((t / (np.pi / 8)).astype(int) % 2 == 0, 163, 166)[star]
        small = d < 50 / (1 + 1.2 * abs(((t / (np.pi / 4)) % 1) - .5) * 2)
        a[small & ~star] = 41
        for r, c in ((40, 79), (38.5, 81), (36.5, 206), (33.5, 81), (32.4, 79)):
            a[d < r] = c
        a[(d < 36.5) & (d > 33.5) & ((t / (np.pi / 24)).astype(int) % 2 == 0)] = 162
        a[d < 31.4] = tone([120, 121, 122, 123], .5 + .2 * g)[d < 31.4]
        lay(a, np.kron(TOASTER, np.ones((4, 4), int)), 38, 42)
        a[((x % 8 < 1) | (y % 8 < 1)) & (d > 62)] = 138
        return a

    # ---- what the old levels need besides ----
    def room(self, paper=None, R=OAK, base=.5, seed=401):
        """Most walls of the old levels show their top 72 rows, so those are a whole wall already; below, tall panelling for the high rooms."""
        v = wood(64, 128, seed, base)
        for j, d in ((47, -.28), (48, -.1), (49, -.06), (50, .16), (51, .3), (67, .14), (68, -.26), (69, -.04), (71, .24), (72, -.2), (73, -.05), (74, .1), (75, .22), (119, .14), (120, -.26), (126, .1), (127, .34)):
            v[j] += d
        for x in (0, 32):
            panel(v, x + 4, 53, x + 28, 66)
            panel(v, x + 4, 78, x + 28, 117)
            if not paper:
                panel(v, x + 4, 11, x + 28, 44)
            v[52:, x] += .16
        a = tone(R, v)
        if paper:
            a[:47] = paper(47)
        return self.cornice(a)

    def ivy(self):
        """Old brick that the garden is taking back."""
        a = self.brick(64, 128, 411)
        where = fuzz(64, 128, 6, 8, 412) + .5 * fuzz(64, 128, 2.2, 2.2, 413) > -.12
        rng = np.random.default_rng(414)
        kinds = [art(t, {"a": 0, "b": 1, "c": 2}) for t in ("..a..\naabaa\nabbba\n.bcb.\n..c..", ".a.a.\naabab\nabbbc\n.bbc.\n..c..", "..aa.\naabb.\nabbbc\n..bc.")]
        a = np.where(where, np.where(np.roll(where, 1, 0), 125, 126), np.where(np.roll(where, 2, 0), self.shade(a, 10), a))
        for L, n in (((122, 123, 125), 260), ((120, 122, 124), 230), ((118, 120, 123), 90)):
            for _ in range(n):
                x, y = (int(k) for k in rng.integers(0, (64, 128)))
                if where[y, x]:
                    q = kinds[int(rng.integers(0, 3))]
                    lay(a, np.where(q < 0, -1, np.array(L)[q]), x - 2, y - 2)
        return a

    def cobble(self, w=64, h=128, nx=5, ny=10, seed=421, sets=((88, 92, 96, 99, 102, 104, 106, 108), (129, 131, 133, 135, 137, 139, 141, 143), (131, 134, 137, 139, 141, 143, 237, 238))):
        """Round stones out of the field, in mortar."""
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:h, 0:w].astype(float)
        cx = np.array([[(i + .5 * (j % 2) + rng.uniform(-.2, .2)) * w / nx for i in range(nx)] for j in range(ny)]).ravel()
        cy = np.array([[(j + rng.uniform(-.2, .2)) * h / ny for i in range(nx)] for j in range(ny)]).ravel()
        dx = (x[..., None] - cx + w / 2) % w - w / 2
        dy = (y[..., None] - cy + h / 2) % h - h / 2
        d = np.hypot(dx, dy * 1.08)
        o = np.argsort(d, -1)
        n, d1, d2 = o[..., 0], *(np.take_along_axis(d, o[..., k:k + 1], -1)[..., 0] for k in (0, 1))
        up = np.take_along_axis(dy, n[..., None], -1)[..., 0]
        left = np.take_along_axis(dx, n[..., None], -1)[..., 0]
        v = rng.uniform(.3, .5, len(cx))[n] + up * .034 + left * .012 + .06 * fuzz(w, h, 1.4, 1.4, seed)
        v += np.clip(1 - (d2 - d1 - 1.6) / 3, 0, 1) * np.where(up < 0, -.08, .22)
        kind = rng.choice(len(sets), len(cx), p=(.34, .42, .24))[n]
        a = np.choose(kind, [tone(R, v) for R in sets])
        a[d2 - d1 < 1.7] = 238
        return a

    def pipe(self, a, x0, y0, x1, y1, R=(61, 56, 60, 63, 66, 69, 73, 76), J=(57, 52, 56, 60, 63, 66, 71, 75, 76)):
        """A length of pipe in these colours, its joints in those."""
        s = a[y0:y1, x0:x1] if x1 - x0 > y1 - y0 else a[y0:y1, x0:x1].T
        n = s.shape[0]
        k = np.arange(n) * 8 // n
        s[:] = np.array(R)[k][:, None]
        for i in range(12, s.shape[1], 32):
            s[:, i:i + 4] = np.array(J)[k][:, None]
            s[:, i + 4:i + 5] = J[8]

    def pipes(self):
        """Brick, and the hot water of the house."""
        a = self.brick(128, 128, 431)
        for box in ((0, 22, 128, 24), (0, 98, 128, 100)):
            a[box[1] + 7:box[3] + 8] = self.shade(a[box[1] + 7:box[3] + 8], 12)
        self.pipe(a, 0, 20, 128, 28)
        self.pipe(a, 0, 95, 128, 105)
        a[28:95, 38:40], a[0:128, 104:106] = self.shade(a[28:95, 38:40], 12), self.shade(a[0:128, 104:106], 12)
        self.pipe(a, 30, 28, 38, 95)
        self.pipe(a, 94, 0, 104, 128)
        a[20:28, 88:110], a[95:105, 88:110] = 64, 64  # crossings
        a[20, 88:110], a[95, 88:110], a[27, 88:110], a[104, 88:110] = 57, 57, 76, 76
        a[21:27, 90:108], a[96:104, 90:108] = 67, 67
        wheel = self.valve()
        for x0, y0 in ((24, 50), (89, 51)):
            s = a[y0 + 2:y0 + 23, x0 + 1:x0 + 22]
            s[wheel >= 0] = self.shade(s[wheel >= 0], 10)
            lay(a, wheel, x0, y0)
        lay(a, self.dial(8, 10, 5, gauge=True), 56, 3)
        a[19:21, 62:66] = 164
        lay(a, self.dial(9, 8, 0, gauge=True), 58, 74)
        a[92:95, 65:69] = 164
        return a

    def valve(self, R=(175, 180, 187)):
        """A red hand wheel, 21 across."""
        y, x = np.mgrid[-10:11, -10:11]
        d, t = np.hypot(x, y), (np.degrees(np.arctan2(y, x)) + 20) % 90
        a = np.where((d < 9.6) & (d > 7.2) | (d < 8) & (abs(t - 45) < 52 / np.maximum(d, 1)) | (d < 2.6), R[1], -1)
        a[(a >= 0) & (x + y < -4)] = R[0]
        a[(a >= 0) & (x + y > 5)] = R[2]
        return a

    def dial(self, r, hour, minute, gauge=False, rim=BRASS):
        """A clock, or a gauge whose needle stands at hour."""
        n = int(r) + 1
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        d = np.hypot(x, y)
        a = np.where(d <= r + .3, tone(rim, np.clip(.45 + .32 * (x * .5 + y * .85) / r, 0, 1)), -1)
        face = d <= r - max(1.4, r * .16)
        a[face] = np.where(y < -r * .3, 80, 81)[face] if not gauge else 49
        a[face & (d > r - max(1.4, r * .16) - 1)] = np.where(y < 0, 95, 83)[face & (d > r - max(1.4, r * .16) - 1)]
        k = r * .66
        for i in range(12):
            t = i * np.pi / 6
            if gauge and 4 < i < 8:
                continue
            c = (176 if i in (2, 3, 4) else 200) if gauge else 104 if r > 7 or i % 3 == 0 else -1
            if c >= 0:
                a[int(round(n - k * np.cos(t))), int(round(n + k * np.sin(t)))] = c
        def hand(t, l, c):
            for q in np.linspace(0, l, int(l * 2) + 1):
                a[int(round(n - q * np.cos(t))), int(round(n + q * np.sin(t)))] = c
        if gauge:
            hand(hour * np.pi / 6, r * .62, 0)
        else:
            hand((hour + minute / 60) * np.pi / 6, r * .42, 0)
            hand(minute * np.pi / 30, r * .66, 0)
        a[n, n] = 163
        return a

    def clocks(self):
        """The wall where the house keeps its time (no two agree) and its steam (all is well)."""
        a = tone(OAK, wood(128, 128, 441, .62, .05))
        for x in range(0, 128, 32):  # plain panelling behind
            a[:, x], a[:, x + 1] = 77, 68
        a[0], a[1:3], a[3], a[126:] = 66, 70, 77, 76
        def put(q, x, y):
            s = a[y + 2:y + 2 + q.shape[0], x + 1:x + 1 + q.shape[1]]
            m = q[:s.shape[0], :s.shape[1]] >= 0
            s[m] = self.shade(s[m], 12)
            lay(a, q, x, y)
        put(self.dial(19, 10, 9), 3, 8)
        v = wood(30, 104, 442, .34)  # a longcase clock
        edge(v, 0, 0, 30, 104, .2)
        case = tone(OAK, v)
        case[0:3], case[3] = np.array([62, 64, 68])[:, None], 75
        case[30], case[31], case[88], case[89] = 64, 75, 64, 75
        case[34:86, 7:23], case[35:85, 8:22] = 163, 2
        case[35:70, 14:16] = 162
        lay(case, self.ball(4.6, BRASS[:9]), 10, 66)
        for x, y in ((9, 62), (18, 56)):  # weights
            case[36:y, x + 1], case[y:y + 9, x:x + 3] = 165, np.array([161, 163, 166])[None]
        case[94:101, 5:25] = 72
        lay(case, self.dial(11, 3, 40), 3, 6)
        put(case, 49, 18)
        put(art(CUCKOO, {"r": 72, "R": 66, "b": 69, "B": 75, "w": 81, "k": 0, "g": 120, "y": 231, "o": 216, "c": 163, "d": 76}), 88, 8)
        put(self.dial(10, 6, 10), 100, 52)
        put(self.dial(9, 1, 0, True), 4, 54)
        put(self.dial(9, 10, 0, True), 26, 54)
        put(self.dial(7, 2, 25, rim=[98, 100, 102, 104, 106, 108, 110]), 86, 62)
        a[74:77, 13:36], a[74, 13:36], a[70:75, 13:16], a[70:75, 34:37] = 164, 161, 164, 164
        a[76:92, 24:26] = [161, 165]
        put(self.dial(12, 12, 1), 12, 90)
        put(self.dial(14, 7, 35, rim=[45, 43, 41, 39, 42, 44, 46]), 88, 84)
        return a

    def gears(self):
        """Behind the panelling: what makes the clocks go. Goes round both ways."""
        a = tone([76, 77, 78, 79, 2], .3 + .16 * fuzz(128, 128, 12, .8, 451))
        a[::32], a[31::32] = 79, 1
        steel = [88, 92, 96, 99, 102, 105, 108]
        for cx, cy, r, n, R, turn in ((94, 30, 25, 20, [164, 165, 166, 166, 167, 235], 0), (24, 92, 27, 22, [164, 165, 166, 166, 167, 235], .1), (34, 34, 30, 24, BRASS[1:9], .05), (78, 70, 21, 17, [51, 57, 60, 63, 66, 69, 72, 75], .2), (112, 98, 26, 21, BRASS[1:9], .1),
                                      (68, 112, 16, 13, steel, 0), (116, 56, 13, 11, steel, .2), (8, 58, 12, 10, [51, 57, 60, 63, 66, 69, 72, 75], .1), (66, 20, 9, 9, steel, .1), (48, 74, 8, 8, BRASS[1:9], .1)):
            m = r + 3
            y, x = np.mgrid[-m:m + 1, -m:m + 1]
            d, t = np.hypot(x, y), np.arctan2(y, x) + turn
            teeth = d < r - 2.2 + 3.2 * (np.cos(t * n) > -.1)
            spokes = 5 if r > 14 else 4
            web = (d < r * .7) & (d > r * .27) & (abs((t / (2 * np.pi) * spokes) % 1 - .5) < .5 - 1.6 / np.maximum(d, 1) * spokes / 6.3 * 1.2)
            on = teeth & ~web if r > 10 else teeth
            v = .42 + .34 * (x * .5 + y * .85) / r
            v -= .16 * ((d > r * .7) & (d < r * .7 + 1.4)) + .2 * (d < r * .2)
            v += .2 * ((d > r - 4.5) & (d < r - 3.4))
            q = np.where(on, tone(R, v), -1)
            q[d < max(1.4, r * .08)] = 79
            j, i = np.nonzero(on)
            Y, X = (cy - m + j + 3) % 128, (cx - m + i + 2) % 128
            a[Y, X] = self.shade(a[Y, X], 12)
            lay(a, q, cx - m, cy - m)
        return a

    def stained(self):
        """A tall window of blue glass between two bookcases; goes on upwards."""
        b = self.books(64, 32, 4, 461)
        a = np.zeros((128, 128), int)
        a[:, :32], a[:, 96:] = np.concatenate([b[:, :28], b[:, 60:]], 1), np.concatenate([b[:, :4], b[:, 36:]], 1)
        y, x = np.mgrid[0:128, 0:64]
        u, v = (x + y) // 8, (x - y + 128) // 8
        glass = np.array([206, 205, 206, 204, 207, 205, 206, 203])[(u * 3 + v * 5) % 8]
        glass[((x + y) % 8 == 0) | ((x - y) % 8 == 0)] = 242
        for cy in (32, 96):  # a magnolia in every bay
            d = np.hypot(x - 31.5, y - cy + .5)
            for r, c in ((21, 79), (20, 162), (18.6, 165), (17.6, 79), (16.8, 122)):
                glass[d < r] = c
            glass[(d < 16.8) & ((x + y) % 11 == 0)] = 124
            q = np.kron(art(MAGNOLIA, {"w": 81, "c": 226, "s": 86, "t": 163, "y": 161, "g": 118, "G": 116, "d": 121}), np.ones((2, 2), int))
            lay(glass, q, 17, cy - 14)
        glass[:, :5], glass[:, 59:] = [66, 69, 73, 77, 163], [165, 66, 69, 73, 77]
        glass[[0, 63, 64, 127]] = 77
        a[:, 32:96] = glass
        return a

    def lift(self):
        """The cage of a lift: a folding gate of brass, and a hand that shows the floor."""
        v = wood(128, 128, 471, .4)
        for x0, x1 in ((0, 12), (116, 128)):
            edge(v, x0, 0, x1, 128, .2)
        for j, d in ((0, -.28), (1, -.12), (27, .1), (28, .3), (29, .4), (120, -.3), (121, -.1), (126, .2), (127, .35)):
            v[j] += d
        a = tone(OAK, v)
        y, x = np.mgrid[0:128, 0:128]
        hole = (x >= 12) & (x < 116) & (y >= 30) & (y < 120)
        a[hole] = tone([76, 78, 79, 2, 1], .2 + (y - 30) / 130)[hole]
        for s, (c0, c1, c2) in ((1, (165, 166, 167)), (-1, (160, 162, 165))):  # the back slats, then the front ones
            t = (x + s * y * .8) % 13
            a[hole & (t < 2.6)] = c1
            a[hole & (t < .9)] = c0
            a[hole & (t > 1.8) & (t < 2.6)] = c2
        for i in range(12, 116, 13):
            a[30:120, i:i + 2] = [162, 165]
        a[30:32, 12:116], a[118:120, 12:116] = [[161], [165]], [[161], [165]]
        d, t = np.hypot(x - 63.5, y - 26), np.degrees(np.arctan2(26 - y, x - 63.5))
        fan = (d < 21) & (y <= 26)
        a[fan], a[fan & (d < 19.4)] = 163, 81
        a[(abs(d - 15) < .7) & fan] = 104
        for q in (18, 54, 90, 126, 162):
            a[(abs(t - q) < 3.2) & (d < 18) & (d > 13.5) & fan] = 176 if q == 126 else 0
        a[(abs(t - 126) < 40 / np.maximum(d, 1)) & (d < 14) & fan] = 0
        a[(d < 3) & fan] = 163
        return a

    def curtain(self):
        """Red velvet in heavy folds."""
        x, y = np.arange(64), np.arange(128)[:, None]
        t = 2 * np.pi * x / 64
        v = .45 - .34 * np.sin(5 * t + 1.1 * np.sin(2 * t) + .35 * np.sin(2 * np.pi * y / 128)) - .1 * np.sin(11 * t + 2)
        return tone([33, 35, 37, 39, 41, 43, 45], v + .04 * fuzz(64, 128, .8, 6, 481))

    def pilaster(self):
        """Oak posts, 16 wide, with a small capital."""
        v = wood(64, 128, 491, .42, .05)
        for x in range(0, 64, 16):
            for i, d in ((0, -.22), (1, -.1), (3, .16), (4, -.1), (6, .16), (7, -.1), (9, .16), (10, -.1), (12, .12), (14, .14), (15, .4)):
                v[9:, x + i] += d
            v[0:8, x:x + 16] = v[0:8, x:x + 16] * .3 + .3
        for j, d in ((0, -.24), (1, -.14), (2, 0), (3, .16), (4, -.1), (5, -.04), (6, .1), (7, .24), (8, .3), (9, .16)):
            v[j] += d
        return tone(OAK, v)

    def stop(self, c=None):
        """The edge of a door frame, 8 wide; with c it carries that colour in enamel, for a key of the same one."""
        v = wood(8, 128, 501, .5, .05)
        v[:, 0], v[:, 1], v[:, 6], v[:, 7] = .2, .34, .7, .9
        a = tone(OAK, v)
        if c is None:
            a[:, 3:5] = [162, 165]
            return a
        for j in range(0, 128, 16):
            a[j + 1:j + 15, 1:7] = 163
            a[j + 1, 1:7], a[j + 14, 1:7], a[j + 1:j + 15, 6] = 160, 166, 165
            a[j + 2:j + 14, 2:6] = c[1]
            a[j + 2:j + 6, 2:4], a[j + 2, 2:6], a[j + 12:j + 14, 2:6] = c[0], c[0], c[2]
        return a

    def glow(self, w=16, R=(4, 225, 225, 226, 160, 160, 161, 162, 163)):
        """A strip of lit glass panes in brass."""
        y, x = np.mgrid[0:128, 0:w]
        v = .06 + abs(x - w / 2 + .5) / w * 1.1 + abs(y % 16 - 7.5) / 34
        a = tone(R, v)
        a[y % 16 == 15], a[y % 16 == 0] = 166, 161
        a[:, 0], a[:, 1], a[:, w - 2], a[:, w - 1] = 160, 163, 164, 166
        return a

    def sconces(self):
        """Two gas lamps on a brick wall."""
        a = self.brick(64, 128, 511)
        y, x = np.mgrid[0:128, 0:64]
        for cx in (16, 48):
            d = np.hypot(x - cx, (y - 26) * .8)
            for r, c in ((15, 70), (12.5, 66), (10.5, 62)):
                a[(d < r) & ((x + y) % 2 == 0)] = c
            lay(a, art(SCONCE, {"w": 4, "y": 226, "Y": 160, "o": 162, "g": 163, "G": 161, "d": 166}), cx - 6, 14)
        return a

    def fence(self, left=0, right=0):
        """An iron fence on a low wall, 128 wide with openings between the bars; or an end of one, 32 wide, with its post."""
        w = 32 if left or right else 128
        a = np.full((128, w), -1)
        for x in range(3, w, 8):
            a[12:106, x:x + 2] = [102, 109]
            lay(a, art(SPEAR, {"k": 5, "i": 98, "I": 88}), x - 1, 2)
        for j in (16, 28, 98):
            a[j], a[j + 1], a[j + 2] = 94, 104, 110
        for x in range(0, w, 8):
            lay(a, art(".kk.\nk..k\nk..k\nk..k\nk..k\n.kk.", {"k": 104}), x + 6, 21)
        a[106:] = np.tile(self.rubble(64, 128, 521)[106:], (1, 2))[:, :w]
        a[104:110] = np.array([128, 130, 132, 135, 141, 143])[:, None]
        if left or right:
            x0 = 0 if left else 14
            p = self.brick(64, 128, 522)[:, :18]
            p[:, 0], p[:, 1], p[:, 16:] = 62, 66, self.shade(p[:, 16:], 9)
            p[:8] = tone(STONE, np.linspace(.0, .5, 8))[:, None]
            p[8:10] = self.shade(p[8:10], 12)
            a[:, x0:x0 + 18] = p
        return a

    def grille(self, w=64, posts=(0, 0)):
        """An iron grille for a small opening, 64 high."""
        a = np.full((64, w), -1)
        for x in range(3, w, 8):
            a[4:60, x:x + 2] = [102, 109]
        for j in (0, 60):
            a[j], a[j + 1], a[j + 2], a[j + 3] = 90, 100, 106, 110
        a[30], a[31], a[32] = 94, 104, 110
        r = lambda d, k: [d.arc((cx * k - 10.5 * k, 31 * k - 10.5 * k, cx * k + 10.5 * k, 31 * k + 10.5 * k), 0, 360, fill=255, width=2 * k) for cx in range(16, w + 16, 32)]
        m = shape(w, 64, r, cut=.45)
        a[m], a[m & ~np.roll(m, 1, 0)] = 104, 92
        for cx in range(16, w, 32):
            a[26:37, cx - 6:cx + 6] = 5
            lay(a, art(W, {"#": 163}), cx - 6, 27)
        for x, on in ((0, posts[0]), (w - 4, posts[1])):
            if on:
                a[:, x:x + 4] = [92, 100, 106, 110]
        return a

    def reeds(self):
        """The foot of a wall that stands in the pond."""
        w, h, rng = 64, 16, np.random.default_rng(531)
        a = np.full((h, w), -1)
        x = np.arange(w)
        top = 7 + (1.6 * fuzz(w, 1, 4, 1, 532)[0]).round().astype(int)
        for i in x:
            a[top[i]:, i] = 123
            a[top[i], i] = 120
            a[top[i] + 1:top[i] + 3, i] = 121
        a[h - 2:] = np.where(x % 7 < 3, 118, 121)
        a[h - 1] = np.where((x + 3) % 9 < 5, 116, 120)
        for _ in range(w // 5):
            i, n = int(rng.integers(0, w)), int(rng.integers(5, 13))
            lean = int(rng.integers(-1, 2))
            for j in range(n):
                a[max(0, h - 3 - j), (i + (lean if j > n * .6 else 0)) % w] = 118 if j > n - 4 else 120
        for i in (9, 38, 55):  # bulrushes
            a[1:12, i], a[1:6, i], a[1:6, i + 1] = 121, 69, 72
        return a

    def kerb(self):
        """A stone edge, 24 high, down to the water."""
        a = self.rubble(64, 128, 541)[32:56]
        a[:6] = np.array([128, 130, 132, 134, 140, 143])[:, None]
        a[:4, 31], a[:4, 63] = 142, 142
        return lay(a, self.reeds(), 0, 8)

    def spout(self, f):
        """A stone lion that has had enough, 32 by 72; f is one of three pictures of the water."""
        a = np.full((72, 32), -1)
        y, x = np.mgrid[0:72, 0:32]
        d = np.hypot(x - 15.5, y - 16)
        a[d < 16] = tone(STONE, .3 + .03 * (y - 10))[d < 16]
        a[(d < 16) & (d > 14.4)] = np.where(y < 16, 128, 141)[(d < 16) & (d > 14.4)]
        lay(a, art(LION, {"a": 129, "b": 132, "c": 135, "d": 139, "e": 143, "k": 237, "w": 128}), 4, 3)
        t = np.arange(72)
        for n, i in enumerate(range(11, 21)):  # falling water: every thread at its own pace
            wob = (t - f * 8 + (0, 13, 5, 19, 9, 2, 15, 7, 21, 11)[n]) % 24
            a[27 + (n in (0, 9)) * 3:67, i] = np.where(wob < 5, (118, 81)[1 < n < 8], np.where(wob < 9, (120, 193)[1 < n < 8], np.where(wob < 17, 119, 121)))[27 + (n in (0, 9)) * 3:67]
        rng = np.random.default_rng(550 + f)
        for _ in range(60):
            i, j = int(np.clip(rng.normal(15.5, 6), 0, 31)), int(rng.integers(61, 72))
            a[j, i] = (81, 193, 116, 118)[int(rng.integers(0, 4))]
        a[68:72] = np.where(a[68:72] < 0, np.where((x[68:72] + f * 3) % 6 < 3, 118, 121), a[68:72])
        return a

    def warning(self):
        """What it says by the pond."""
        a = np.full((32, 50), 81)
        for n, c in enumerate((166, 162, 81)):
            a[n, :], a[31 - n, :], a[:, n], a[:, 49 - n] = c, c, c, c
        a[2:30, 2], a[2, 2:48], a[29, 2:48], a[2:30, 47] = 178, 178, 178, 178
        lay(a, write("MIND THE", 104), 9, 5)
        lay(a, art(GATOR, {"g": 121, "G": 118, "d": 124, "w": 4, "k": 0, "y": 231}), 5, 11)
        lay(a, write("GATOR", 178), 15, 22)
        return a

    def pull(self, down, way_out=False):
        """A brass plate with a bell-pull, 32 by 40: up, or pulled and ringing. For the way out there is a red sign on top (32 by 52)."""
        h = 52 if way_out else 40
        a = np.full((h, 32), -1)
        y0 = 13 if way_out else 0
        p = tone([161, 162, 162, 163, 163, 164], np.linspace(.05, .95, h - y0)[:, None] + np.zeros((1, 32)))
        for n, (c, d) in enumerate(((160, 166), (163, 165))):
            p[n, n:32 - n], p[-1 - n, n:32 - n], p[n:h - y0 - n, n], p[n:h - y0 - n, 31 - n] = c, d, c, d
        for x, y in ((3, 3), (27, 3), (3, h - y0 - 5), (27, h - y0 - 5)):
            p[y:y + 2, x:x + 2] = [[160, 165], [165, 79]]
        p[3:37, 10:22], p[4:36, 11:21], p[36, 11:21] = 166, 1, 161  # the slot
        knob = 26 if down else 5
        p[4:knob + 4, 15:17] = [161, 165]
        lay(p, self.ball(4.6, [4, 81, 84, 113, 115, 117, 119, 122] if down else [4, 81, 84, 173, 176, 179, 182, 186]), 10, knob - 1)
        if down:  # ding
            for x, y in ((3, 13), (27, 13), (4, 17), (26, 17), (3, 21), (27, 21)):
                p[y:y + 2, x:x + 2] = 178
        else:
            p[20:28, 15:17], p[25, 13:19], p[26, 14:18] = 105, 105, 105
        a[y0:] = p
        if way_out:
            s = np.full((13, 32), 178)
            s[0], s[-1], s[:, 0], s[:, -1] = 160, 166, 162, 165
            s[1, 1:31], s[11, 1:31] = 175, 184
            lay(s, write("EXIT", 4, BIG), 4, 3)
            a[:13] = s
        return a

    def way_out(self):
        """The garden door, 64 by 72, with the evening in its panes, and the narrow windows beside it."""
        G = [117, 118, 119, 120, 121, 122, 123, 124, 125]
        a = np.zeros((72, 128), int)
        def glazed(w, sky, x0, y0, x1, y1, nx, ny, R):
            v = np.full((72, w), .5)
            edge(v, 0, 0, w, 72, .24)
            edge(v, x0 - 1, y0 - 1, x1 + 1, y1 + 1, -.24)
            if y1 < 50:
                panel(v, x0, y1 + 6, x1, 66)
            q = tone(R, v)
            q[y0:y1, x0:x1] = sky[:y1 - y0, :x1 - x0]
            for i in range(1, nx):
                x = x0 + (x1 - x0) * i // nx
                q[y0:y1, x - 1:x + 1] = [R[1], R[5]]
            for j in range(1, ny):
                y = y0 + (y1 - y0) * j // ny
                q[y - 1:y + 1, x0:x1] = [[R[1]], [R[5]]]
            return q
        sky = self.dusk(64, 40)
        lay(sky, self.moon(5), 34, 5)
        t = self.far_trees(64, 14, 562, 243)
        sky[26:] = np.where(t >= 0, t, sky[26:])
        a[:, :64] = glazed(64, sky, 8, 7, 56, 45, 3, 2, G)
        a[36:50, 57:61] = np.array([162, 161, 163, 165])[None]
        lay(a, self.ball(2.6, BRASS[:9]), 56, 38)
        for x in (64, 88):
            a[:, x:x + 24] = glazed(24, sky[:, x - 64:], 5, 7, 19, 45, 1, 3, G)
        a[:, 112:] = self.glow()[:72]
        return a

    def exit_sign(self):
        """White on red, for over the door, and its brass sides."""
        a = np.full((16, 64), 163)
        s = np.full((16, 32), 178)
        s[0], s[-1], s[:, 0], s[:, -1] = 160, 166, 162, 165
        s[1, 1:31], s[14, 1:31] = 174, 185
        s[1:15, 1], s[1:15, 30] = 162, 164
        lay(s, write("EXIT", 4, BIG), 4, 4)
        a[:, :32] = s
        a[0], a[-1], a[1:15, 32], a[1:15, 39], a[1:15, 63] = 160, 166, 161, 166, 166
        return a

    # ---- the cellars ----
    def cellar(self):
        """Old brick, whitewashed once, damp at the foot; nothing on it that one would notice twice."""
        a = self.brick(128, 128, 601, ((67, 71, 73, 75), (67, 70, 73, 76), (66, 71, 166, 75), (66, 69, 72, 74)))
        y = np.arange(128)[:, None]
        light = self.pal[a] @ (.3, .59, .11)
        left = fuzz(128, 128, 3.4, 1.7, 602) + .6 * fuzz(128, 128, 1.3, .9, 603) - 1.1 * np.clip((y - 84) / 26, 0, 1)
        for at, R in ((.62, [147, 148, 141, 149, 142]), (.86, [144, 145, 145, 146, 146, 147, 148])):  # cream, not white: that would turn blue in the dark
            a = np.where(left > at, tone(R, (118 - light) / 74), a)
        wet = y + 7 * fuzz(128, 1, 9, 1, 604) + 5 * fuzz(128, 128, 2, 1.4, 605)
        for at in (97, 107, 116):
            a = np.where(wet > at, self.gloom(a, 4), a)
        green = fuzz(128, 128, 3, 1.4, 606) + (y - 122) / 12
        return np.where((green > .5) & (y > 100), np.where(green > .8, 157, 158), a)

    def vault(self, wall):
        """A blind arch for that wall, 112 by 120, to be laid at 8, 8: ring, keystone, and the shadow in the niche."""
        rng, a = np.random.default_rng(611), wall.copy()
        y, x = np.mgrid[0:128, 0:128]
        u, v = x - 63.5, y - 66
        d, t = np.hypot(u, v), np.degrees(np.arctan2(-v, u))
        inside = np.where(v < 0, d < 42, abs(u) < 42)
        deep = np.where(v < 0, 42 - d, 42 - abs(u))  # how far from the edge of the niche
        depth = np.where(v < 0, deep + 3 * (u > 0) * (t < 60), np.where(u < 0, deep, deep + 7))
        a = np.where(inside, self.gloom(a, 4), a)
        for at, k in ((17, 3), (11, 4), (5, 5)):
            a = np.where(inside & (depth < at), self.gloom(a, k), a)
        k = np.clip((t / 180 * 21).astype(int), 0, 20)
        part = (t / 180 * 21) % 1
        ring = (d >= 42) & (d < 53) & (v < 0)
        sets = np.array(((64, 67, 70, 73, 76), (65, 68, 70, 73, 76), (64, 66, 166, 72, 75), (65, 67, 69, 72, 75)))[rng.integers(0, 4, 21)]
        face = np.clip(((53 - d) / 11 * 3.2 + .7).astype(int), 0, 4)  # outer end light, inner end dark
        a[ring] = np.where(part * d * np.pi / 21 < 1.15, 141, sets[k, face])[ring]
        a[(d >= 53) & (d < 54.2) & (v < 0)] = 141
        for x0 in (8, 102):  # imposts
            a[64:73, x0:x0 + 18] = tone(STONE, edge(.34 + .1 * fuzz(18, 9, 2, 1, 612 + x0), 0, 0, 18, 9, .26))
            a[73:75, x0:x0 + 18] = self.gloom(a[73:75, x0:x0 + 18], 9)
        key = shape(128, 128, lambda p, k: p.polygon([(q * k, w * k) for q, w in ((54, 8), (74, 8), (70.5, 29), (57.5, 29))], fill=255))
        g = .3 + .1 * fuzz(128, 128, 2, 2, 613) + (y - 18) / 90
        a[key] = tone(STONE, g)[key]
        a[key & ~np.roll(key, 1, 0)], a[key & ~np.roll(key, 1, 1)] = 128, 130
        a[key & ~np.roll(key, -1, 1)], a[key & ~np.roll(key, -1, 0)] = 139, 142
        a = np.where((a == wall) & ~inside, -1, a)
        return a[8:, 8:120]

    def rack(self):
        """The wine of the house, lying down; one candle to find it by."""
        rng = np.random.default_rng(621)
        a = np.zeros((128, 128), int)
        a[:] = np.array([1, 2, 79, 79, 79, 78, 78, 78, 78, 78, 78, 78, 78, 65, 70, 76])[np.arange(128) % 16][:, None]
        green, brown = (112, 116, 120, 123, 125, 126), (62, 66, 70, 73, 76, 78)
        y, x = np.mgrid[-7:8, -7:8]
        d = np.hypot(x, y)
        gaps = {(0, 5), (2, 1), (3, 6), (5, 4), (6, 0), (6, 7), (7, 3)}
        for j in range(8):
            for i in range(8):
                if (j, i) in gaps:
                    continue
                G = brown if rng.random() < .22 else green
                q = np.where(d < 6.4, G[4], -1)
                q[(d < 6.4) & (d > 5.2)] = np.where(x + y < 0, G[3], G[5])[(d < 6.4) & (d > 5.2)]
                q[(d < 5.4) & (d > 4) & (x < 0) & (y < 0)] = G[1]
                if rng.random() < .3:  # its foot, with the dent
                    q[d < 3.4], q[d < 2.2], q[2:4, 4:6] = G[5], G[2], G[0]
                else:  # its neck, in foil, or only the cork
                    c = ((162, 164, 166), (131, 134, 138), (36, 39, 43), (91, 97, 104), (120, 122, 125))[int(rng.choice(5, p=(.24, .3, .16, .16, .14)))]
                    q[d < 3.6], q[d < 2.8] = G[5], c[1]
                    q[(d < 2.8) & (x + y < -1)], q[(d < 2.8) & (x + y > 2)] = c[0], c[2]
                lay(a, q, 16 * i + 2, 16 * j - 1)
        for x0 in range(0, 128, 16):
            a[:, x0], a[:, x0 + 1] = 66, 73
        a[13::16], a[14::16] = np.where(np.arange(128) % 16 == 1, 68, 64), 69
        a[:, ::64], a[:, 1::64] = 63, 70
        y, x = np.mgrid[0:30, 0:30]  # two bins by two are free for the candle
        far = np.hypot(x - 14, (y - 9) * .9)
        a[48:78, 82:112] = tone([160, 62, 64, 66, 68, 70, 72, 74, 76, 77, 78], far / 27)
        a[48:50, 82:112] = self.shade(a[48:50, 82:112], 6)
        lay(a, art(CANDLE, {"y": 226, "o": 216, "w": 81, "s": 88, "g": 161, "G": 163, "d": 166})[:20], 92, 53)
        lay(a, art(SAUCER, {"g": 161, "G": 163, "d": 166}), 90, 73)
        for i, j in ((1, 0), (4, 1), (6, 2), (2, 4), (0, 3), (5, 6), (3, 6), (7, 5)):  # paper labels on the boards
            x0, y0 = 16 * i + 5, 16 * j + 12
            a[y0:y0 + 5, x0:x0 + 8] = [[131] * 8, [81] * 8, [81, 98, 98, 81, 98, 98, 98, 81], [82] * 8, [135] * 8]
        return a

    def boiler(self, wall):
        """The front of the big boiler: rivets, a fire door, water glass, two gauges, brass pipes, a valve."""
        a = self.gloom(wall, 5)
        y, x = np.mgrid[0:128, 0:128]
        u, v = x - 63.5, y - 74
        d = np.hypot(u, v)
        rough = .05 * fuzz(128, 128, 1.4, 1.4, 631)
        front = d < 52
        a[np.hypot(u - 3, v - 4) < 52] = 6
        a[front] = tone(IRON, .5 + .26 * v / 52 + .1 * u / 52 + rough)[front]
        rim = front & (d > 44)
        a[rim] = tone(IRON, .4 + .34 * (v * .85 + u * .5) / 52 + rough)[rim]
        a[front & (d > 50.6)] = np.where(v + u * .5 < 0, 92, 110)[front & (d > 50.6)]
        a[(abs(d - 44) < .8)] = np.where(v + u * .5 < 0, 111, 99)[(abs(d - 44) < .8)]
        def rivet(i, j):
            a[j:j + 2, i:i + 2] = [[88, 100], [100, 111]]
            a[j + 2, i:i + 3] = 110
        for t in np.arange(0, 2 * np.pi, np.pi / 18):
            rivet(int(round(63 + 47.4 * np.cos(t))), int(round(73.5 + 47.4 * np.sin(t))))
        for j in (57, 91):  # where the plates lap over
            on = d[j] < 43
            a[j, on], a[j + 1, on] = 97, 111
            for i in range(25, 102, 7):
                if d[j, i] < 41:
                    rivet(i, j + 3)
        # brass: along the top, down both sides, and into the drum
        gold, joint = (163, 161, 161, 162, 163, 164, 165, 166), (161, 160, 160, 161, 162, 163, 165, 166, 79)
        for x0, y0, x1, y1 in ((0, 7, 128, 15), (6, 15, 13, 128), (115, 15, 122, 128)):
            s = a[y0 + 3:y1 + 3, x0 + 2:x1 + 3]
            s[:] = self.gloom(s, 8)
            self.pipe(a, x0, y0, x1, y1, gold, joint)
        self.pipe(a, 59, 15, 68, 27, gold, joint)
        a[25:28, 56:71] = np.array([161, 163, 166])[:, None]
        for x0 in (3, 56, 112):  # flanges
            a[6:17, x0:x0 + 13] = np.where(np.arange(11)[:, None] < 2, 161, np.where(np.arange(11)[:, None] < 8, 163, 165))
            for i, j in ((1, 1), (10, 1), (1, 8), (10, 8)):
                a[6 + j:8 + j, x0 + i:x0 + i + 2] = [[160, 164], [164, 79]]
        for x0, hour in ((29, 2), (74, 10)):  # the gauges; between them the water glass
            a[33:56, x0 + 2:x0 + 24] = np.where(np.hypot(x - x0 - 13, y - 45)[33:56, x0 + 2:x0 + 24] < 11.5, 111, a[33:56, x0 + 2:x0 + 24])
            lay(a, self.dial(10, hour, 0, True), x0, 32)
        a[33:56, 61:67], a[33:56, 66] = [111, 91, 81, 86, 97, 110], 111
        a[45:56, 62:65] = [197, 193, 200]
        a[31:35, 60:68], a[54:58, 60:68] = np.array([160, 162, 164, 166])[:, None], np.array([160, 162, 164, 166])[:, None]
        t = np.full((9, 39), 163)
        t[0], t[-1], t[:, 0], t[:, -1] = 160, 166, 162, 165
        lay(t, write("WICKMERE", 79), 2, 2)
        a[74:76, 45:85] = 111
        lay(a, t, 44, 65)
        door = edge(edge(np.full((26, 34), .42), 0, 0, 34, 26, .24, 2), 5, 5, 29, 21, -.3)  # the fire door, and what shines round it
        a[95:123, 46:82] = 217
        a[96:122, 47:81] = tone(IRON, door + rough[96:122, 47:81])
        a[95, 46:82], a[122, 46:82], a[95:123, 46], a[95:123, 81] = 219, 215, 218, 218
        a[107:110, 66:78], a[106, 67:77] = np.array([161, 163, 166])[:, None], 160
        for j in (100, 114):
            a[j:j + 3, 42:51] = np.array([97, 104, 110])[:, None]
        wheel = self.valve((30, 35, 40))
        s = a[79:100, 109:128]
        s[wheel[:, :19] >= 0] = self.gloom(s[wheel[:, :19] >= 0], 12)
        lay(a, wheel, 107, 77)
        return a

    def furnace(self):
        """A pot-bellied stove, 52 by 128, with its flue, on a stone slab."""
        a = np.full((128, 52), -1)
        y, x = np.mgrid[0:128, 0:52]
        u = x - 25.5
        half = np.interp(np.arange(128), (30, 32, 37, 38, 40, 50, 55, 62, 73, 84, 90, 94, 104, 105, 109), (9, 13, 14, 12, 12, 14, 19, 22.5, 24, 22.5, 18, 16, 17, 20, 20))[:, None]
        body = (abs(u) < half) & (y >= 30) & (y < 110)
        q = u / half
        v = .5 + .3 * q - .3 * np.exp(-((q + .5) / .2) ** 2) - .12 * np.exp(-((q - .8) / .12) ** 2) + .05 * fuzz(52, 128, 1.3, 1.3, 641)
        a[body] = tone(IRON, v)[body]
        for j in (32, 38, 52, 92, 105):
            row = body[j]
            a[j, row], a[j + 1, row] = np.maximum(a[j, row] - 8, 90), 111
        flue = tone(IRON, np.array([.3, .1, .06, .2, .36, .46, .54, .62, .7, .8, .9, .96]))
        a[:31, 20:32] = flue
        a[10:13, 19:33], a[27:31, 18:34] = np.array([97, 104, 110])[:, None], np.array([94, 101, 107, 111])[:, None]
        for side in (0, 1):  # bent legs
            for n, (j0, j1, i) in enumerate(((109, 112, 8), (111, 115, 6), (114, 118, 5), (117, 121, 4))):
                k = slice(i, i + 5) if not side else slice(47 - i, 52 - i)
                a[j0:j1, k] = [97, 103, 106, 109, 111]
        a[120:128] = tone(STONE, np.linspace(.15, .7, 8))[:, None]
        a[120:122, 10:42] = self.gloom(a[120:122, 10:42], 9)
        return a

    def furnace_fire(self, f):
        """The middle of the stove, 36 by 52, with its open door: one of three pictures."""
        a = self.furnace()[56:108, 8:44]
        y, x = np.mgrid[0:52, 0:36]
        u = x - 17.5
        far = np.hypot(u, (y - 15) * .95)
        for r, k in ((20.5 + (f == 1), 3), (18.5 + (f == 2), 6)):  # iron that is warm
            near = (far < r) & (a >= 90) & (a < 112)
            a[near] = np.array([64, 66, 68, 70, 72, 73, 74, 75, 76, 77, 78, 79])[np.clip((a[near] - 90) // 2 - k // 3, 0, 11)]
        frame = (abs(u) < 14.6) & (y > 14) & (y < 30) | (np.hypot(u, y - 15) < 14.6) & (y <= 15)
        hole = (abs(u) < 11.6) & (y > 14) & (y < 27) | (np.hypot(u, y - 15) < 11.6) & (y <= 15)
        a[frame] = np.where(y + x * .4 < 17, 97, np.where(y > 27, 109, 104))[frame]
        a[hole] = 234
        b = np.full((52, 36), -1)
        lay(b, self.fire(f, 24, 27, 3, 0), 6, 4)
        a[hole & (b >= 0)] = b[hole & (b >= 0)]
        coals = hole & (y > 22 + (x * 7 + f * 3) % 3)
        a[coals] = np.array([226, 160, 249, 216])[(x * 5 + y * 3 + f * 2) % 4][coals]
        for i in (11, 17, 23):  # bars before it
            a[4:27, i:i + 2] = np.where(hole[4:27, i:i + 2], np.array([[108, 111]]), a[4:27, i:i + 2])
        a[13:18, 31:34], a[12:19, 32] = [[161, 163, 166]] * 5, 160
        for j in (40, 43, 46):  # the ash door
            a[j, 9:27] = np.where((np.arange(18) + f * 2 + j) % 5 < 2, 216, 219)
            a[j + 1, 9:27] = 111
        return a

    def coal(self):
        """A heap of coal behind boards, 64 by 112, for the lower part of a wall."""
        rng = np.random.default_rng(651)
        a = np.full((112, 64), -1)
        x = np.arange(64)
        top = 34 + 13 * np.cos(2 * np.pi * (x - 30) / 64 + np.pi) + 3 * np.sin(4 * np.pi * x / 64)
        y = np.arange(112)[:, None]
        a[y > top[None] + 5] = 7
        lumps = sorted((float(j + rng.uniform(-3, 3)), float(i + rng.uniform(-3, 3))) for j in range(18, 84, 6) for i in range(0, 64, 8))
        for cy, cx in lumps:
            if cy < top[int(cx) % 64] + 2:
                continue
            R = rng.uniform(4.4, 7)
            t = np.sort(rng.uniform(0, 2 * np.pi, 7))
            P = [(9 + R * np.cos(q), 9 + .8 * R * np.sin(q)) for q in t]
            c = 9 + rng.uniform(-1.5, 1.5), 9 + rng.uniform(-1, 1)
            cut = lambda P: shape(18, 18, lambda d, k: d.polygon([(u * k, v * k) for u, v in P], fill=255))
            up = [p for p in P if p[1] < 9.6]
            whole, lit = cut(P), cut([*up, c, c])  # a face that looks up, and the rest
            q = np.where(whole, int(rng.integers(108, 111)), -1)
            q[whole & (np.arange(18)[None] > c[0]) & ~lit] = 111
            q[lit] = int(rng.integers(100, 105))
            q[lit & (np.arange(18)[None] < c[0] - 1)] = int(rng.integers(95, 100))
            q[whole & ~np.roll(whole, 1, 0) & lit] = 90
            q[whole & ~np.roll(whole, -1, 0)] = 5
            lay(a[:92], q, int(cx) - 9, int(cy) - 9)
        for n, j in enumerate((70, 84, 98)):  # the boards
            v = wood(64, 14, 655 + n, .42 + .05 * n, .08, "h")
            v[0], v[1], v[12], v[13] = v[0] - .22, v[1] - .1, v[12] + .16, .97
            a[j:j + 14] = tone(WEATHERED, v)
        for x0 in (0, 58):
            a[64:, x0:x0 + 6] = tone(WEATHERED, edge(wood(6, 48, 659 + x0, .34), 0, 0, 6, 48, .22))
            for j in (75, 89, 103):
                a[j:j + 2, x0 + 2:x0 + 4] = [[96, 104], [104, 111]]
        return a

    def shovel(self):
        """For the heap, 30 by 70: the rest of its blade is behind the boards."""
        a = np.full((72, 30), -1)
        for j in range(8, 58):
            i = int(round(22 - (j - 8) * .26))
            a[j, i:i + 3] = [62, 66, 71]
        a[2:9, 18:28] = art("..gggggg..\n.gGGGGGgd.\ngGd...gGgd\ngG.....gGd\n.gGd..gGd.\n..gGGGGd..\n...gGGd...", {"g": 66, "G": 63, "d": 72})
        blade = shape(30, 72, lambda d, k: d.polygon([(q * k, w * k) for q, w in ((5, 51), (17, 54), (14, 70), (8, 74), (2, 68))], fill=255))
        y, x = np.mgrid[0:72, 0:30]
        a[blade] = tone([88, 92, 97, 101, 104, 107, 109], .15 + .035 * (x - 3) + .012 * (y - 50))[blade]
        a[blade & ~np.roll(blade, 1, 0)] = 84
        a[52:60, 9:12] = [96, 100, 106]
        return a[:70]

    # ---- the boathouse and the steamer ----
    def hull(self):
        """White strakes, a thin gold line, and the dark foot that stands in the water. The line and her name are in the upper half,
        so that one sees them from all over a pier."""
        y = np.arange(128)
        g = fuzz(64, 128, 9, 1.4, 701)
        v = np.array([.07, .1, .12, .14, .15, .16, .17, .18, .19, .2, .23, .3])[(y - 10) % 12][:, None] + .04 * g
        a = tone(WHITE, v)
        for j, x in ((11, 20), (23, 51), (35, 8), (47, 38), (59, 60), (71, 27), (83, 45)):  # butts and nails
            a[j:j + 10, x] = 89
            a[j + 3:j + 9:5, x - 2] = a[j + 3:j + 9:5, x + 2] = 92
        a[:8] = np.array([80, 80, 82, 84, 86, 90, 96, 102])[:, None]
        a[8], a[9] = 92, 88
        a[14], a[15], a[16] = 161, 163, 166
        y = y[:, None]
        foot = 106 + .7 * fuzz(64, 1, 6, 1, 702)
        a = np.where((y > foot - 3.2 - 1.3 * fuzz(64, 1, 2, 1, 703)) & (y <= foot), np.where(y > foot - 1.6, 97, 91), a)  # a dirty rim
        a = np.where(y > foot, tone(IRON, .42 + .016 * (y - 106) + .05 * g + .5 * (v - .16)), a)
        weed = fuzz(64, 128, .9, 3.4, 704) + (y - 120) / 9
        return np.where((weed > .75) & (y > 106), np.where(weed > 1.3, 125, 123), a)

    def letters(self, text, h=24):
        """Gilt letters with split feet and spurs, as on a playbill, with their shadow. -> a see-through picture"""
        T = 4.6
        def stem(p, x, y0=0, y1=None, w=T):
            y1, m = y1 or h, (y0 + (y1 or h)) / 2
            p((x - 2.6, y0), (x + w / 2, y0 + 2), (x + w + 2.6, y0), (x + w, y0 + 4), (x + w, m - 2), (x + w + 1.7, m), (x + w, m + 2), (x + w, y1 - 4), (x + w + 2.6, y1), (x + w / 2, y1 - 2), (x - 2.6, y1), (x, y1 - 4), (x, m + 2), (x - 1.7, m), (x, m - 2), (x, y0 + 4))
        def arm(p, x0, x1, y, up, t=2.6):  # its end is a wedge that points up, down or both ways (0)
            p((x0, y - t / 2), (x1 - 3.4, y - t / 2), (x1 - .4, y - (4.6 if up >= 0 else t / 2)), (x1 + .6, y), (x1 - .4, y + (4.6 if up <= 0 else t / 2)), (x1 - 3.4, y + t / 2), (x0, y + t / 2))
        def draw(c, p):
            if c in "EL":
                stem(p, 3)
                arm(p, 6, 16.4, h - 1.4, 1)
                if c == "E":
                    arm(p, 6, 16, 1.4, -1)
                    arm(p, 6, 12.6, h / 2, 0, 2.2)
                return 18
            if c == "I":
                stem(p, 3)
                return 11
            if c == "N":
                stem(p, 2.6, w=3)
                stem(p, 15.4, w=3)
                p((2, 0), (7.6, 0), (18.4, h), (14, h))
                return 21
            if c in "AV":
                f = (lambda q: q) if c == "V" else (lambda q: h - q)
                p((2.6, f(2)), (7.6, f(2)), (12.4, f(h - 8)), (10.4, f(h)), (9.2, f(h)))       # the broad stroke
                p((16.6, f(2)), (14, f(2)), (9.4, f(h)), (11, f(h)))                          # the fine one
                p((.4, f(0)), (9.6, f(0)), (7.6, f(3)), (2.8, f(3)))
                p((12, f(0)), (19.4, f(0)), (17, f(3)), (13.6, f(3)))
                if c == "A":
                    p((5, 14.4), (15.4, 14.4), (15.8, 16.6), (11.4, 16.6), (10.2, 19), (9, 16.6), (4.4, 16.6))
                return 20
            if c == "G":
                q = [(10 + rx * np.cos(np.radians(t)), h / 2 + ry * np.sin(np.radians(t))) for rx, ry, a0, a1 in ((9.4, h / 2, -42, -322), (4.6, h / 2 - 2.6, -322, -42)) for t in np.linspace(a0, a1, 24)]
                p(*q)
                p((14.6, 1), (17.4, 0), (17.4, 8), (15.6, 6))
                p((10.6, h * .54), (19.6, h * .54), (17.8, h * .54 + 2.8), (17.8, h), (14.6, h - 2.6), (14.6, h * .54 + 2.8))
                return 21
        out = []
        for c in text:
            n = []
            m = shape(24, h + 1, lambda d, k: n.append(draw(c, lambda *q: d.polygon([(u * k, v * k) for u, v in q], fill=255))))
            out.append(np.pad(m[:, :n[0]], ((0, 0), (0, 1))))
        m = np.pad(np.concatenate(out, 1), ((2, 4), (2, 4)))
        y = np.arange(m.shape[0])[:, None]
        a = np.full(m.shape, -1)
        roll = lambda q, j, i: np.roll(np.roll(q, j, 0), i, 1)
        for k in (3, 2):
            a[roll(m, k, k)] = 236 if k == 3 else 238
        a[roll(m, 1, 0) | roll(m, -1, 0) | roll(m, 0, 1) | roll(m, 0, -1)] = 79
        a[m] = np.broadcast_to(tone([160, 161, 162, 162, 163, 163, 164, 164, 165], (y - 2) / h), m.shape)[m]
        a[m & ~roll(m, 1, 0)] = 225
        a[m & ~roll(m, -1, 0)] = 166
        return a

    def name(self):
        """What is painted on her bow."""
        a = self.letters("EVANGELINE")
        swash = art(SWASH, {"g": 163, "G": 161, "d": 166})
        b = np.full((a.shape[0], a.shape[1] + 42), -1)
        for q, x, y in ((a, 21, 0), (swash, 0, 9), (swash[:, ::-1], b.shape[1] - 17, 9)):
            lay(b, q, x, y)
        return b

    def fretwork(self, a):
        """Gingerbread along the top of a white wall, 18 high, and its shadow."""
        w = a.shape[1]
        cut = np.tile(art(GINGER, {"w": 1, "s": 2, ".": 0}), (1, w // 16))
        for j in range(cut.shape[0]):
            a[j] = np.where(cut[j] == 1, 81, np.where(cut[j] == 2, 89, 104))
        up = (cut == 1) & (np.roll(cut, 1, 0) != 1)
        a[:cut.shape[0]][up] = 80
        s = np.concatenate([cut > 0, np.zeros((6, w), bool)])
        for k, q in ((3, 7), (5, 4)):
            m = np.roll(s, k, 0) & ~s
            m[:cut.shape[0] - 7] = False
            t = a[:s.shape[0]]
            t[m & (t < 100) & (t > 79)] = self.shade(t, q)[m & (t < 100) & (t > 79)]
        a[0], a[1], a[2] = 82, 80, 90
        return a

    def deck(self):
        """The cabins of the steamer: a louvred door, a window with the lamp lit, a life ring."""
        x, y = np.arange(128), np.arange(128)[:, None]
        v = np.array([.3, .06, .1, .12, .13, .14, .16, .2])[x % 8][None] + .05 * fuzz(128, 128, .8, 14, 711) + .0006 * y
        a = self.fretwork(tone(WHITE, v))
        a[114:128] = tone([118, 119, 120, 121, 122, 123, 124], np.linspace(.1, .95, 14))[:, None]
        a[113], a[114] = 96, 117
        def frame(x0, y0, x1, y1):
            a[y0 + 2:y1 + 2, x0 + 2:x1 + 2] = self.shade(a[y0 + 2:y1 + 2, x0 + 2:x1 + 2], 9)
            a[y0:y1, x0:x1] = 83
            a[y0, x0:x1], a[y0:y1, x0], a[y1 - 1, x0:x1], a[y0:y1, x1 - 1] = 80, 81, 95, 93
        frame(10, 29, 50, 115)
        q = np.full((81, 32), 120)  # the door
        for j0, j1 in ((5, 38), (43, 75)):
            for j in range(j0, j1):
                q[j, 5:27] = (118, 120, 122, 125)[(j - j0) % 4]
            q[j0 - 1, 4:28], q[j1, 4:28], q[j0 - 1:j1, 4], q[j0 - 1:j1, 27] = 124, 117, 124, 118
        q[0], q[80], q[:, 0], q[:, 31], q[:, 15:17] = 117, 124, 118, 124, [119, 121]
        a[33:114, 14:46] = q
        lay(a, self.ball(2.6, BRASS[:9]), 38, 69)
        a[74:77, 41:43] = [[163, 165]] * 3
        frame(66, 34, 114, 85)  # the window
        gx, gy = np.arange(40)[None], np.arange(43)[:, None]
        glass = tone([225, 226, 160, 161, 162, 163, 164, 165], np.hypot(gx - 10, gy - 24) / 36)
        lace = abs(gx - 19.5) > 9 + 9.5 * np.clip(gy / 22, 0, 1) ** .7
        glass = np.where(lace, np.where((gx + 2 * gy) % 5 == 0, 86, 81), glass)
        lay(glass, art(TABLELAMP, {"y": 162, "Y": 226, "W": 4, "o": 164, "g": 166, "G": 165, "d": 76, "w": 162})[2:], 4, 23)
        a[38:81, 70:110] = glass
        a[59:61, 70:110], a[38:81, 89:91] = [[81], [92]], [81, 90]
        a[38, 70:110], a[38:81, 69] = 97, 95
        a[82:86, 63:117], a[82, 63:117], a[85, 63:117] = 84, 80, 97
        a[86:88, 65:117] = self.shade(a[86:88, 65:117], 8)
        y, x = np.mgrid[-9:10, -9:10]
        d, t = np.hypot(x, y), (np.degrees(np.arctan2(y, x)) + 405) % 90
        ring = np.where((d < 9.4) & (d > 4.4), np.where(t < 34, 33, np.where(y + x * .4 < 2, 80, 86)), -1)
        ring[(ring == 33) & (y + x * .4 > 2)] = 37
        ring[(d < 9.4) & (d > 8.4) & (ring >= 80)] = 91
        s = a[92:111, 82:101]
        s[ring >= 0] = self.shade(s[ring >= 0], 10)
        lay(a, ring, 81, 91)
        return a

    def wheel(self):
        """The paddle wheel in its white box; it has been turning."""
        y, x = np.mgrid[0:128, 0:128]
        u, v = x - 63.5, y - 65.5
        d = np.hypot(u, v)
        a = tone(WHITE, np.array([.04, .1, .13, .15, .16, .18, .24, .4])[y % 8] + .04 * fuzz(128, 128, 9, 1.2, 721))
        inside = d < 60.6
        a[(d < 62.6)] = 163
        a[(d < 62.6) & (v < -20)], a[(d < 62.6) & (v > 30)] = 161, 166
        a[inside] = tone([110, 111, 7, 6, 8], .2 + (60 - d) / 90 + .12 * fuzz(128, 128, 9, 9, 722))[inside]
        a[inside & (d > 57) & (v < 0)] = 8
        red = [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]  # these fade together
        turn = np.pi / 12
        def bar(k, r0, r1, half, dark=0.):  # a plank from r0 to r1 along spoke k
            c, s = np.cos(k * np.pi / 6 + turn), np.sin(k * np.pi / 6 + turn)
            along, across = u * c + v * s, v * c - u * s
            on = (along > r0) & (along < r1) & (abs(across) < half)
            return on & inside, tone(red, .42 + .34 * across / half * (np.sign(c) if abs(c) > .2 else 1) + dark + .06 * fuzz(128, 128, 1.5, 1.5, 723))
        for back in (1, 0):  # the far rim, then the near one
            for k in range(12):
                on, c = bar(k + .5 * back, 8, 47, 1.5 if back else 2.2, .3 * back)
                a[on] = c[on]
            for r, n in ((50, 2.6), (30, 1.9)):
                on = (abs(d - r) < n * (.55 if back else 1)) & inside
                a[on] = tone(red, .4 + .3 * (v * .85 + u * .4) / r * np.sign(d - r + .01) + .34 * back)[on]
            if back:
                a[inside] = np.where((a[inside] > 28) & (a[inside] < 48), self.shade(a[inside], 9), a[inside])
        for k in range(12):  # the paddles, with their bolts
            on, c = bar(k, 40, 59.4, 4.4, -.02)
            a[on] = c[on]
            a[on & ~(np.roll(on, 1, 0) & np.roll(on, -1, 0) & np.roll(on, 1, 1) & np.roll(on, -1, 1)) & (v * .8 + u * .3 > 0)] = 44
            for r in (45, 55):
                i, j = int(round(63.5 + r * np.cos(k * np.pi / 6 + turn))), int(round(65.5 + r * np.sin(k * np.pi / 6 + turn)))
                a[j, i], a[min(127, j + 1), i] = 97, 109
        hub = d < 11
        a[hub] = tone(red, .4 + .4 * (v * .85 + u * .4) / 11)[hub]
        a[(d < 11) & (d > 9.6)] = np.where(v + u * .4 < 0, 32, 44)[(d < 11) & (d > 9.6)]
        a[d < 5.6] = tone(IRON, .35 + .4 * (v * .85 + u * .4) / 6)[d < 5.6]
        a[d < 1.6] = 88
        for k in range(6):
            i, j = int(round(63.5 + 7.8 * np.cos(k * np.pi / 3))), int(round(65.5 + 7.8 * np.sin(k * np.pi / 3)))
            a[j, i] = 96
        rng = np.random.default_rng(724)
        wet = y + 5 * fuzz(128, 128, 3, 2, 725)
        low = inside & (wet > 100) & (a > 28) & (a < 48)
        a[low] = self.shade(a, 5)[low]
        shine = fuzz(128, 128, 1.1, 2.6, 726)
        a[low & (shine > .75)] = 26
        a[low & (shine > 1.15)] = 91
        for q in range(34):  # drops
            i, j, n = int(rng.integers(16, 112)), int(rng.integers(96, 122)), int(rng.integers(2, 6))
            a[j:j + n, i] = np.where(inside[j:j + n, i], 195 if q % 3 else 81, a[j:j + n, i])
        foam = 121 + 1.6 * fuzz(128, 1, 4, 1, 727)[0]
        sea = y > foam[None]
        a[sea] = tone([204, 205, 206, 207, 240, 241], (y - foam[None]) / 8 + .12 * fuzz(128, 128, 3, .8, 728))[sea]
        a[sea & (y < foam[None] + 1.4)] = np.where(x % 5 < 3, 81, 87)[sea & (y < foam[None] + 1.4)]
        return a

    def saloon(self):
        """Behind the counter of the saloon: a mirror, and coffee, cups, cane syrup and hot beignets."""
        W = OAK[4:] + [79]
        v = wood(128, 128, 731, .46, .06)
        for j, e in ((0, -.3), (1, -.16), (2, -.04), (3, .1), (4, .26), (5, -.1), (6, .16), (7, .3)):
            v[j] += e
        for x0 in range(0, 128, 32):  # panels under the counter
            panel(v, x0 + 3, 93, x0 + 29, 120)
            v[90:, x0] += .2
        v[123], v[124], v[127] = v[123] + .2, v[124] - .22, v[127] + .3
        a = tone(W, v)
        x, y = np.arange(128)[None], np.arange(128)[:, None]
        for x0, x1 in ((2, 34), (94, 126)):  # shelves in their niches
            a[10:80, x0:x1] = tone([72, 74, 75, 76, 77, 78, 79], .35 + .5 * np.clip((16 - y[10:80]) / 6, 0, 1) + .1 * fuzz(32, 70, .8, 9, 732 + x0))
            a[10:80, x0:x0 + 2], a[10:80, x1 - 1], a[9, x0:x1] = [66, 71], 67, 77
            for j in (32, 56):
                a[j:j + 4, x0 + 2:x1 - 1] = np.array([64, 67, 72, 78])[:, None]
                a[j + 4:j + 7, x0 + 2:x1 - 1] = self.shade(a[j + 4:j + 7, x0 + 2:x1 - 1], 7)
        u = (x - 63.5) / 25  # the mirror: an arch in gilt, with the lamps of the room in it
        top = 14 + 12 * (1 - np.sqrt(np.clip(1 - u ** 2, 0, 1)))
        def arch(m):
            return (abs(x - 63.5) < 25 + m) & (y > np.where(abs(u) < 1, top, 26) - m) & (y < 76 + m)
        a[8:80] = np.where(np.roll(np.roll(arch(4), 2, 0), 2, 1)[8:80] & (x > 34) & (x < 94), self.shade(a[8:80], 9), a[8:80])
        for m, c0, c1 in ((4, 160, 166), (3, 162, 165), (2, 165, 163), (1, 79, 79)):
            on = arch(m)
            a[on] = np.where(y + .3 * x < 58, c0, c1)[on] if m > 1 else 79
        glass = arch(0)
        room = tone([146, 147, 148, 149, 150, 151, 238, 239], .16 + (abs(y - 40) / 44) ** 1.4 * .8 + .05 * fuzz(128, 128, 7, 7, 733))
        a[glass] = room[glass]
        gleam = ((x + y) % 64 < 7) | ((x + y) % 64 > 60)
        a[glass & gleam] = np.broadcast_to(tone([131, 133, 135, 137, 139], (y - 14) / 64), a.shape)[glass & gleam]
        for cx, cy, q in ((52, 32, 3.2), (75, 32, 3.2)):  # two lamps, far away
            d = np.hypot(x - cx, y - cy)
            for m, c in ((q * 2.2, 164), (q * 1.5, 162), (q, 160), (q * .55, 4)):
                a[glass & (d < m)] = c
        lay(a, art(CREST, {"g": 162, "G": 160, "d": 166}), 52, 3)
        a[80:88] = tone(OAK, np.array([.0, .08, .16, .3, .4, .5, .66, .9]))[:, None]  # the counter
        a[88:91] = self.shade(a[88:91], 8)
        blue = {"w": 81, "s": 88, "b": 198, "k": 104}
        pot = {"h": 98, "H": 88, "d": 105, "k": 109, "K": 100, "s": 99}
        copper = {"h": 64, "H": 57, "d": 71, "k": 166, "K": 162, "s": 66}
        syrup = lambda c0, c1, c2: {"k": 76, "K": 131, "c": c1, "C": c0, "d": c1, "D": c2, "w": 81, "l": 121}
        cup, gold, dark, copper = art(CUP, blue), art(SYRUP, syrup(161, 165, 167)), art(SYRUP, syrup(64, 70, 75)), art(POT, copper)
        for q, x0, floor in ((copper, 5, 32), (cup, 20, 32), (cup, 26, 32), (cup, 23, 27), (gold, 6, 56), (dark, 21, 56), (art(JUG, blue), 5, 80), (cup, 16, 80), (cup, 24, 80), (cup, 20, 75),
                             (dark, 99, 32), (gold, 113, 32), (art(POT, pot), 98, 56), (cup, 113, 56), (cup, 118, 56), (cup, 116, 51), (copper, 97, 80),
                             (art(BEIGNETS, {"w": 80, "W": 83, "b": 58, "d": 65, "p": 81, "P": 86, "s": 92}), 50, 83), (art(TABLELAMP, {"y": 160, "Y": 226, "W": 4, "o": 163, "g": 162, "G": 160, "d": 165, "w": 161}), 111, 81)):
            lay(a, q, x0, floor - q.shape[0])
        a[107:109], a[109], a[110:112] = np.array([[161], [164]]), 166, self.shade(a[110:112], 8)  # a brass rail for the feet
        for x0 in (15, 79):
            a[107:114, x0:x0 + 3] = [160, 162, 165]
        return a

    def pier(self):
        """Piles and beams, night behind them; 64 by 64, and the same again below, because Doom repeats walls only every 128."""
        y, x = np.mgrid[0:64, 0:64]
        a = tone([2, 1, 0, 0, 7, 0], .45 + .3 * fuzz(64, 64, 6, 2, 741))
        a[fuzz(64, 64, 2.6, .8, 742) > 1.05] = 241
        grey = [131, 134, 137, 139, 141, 142, 143, 237, 238, 239]
        g = fuzz(64, 64, 5, 5, 743)
        for s in (-1, 1):  # braces, from every second joint down to the next ones
            for i in (-64, 0, 64):
                for j in (-64, 0, 64):
                    d = ((x - 42 - i) * 2 + (y - 77 - j) * s) / 5 ** .5
                    on = (abs(d) < 3.6) & (y >= 13 + j) & (y <= 77 + j) & ((x - 42 - i) * s >= -1)
                    a[on] = tone(grey, .56 + .05 * d + .1 * g + .2 * (d > 2.6) - .14 * (d < -2.6))[on]
        for x0 in (4, 36):  # the piles
            u = (np.arange(13) - 5) / 6.5
            v = .3 + .46 * u ** 2 + .16 * u + .09 * fuzz(64, 64, .7, 12, 745 + x0)[:, :13]
            for j in (19, 46) if x0 == 4 else (7, 37):  # checks in the wood
                v[j:j + 9, 5] += .4
            a[:, x0:x0 + 13] = tone(grey, v)
            a[:, x0 + 13:x0 + 15] = self.shade(a[:, x0 + 13:x0 + 15], 12)
        v = wood(64, 11, 749, .3, .09, "h")
        v[0], v[1], v[9], v[10] = v[0] - .2, v[1] - .1, v[9] + .16, v[10] + .4
        a[8:19] = tone(grey, v)
        a[19:22] = self.shade(a[19:22], 12)
        for x0 in (9, 41):
            a[12:16, x0:x0 + 4] = [[92, 96, 99, 104], [96, 90, 100, 108], [99, 100, 104, 109], [104, 108, 109, 111]]
        return np.concatenate([a, a])

    def shore(self):
        """The far side of the bayou by night, 256 wide. Its top is the same dark wood that stands at the foot of the sky."""
        w, sea = 256, 90
        y, x = np.arange(128)[:, None], np.arange(w)[None]
        rng = np.random.default_rng(751)
        a, e = np.zeros((128, w), int), 0
        steps = (0, 206), (24, 206), (44, 205), (58, 204), (68, 254), (79, 72), (86, 69), (91, 66)
        for (j0, c0), (j1, c1) in zip(steps, steps[1:]):  # the last light, mixed in lines and not in dots: so it stays calm far away
            for j in range(j0, j1):
                e += (j - j0) / (j1 - j0)
                a[j], e = (c1, e - 1) if e >= .5 else (c0, e)
        a[:sea] = np.where(y[:sea] < 20 + 7 * fuzz(w, 1, 8, 1, 752) + 4 * fuzz(w, 1, 1.5, 1, 753), 206, a[:sea])  # the wood, too far to tell one tree from another
        lay(a, self.far_trees(w, 18, 754, 207), 0, sea - 16)
        def trunk(i, foot, wide, c, top=0):
            for j in range(top, foot):
                q = wide * (.55 + .45 * j / foot) + wide * 1.7 * max(0, (j - foot + 13) / 13) ** 2
                k = i + 1.5 * np.sin(j / 23 + i)
                a[j, np.arange(int(round(k - q)), int(round(k + q)) + 1) % w] = c
        for _ in range(22):  # stems in the mist
            trunk(int(rng.integers(0, w)), sea - int(rng.integers(0, 3)), rng.uniform(.3, .9), 207 if rng.random() < .4 else 240, 14)
        canopy = 14 + 6 * fuzz(w, 1, 11, 1, 755) + 3 * fuzz(w, 1, 1.4, 1, 756)
        a[:60] = np.where(y[:60] < canopy, np.where(y[:60] < 5 + 2 * fuzz(w, 1, 2, 1, 757), 206, 240), a[:60])
        def moss(i, j, wide, long, c):  # one beard of it
            for q in range(-wide, wide + 1):
                n = int(long * (1 - (q / (wide + .7)) ** 2) * rng.uniform(.72, 1))
                a[j:j + n, (i + q) % w] = c
        for i in range(0, w, 9):
            moss(i + int(rng.integers(-3, 4)), int(canopy[0, i]) - 1, int(rng.integers(1, 3)), int(rng.integers(6, 20)), 240)
        for i, foot, wide in ((14, 95, 3.6), (62, 92, 2.2), (94, 97, 4.6), (146, 93, 2.6), (174, 96, 3.8), (244, 94, 3.2)):  # the cypresses in front
            trunk(i, foot, wide, 243)
            for side, j in ((-1, 27), (1, 33), (-1, 45), (1, 51)):
                j, n = j + int(rng.integers(-5, 6)), int(rng.integers(12, 25))
                for k in range(n):
                    a[j - int(k * .35):j - int(k * .35) + 2, (i + side * k) % w] = 243
                for k in range(5, n + 2, 6):
                    moss(i + side * k, j - int(k * .35), 2, int(rng.integers(9, 21)), 243)
            a[foot - 40:foot - 2, (i - int(wide * .8)) % w] = np.where(rng.random(38) < .8, 126, 243)  # a little green in their bark
            for q in (-3.1, -2.2, 2.4, 3.3):  # knees
                k, n = int(i + q * wide + rng.integers(-1, 2)), int(rng.integers(3, 8))
                for m in range(n):
                    a[foot + 1 - m, np.arange(k - (n - m) // 4, k + (n - m) // 4 + 1) % w] = 243 if m < n - 1 else 126
        a[73:98, 118:120], a[72:74, 113:121] = 243, 243  # one lantern on a post, one in a boat
        lay(a, art(PIROGUE, {"k": 243, "h": 126, "m": 243}), 192, 71)
        lamps = ((114, 77), (216, 78))
        for cx, cy in lamps:
            d = np.hypot(x - cx, y - cy)
            for r, c, on in ((8.5, 235, (x + 2 * y) % 4 == 0), (6, 233, (x + y) % 2 == 0), (3.9, 219, y > 0), (3, 216, y > 0), (2.2, 249, y > 0), (1.5, 226, y > 0)):
                a[(d < r) & on & (y < sea)] = c
        for j in range(sea + 1, 128):  # still water
            k = sea - int((j - sea) * 1.9)
            row = np.roll(a[max(2, k)], int(round(1.4 * np.sin(j * 1.9))))
            a[j] = np.where(a[j] > 0, a[j], self.shade(row, 3 + (j - sea) // 9))
            if (j - sea) % 3 == 2:
                a[j] = np.where((fuzz(w, 1, 7, 1, 760 + j)[0] > -.2) | (a[j] == 254), 207, a[j])
        for cx, cy in lamps:
            for j in range(sea + 4, 126, 2):
                n = int(rng.integers(1, 5))
                i = cx - n // 2 + int(rng.integers(-1, 2))
                a[j, i:i + n] = (249, 217, 222)[min(2, (j - sea) // 13)]
        for q in range(150):  # reeds
            i, n, foot = int(rng.normal(*((34, 15), (132, 10), (166, 9), (250, 13))[q % 4])) % w, int(rng.integers(9, 27)), int(rng.integers(120, 130))
            lean = rng.uniform(-.22, .22)
            for m in range(n):
                if foot - m < 128:
                    a[foot - m, int(i + lean * m * m / 9) % w] = (126, 124, 123)[min(2, m * 3 // n)] if q % 3 else 243
            if q % 11 == 0:
                a[max(0, foot - n - 4):foot - n + 1, int(i + lean * n * n / 9) % w] = 75
        return a

    def rail(self):
        """The railing of the upper deck, 64 by 40; one looks through it."""
        a = np.full((40, 64), -1)
        a[5:35] = np.tile(art(BALUSTER, {"w": 82, "W": 80, "d": 92, "D": 96}), (1, 4))
        a[:5] = np.array([80, 80, 84, 90, 99])[:, None]
        a[34:38] = np.array([80, 83, 88, 98])[:, None]
        a[:, :4], a[:, 60:] = [83, 86, 90, 97], [94, 80, 81, 82]  # half a post at either end
        a[[6, 32], :4], a[[6, 32], 60:] = 97, 97
        return a

    def net(self):
        """A fishing net hung up to dry, with its corks, and what was in it: 64 by 64, see-through."""
        y, x = np.mgrid[0:64, 0:64]
        sag = 45 + 6 * np.cos(2 * np.pi * x / 32)
        slack = y + 1.6 * np.cos(2 * np.pi * x / 32)
        u, v = (x + slack) % 8, (x - slack) % 8
        a = np.full((64, 64), -1)
        mesh = ((u < 1) | (v < 1)) & (y > 3) & (y < sag)
        a[mesh] = np.where((x + y) % 3 == 0, 131, 135)[mesh]
        a[((u < 1) & (v < 1) | (u < 1) & (v > 7)) & mesh] = 129  # knots
        a[abs(y - sag) < .8] = 133
        rope = 3 + 1.2 * np.cos(2 * np.pi * x / 32)
        a[abs(y - rope) < 1.2] = np.where((x + y) % 4 < 2, 132, 139)[abs(y - rope) < 1.2]
        for i in range(3, 64, 11):  # corks
            j = int(round(3 + 1.2 * np.cos(2 * np.pi * i / 32)))
            lay(a, art(".ccc.\ncCCcd\nccccd\n.cdd.", {"c": 59, "C": 54, "d": 68}), i - 2, j - 1)
        for i in (0, 32):  # sinkers
            a[50:53, i:i + 2] = 104
        q = art(CREEL, {"r": 216, "R": 211, "k": 0, "b": 68, "B": 62, "d": 74, "o": 135})
        a[62 - q.shape[0] - 16:62 - q.shape[0], 40] = 134
        lay(a, q, 29, 63 - q.shape[0])
        return a

    def cobbles(self):
        """The floor of the cellars, worn by three generations of cooks."""
        a = self.cobble(64, 64, 6, 7, 801, ((97, 99, 101, 102, 104, 105, 107), (135, 137, 138, 139, 140, 141, 143), (137, 139, 140, 141, 142, 143, 237)))
        worn = fuzz(64, 64, 2.2, 1.8, 802) > .8
        return np.where(worn & (a != 238), np.where(a < 112, 98, 135), a)

    def strakes(self, R, wide, seam, seed, base=.42, by=.1, nails=None):
        """Long planks of one width, for a dock or a deck."""
        rng, g = np.random.default_rng(seed), fuzz(64, 64, 12, .7, seed) * .1 + fuzz(64, 64, 3, 1.4, seed + 1) * .05
        v = np.zeros((64, 64))
        for n, j in enumerate(range(0, 64, wide)):
            cut = int(rng.integers(0, 64))
            v[j:j + wide] = np.where((np.arange(64) - cut) % 64 < 40, *rng.uniform(base - by, base + by, 2))[None]
            v[j:j + wide - 1, cut], v[j:j + wide - 1, (cut + 40) % 64] = seam - .2, seam - .2
        v += g
        v[wide - 1::wide] = seam
        v[::wide] -= .06
        a = tone(R, v)
        if nails:
            for j in range(0, 64, wide):
                for i in (6, 38):
                    a[j + 2:j + wide - 1:max(2, wide - 5), i] = nails
        return a

    def saloon_carpet(self):
        """Dark red, with a gilt trellis and a flower in every opening; it goes on for ever."""
        y, x = np.mgrid[0:64, 0:64]
        a = tone([38, 39, 40, 41, 42], .5 + .16 * fuzz(64, 64, 3, 1.2, 821) + .14 * (np.arange(64) % 2)[:, None])
        u, v = (x + y) % 16, (x - y) % 16
        a[(u == 0) | (v == 0)] = 165
        a[(u == 0) & (v == 0)] = 162
        a[((u == 1) & (v > 1)) | ((v == 1) & (u > 1))] = 44
        q = art(FLOWER, {"g": 163, "w": 131, "l": 122, "b": 206})
        for j in range(0, 64, 16):
            for i in range(0, 64, 8):
                lay(a, q, i + 5, j + 5 + 8 * (i // 8 % 2) - 8)
        return a

    def walls(self):
        """All patches, by name. WK: a wall of that name; WP: a part, or something only the old levels wear."""
        sage, cherry = [152, 153, 154, 155, 156, 157, 158, 159, 9, 10], [31, 33, 35, 234, 235, 40, 41, 42, 43, 44, 45, 46]
        cellar = self.cellar()
        old = self.books(256, 32, 4, 31, {0: (("clock", 100), ("vase", 230)), 1: (("globe", 28), ("pile", 170)), 2: (("puppy", 140),), 3: (("toaster", 70), ("clock", 210))})
        return dict(WKPAPER1=self.papered(self.damask), WKPAPER2=self.papered(self.stripes), WKPAPER3=self.papered(self.roses), WKPANEL=self.panelled(), WKBOOKS=self.library(),
                    WKWINDOW=self.window(), WKPORTRT=self.portrait(), WKKITCHN=self.kitchen(), WKBRICK=self.brick(), WPCLAP=self.siding(), WPSHUTTR=self.shutters(),
                    WKHEDGE=self.hedge(), WKSTABLE=self.stable(), WKSTALL=self.stall(), WKGATE=self.gate(), WKDOOR1=self.door(), WKDOOR2=self.door(64, seed=115), WKDOOR3=self.barn_door(),
                    WKTRIM=self.trim(), WKSTEP=self.riser(64, 16), WKSTONE=self.rubble(), WKSIGN=self.sign(), WPHEARTH=self.hearth(), SKY1=self.sky(),
                    **{f"WPFIRE{i}": self.fire(i) for i in range(4)},
                    WPROOM1=self.room(self.damask), WPROOM2=self.room(self.stripes), WPROOM3=self.room(self.roses), WPROOM4=self.room(), WPROOM5=self.room(None, WHITE, .24), WPROOM6=self.room(None, sage, .3),
                    WPIVY=self.ivy(), WPCOBBLE=self.cobble(), WPMOSS=self.rubble(moss=.75), WPPIPES=self.pipes(), WPCLOCKS=self.clocks(), WPGEARS=self.gears(), WPBOARDS=self.boards(), WPYEW=self.hedge(top=False),
                    WPBOOKS1=old[:, :128], WPBOOKS2=old[:, 128:], WPBOOKS3=self.books(128, 28, 2, 35, {0: (("pile", 34),), 1: (("clock", 84),)}), WPGLASS=self.stained(), WPLIFT=self.lift(), WPVELVET=self.curtain(),
                    WPPOST=self.pilaster(), WPSTOP=self.stop(), WPKEYB=self.stop((195, 200, 204)), WPKEYR=self.stop((174, 178, 185)), WPKEYY=self.stop((228, 231, 163)),
                    WPGLOW=self.glow(), WPGLOWB=self.glow(R=[193, 195, 197, 198, 199, 200, 202, 204]), WPLAMPS=self.sconces(),
                    WPFENCE=self.fence(), WPFENCEL=self.fence(1), WPFENCER=self.fence(0, 1), WPGRILL=self.grille(), WPGRILLL=self.grille(32, (1, 0)), WPGRILLR=self.grille(32, (0, 1)), WPGRILLB=self.grille(64, (1, 1)),
                    WPREEDS=self.reeds(), WPKERB=self.kerb(), WPMIND=self.warning(), **{f"WPLION{i + 1}": self.spout(i) for i in range(3)},
                    WPPULL1=self.pull(0), WPPULL2=self.pull(1), WPEXIT1=self.pull(0, 1), WPEXIT2=self.pull(1, 1), WPOUT=self.way_out(), WPEXIT=self.exit_sign(),
                    WPDOOR4=self.door(128, 128, cherry, 151, .3), WPDOOR1=self.door(128, 96, sage, 155, .3), WPDOOR72=self.door(64, 72, seed=117), WPDOOR73=self.door(64, 72, cherry, 157, .3),
                    WPSTEP8=self.riser(32, 8), WPSTEP8D=self.riser(32, 8, WALNUT, .45), WPSTEP8S=self.riser(32, 8, STONE, .35), WPSTEPS=self.riser(32, 16, STONE, .35), WPSTEPR=self.runner(), WPSTEP16=self.riser(32, 16),
                    **{f"WPPIC{n}": self.framed(q) for n, q in zip("123456", self.pictures())},
                    WKCELLAR=cellar, WPARCH=self.vault(cellar), WKRACK=self.rack(), WKBOILER=self.boiler(cellar), WPSTOVE=self.furnace(), WPCOAL=self.coal(), WPSHOVEL=self.shovel(), **{f"WPSTOVE{i}": self.furnace_fire(i) for i in range(3)},
                    WPHULL=self.hull(), WPNAME=self.name(), WKDECK=self.deck(), WKWHEEL=self.wheel(), WKSALOON=self.saloon(), WKPIER=self.pier(), WKBAYOU=self.shore(), WKRAIL=self.rail(), WKNET=self.net())

    def runner(self):
        """An oak step with the red runner over it, and its brass rod."""
        a = self.riser(32, 16)
        a[:] = np.array([36, 35, 38, 41, 42, 42, 41, 42, 41, 42, 41, 42, 43, 162, 165, 45])[:, None]
        for x in range(3, 32, 8):
            lay(a, art(".g.\nggg\n.g.", {"g": 163}), x, 6)
        return a

    def flats(self):
        """All floors and ceilings, by name."""
        new = dict(WKPARQ=self.parquet(), WKCARPET=self.carpet(), WKMARBLE=self.checks(), WKTILE=self.octagons(), WKGRASS=self.lawn(), WKGRAVEL=self.pebbles(), WKHAY=self.straw(),
                   WKPLANK=self.planks(), WKCEIL=self.plaster(), WKCOFFER=self.coffers(), WKDIRT=self.earth(),
                   WFCOBBLE=self.cobbles(), WFDOCK=self.strakes([94, 96, 97, 99, 100, 102, 103, 105, 106, 108, 111], 16, .98, 811, .4, .11, nails=108), WFDECKB=self.strakes([128, 129, 130, 131, 132, 133, 134, 136, 138, 140], 8, .9, 813, .22, .07),
                   WFCARPT=self.saloon_carpet())
        old = {f"NUKAGE{i + 1}": self.pond(i) for i in range(3)}
        brick, clay, small = self.weave(([66, 68, 70, 72, 74, 76], [65, 67, 69, 71, 73, 76], [165, 166, 166, 72, 74, 76])), self.hexagons(), self.weave((OAK,), 212, 4, .16)
        flag, tin, boards, sky, navy = self.flags(), self.tin(), self.planks(OAK[2:], 222, .4), self.glass_roof(), self.velvet((205, 206, 206, 207), 204, SPRIG)
        plain, mosaic = tone(OAK, wood(64, 64, 225, .5, .05, "h")), self.mosaic()
        for names, f in (("FLOOR4_8 FLOOR4_6", new["WKPARQ"]), ("FLOOR0_1 FLOOR0_3", small), ("FLOOR5_1", flag), ("FLOOR5_2 FLOOR5_3", clay), ("FLOOR5_4 FLAT5", brick), ("FLAT5_4", new["WKPLANK"]), ("FLOOR4_5 CEIL5_2", boards),
                         ("FLOOR4_1 FLOOR0_6", new["WKTILE"]), ("FLOOR3_3", new["WKMARBLE"]), ("FLAT14", new["WKCARPET"]), ("FLOOR7_1", self.velvet((38, 39, 41, 42, 44))), ("FLOOR6_1", self.velvet()), ("FLOOR1_1", self.monogram()),
                         ("CEIL4_2 CEIL4_3", navy), ("FLAT5_5", new["WKGRAVEL"]), ("FLAT10", new["WKDIRT"]), ("FLOOR6_2", self.earth(False)), ("CEIL3_5 FLAT1 FLAT18 FLAT23", new["WKCEIL"]), ("FLAT20", plain),
                         ("CEIL5_1", self.coffers(.62)), ("CEIL3_1 CEIL3_2", new["WKCOFFER"]), ("FLOOR7_2", tin), ("MFLR8_1", sky), ("TLITE6_1", self.lamps(new["WKCEIL"], "lantern")), ("TLITE6_4", self.lamps(new["WKCOFFER"], "lantern")),
                         ("TLITE6_5", self.lamps(new["WKCEIL"], 4)), ("TLITE6_6", self.lamps(new["WKCOFFER"], 4)), ("FLAT22", self.lamps(new["WKCEIL"], "dome")), ("FLAT2", self.lamps(new["WKCEIL"], "skylight")), ("FLOOR1_7", self.lamps(new["WKCOFFER"], "red")),
                         ("CONS1_1", self.desk()), ("CONS1_5", self.desk(2)), ("CONS1_7", self.desk(1)), ("STEP1", self.grate()), ("STEP2", self.grate(1)),
                         ("DEM1_1", mosaic[:64, :64]), ("DEM1_2", mosaic[:64, 64:]), ("DEM1_3", mosaic[64:, :64]), ("DEM1_4", mosaic[64:, 64:])):
            old |= dict.fromkeys(names.split(), f)
        return new | old


# Textures with names of their own, for new levels: size, and the patches they are made of.
# Doom moves everything between FIREWALA and FIREWALL round, and between GSTFONT1 and GSTFONT3, so that is where the fireplace and the
# furnace stand: they burn. For long walls: WPHULL is the steamer's side without her name, WPHEAP the coal without the shovel.
NEW = """
WKPAPER1 64 128 WKPAPER1
WKPAPER2 64 128 WKPAPER2
WKPAPER3 64 128 WKPAPER3
WKPICS1 128 128 WKPAPER2 WPPIC1@10,27 WPPIC4@74,27
WKPICS2 128 128 WKPAPER2 WPPIC5@10,27 WPPIC2@74,27
WKPICS3 128 128 WKPAPER1 WPPIC3@10,27 WPPIC6@74,27
WKPANEL 64 128 WKPANEL
WKBOOKS 128 128 WKBOOKS
WKWINDOW 64 128 WKWINDOW
WKPORTRT 64 128 WKPORTRT
WKKITCHN 128 128 WKKITCHN
WKBRICK 64 128 WKBRICK
WKSIDING 128 128 WPCLAP WPSHUTTR@26,22
WPCLAP 128 128 WPCLAP
WPBRICKW 128 128 WKBRICK WPSHUTTR@26,22
WKHEDGE 64 128 WKHEDGE
WKSTABLE 128 128 WKSTABLE
WKSTALL 64 128 WKSTALL
WKGATE 128 128 WKGATE
WKDOOR1 128 128 WKDOOR1
WKDOOR2 64 128 WKDOOR2
WKDOOR3 128 128 WKDOOR3
WKTRIM 16 128 WKTRIM
WKSTEP 64 16 WKSTEP
WKSTONE 64 128 WKSTONE
WKSIGN 64 32 WKSIGN
FIREWALA 128 128 WPHEARTH WPFIRE0@42,88
WKHEARTH 128 128 WPHEARTH WPFIRE1@42,88
WKHEART2 128 128 WPHEARTH WPFIRE2@42,88
FIREWALL 128 128 WPHEARTH WPFIRE3@42,88
WKCELLAR 128 128 WKCELLAR
WKVAULT 128 128 WKCELLAR WPARCH@8,8
WKRACK 128 128 WKRACK
WKBOILER 128 128 WKBOILER
WKCOAL 64 128 WKCELLAR WPCOAL@0,16 WPSHOVEL@24,16
WPHEAP 64 128 WKCELLAR WPCOAL@0,16
GSTFONT1 64 128 WKCELLAR WPSTOVE@6,0 WPSTOVE0@14,56
WKFURN 64 128 WKCELLAR WPSTOVE@6,0 WPSTOVE1@14,56
GSTFONT3 64 128 WKCELLAR WPSTOVE@6,0 WPSTOVE2@14,56
WKHULL 256 128 WPHULL WPNAME@6,30
WPHULL 256 128 WPHULL
WKDECK 128 128 WKDECK
WKWHEEL 128 128 WKWHEEL
WKSALOON 128 128 WKSALOON
WKPIER 64 64 WKPIER
WKBAYOU 256 128 WKBAYOU
WKRAIL 64 40 WKRAIL
WKNET 64 64 WKNET
"""


def s8(b):
    return b.split(b"\0")[0].decode()


def textures(wad):
    """What walls are made of: {texture: (width, height, [(patch, x, y)])}"""
    b, names, out = wad["TEXTURE1"], wad["PNAMES"], {}
    for o in struct.unpack_from(f"<{struct.unpack_from('<i', b)[0]}i", b, 4):
        n, _, w, h, _, k = struct.unpack_from("<8sihhih", b, o)
        out[s8(n)] = w, h, [(s8(names[4 + 8 * p:12 + 8 * p]).upper(), x, y) for x, y, p in (struct.unpack_from("<hhh", b, o + 22 + 10 * i) for i in range(k))]
    return out


def install(wad):
    """New clothes for everything that is not alive."""
    h = House(wad)
    pics, flats, tex = h.walls(), h.flats(), textures(wad)
    for line in (NEW + OLD).split("\n"):
        n, *parts = line.split() or [""]
        if n:
            w, t = (int(parts.pop(0)), int(parts.pop(0))) if parts[0].isdigit() else tex[n][:2]
            put = []
            for p in parts:
                p, _, at = p.partition("@")
                x, y = map(int, at.split(",")) if at else (0, 0)
                put += [(p, i, y) for i in (range(0, w, pics[p].shape[1]) if not at else (x,))]
            tex[n] = w, t, put
    used = sorted({p for *_, ps in tex.values() for p, *_ in ps})
    a, z = wad.index("P_START"), wad.index("P_END")
    keep = [l for l in wad.lumps[a:z] if l[0][-5:] in ("START", "1_END") or (l[0] in used and l[0] not in pics)]
    i = next((i for i, l in enumerate(keep) if l[0].endswith("_END")), len(keep))
    wad.lumps[a:z] = keep[:i] + [[n, patch(pics[n], 0, 0)] for n in used if n in pics] + keep[i:]
    out, at = [], 4 + 4 * len(tex)
    for n, (w, t, ps) in tex.items():
        out.append(struct.pack("<8sihhih", n.encode(), 0, w, t, 0, len(ps)) + b"".join(struct.pack("<5h", x, y, used.index(p), 1, 0) for p, x, y in ps))
    wad.put("TEXTURE1", struct.pack(f"<{len(out) + 1}i", len(out), *(at + sum(map(len, out[:i])) for i in range(len(out)))) + b"".join(out))
    wad.put("PNAMES", struct.pack("<i", len(used)) + b"".join(n.encode().ljust(8, b"\0") for n in used))
    for n, f in flats.items():
        f = f.astype(np.uint8).tobytes()
        if not wad.put(n, f):
            wad.lumps.insert(wad.index("F1_END"), [n, f])
    dress(wad)
    wad.lumps[:] = [l for l in wad.lumps if not l[0].startswith("DP")]  # what the PC speaker would have said


# What the old textures wear now; sizes stay as they are. A narrow patch is repeated, one with an @ is laid over what comes before it.
OLD = """
SKY1 SKY1
AASTINKY WKTRIM
STARTAN3 WPROOM1
STARTAN2 WPROOM2
STARG3 WPROOM3
STARTAN1 WPROOM4
STARGR1 WPROOM5
STARG1 WPROOM6
GRAYTALL WPROOM5
GRAY4 WPROOM5
GRAY5 WPROOM5
GRAY7 WPROOM5
SHAWN2 WPROOM4
BROWN1 WKBRICK
BROWN96 WPBOARDS
BROWNGRN WPIVY
BROWN144 WKHEDGE
BROWNHUG WPYEW
BROWNPIP WPPIPES
PIPE2 WPPIPES
STONE WPCLAP
STONE2 WKSTONE
STONE3 WPMOSS
METAL1 WPCOBBLE
SLADWALL WPMOSS
NUKESLAD WPMOSS WPREEDS@0,112
NUKEDGE1 WPIVY WPREEDS@0,112 WPREEDS@64,112
NUKE24 WPKERB
SLADRIP1 WPMOSS WPLION1@16,56
SLADRIP2 WPMOSS WPLION2@16,56
SLADRIP3 WPMOSS WPLION3@16,56
SLADPOIS WPMOSS WPMIND@7,58
STONPOIS WPCLAP WPMIND@7,58
BRNPOIS WPIVY WPMIND@7,58
BRNPOIS2 WPBOARDS WPMIND@7,58
COMPTALL WPBOOKS1 WPBOOKS2@128,0
COMP2 WPCLOCKS
COMPUTE1 WPCLOCKS
COMPUTE2 WPBOOKS3
COMPUTE3 WKKITCHN
COMPTILE WPGLASS
COMPSPAN WKPANEL
COMPSTA1 WPROOM2 WPPIC1@8,10 WPPIC4@76,10
COMPSTA2 WPROOM2 WPPIC5@8,10 WPPIC2@76,10
PLANET1 WPROOM2 WPPIC1@12,12 WPPIC3@76,12 WPPIC4@140,12 WPPIC2@12,76 WPPIC5@76,76 WPPIC6@140,76
TEKWALL1 WPGEARS
TEKWALL2 WPGEARS
TEKWALL3 WPGEARS
TEKWALL4 WPROOM2 WPPIC2@10,10 WPPIC3@74,10 WPPIC6@10,74 WPPIC1@74,74
TEKWALL5 WPCLOCKS
REDWALL1 WPVELVET
SUPPORT2 WPPOST
PLAT1 WPLIFT
DOORTRAK WKTRIM
DOORSTOP WPSTOP
DOORBLU WPKEYB
DOORRED WPKEYR
DOORYEL WPKEYY
BIGDOOR1 WPDOOR1
BIGDOOR2 WKDOOR1
BIGDOOR4 WPDOOR4
DOOR1 WPDOOR73
DOOR3 WPDOOR72
EXITDOOR WPOUT
EXITSIGN WPEXIT
LITE2 WPLAMPS
LITE3 WPGLOW
LITE4 WPGLOW
LITE5 WPGLOW
LITEBLU1 WPGLOWB
LITEBLU2 WPGLOWB
LITEBLU3 WPGLOWB
LITEBLU4 WPGLOWB
BRNBIGC WPFENCE
BRNBIGL WPFENCEL
BRNBIGR WPFENCER
BRNSMALC WPGRILL
BRNSMALL WPGRILLL
BRNSMALR WPGRILLR
BRNSMAL1 WPGRILLB
BRNSMAL2 WPGRILLB
STEP1 WPSTEP8
STEP2 WPSTEP8S
STEP3 WPSTEP8D
STEP4 WPSTEPS
STEP5 WPSTEPR
STEP6 WPSTEP16
""" + "".join(f"SW{n}{line}\n".replace("#", n) for line in """BRCOM WPBOARDS WPEXIT#@48,62
BROWN WPBOARDS WPPULL#@48,68
BRN1 WKBRICK WPPULL#@16,71
BRN2 WKBRICK WPPULL#@16,71
BRNGN WPIVY WPPULL#@16,72
COMM WPROOM5 WPPULL#@15,14
COMP WPROOM4 WPPULL#@16,68
DIRT WPBOARDS WPPULL#@16,16
EXIT WPROOM4 WPEXIT#@0,8
GRAY WPROOM5 WPPULL#@16,66
GRAY1 WPROOM5 WPPULL#@16,71
METAL WPCOBBLE WPPULL#@16,60
PIPE WPPIPES WPPULL#@48,72
SLAD WPMOSS WPPULL#@16,65
STARG WPROOM3 WPPULL#@48,72
STON1 WKSTONE WPPULL#@16,74
STON2 WKSTONE WPPULL#@16,65
STONE WPCLAP WPPULL#@16,68
STRTN WPROOM4 WPEXIT#@16,62""".split("\n") for n in "12")


# Where the look of a texture is not enough: what the old levels wear outdoors, on the ceiling and in the stables (E1M8, E1M9).
OUTDOORS = {"STARTAN3": "WPCLAP", "STONE": "WPCLAP", "FLOOR7_1": "WKGRASS"}
WINDOWED = {"WPCLAP": "WKSIDING", "BROWN1": "WPBRICKW"}
CEILINGS = {"FLOOR4_8": "WKCOFFER", "FLOOR5_1": "WKCOFFER", "FLAT5_5": "WKCOFFER", "FLAT10": "WKCOFFER", "FLOOR6_2": "WKCOFFER", "FLOOR3_3": "WKCEIL", "FLOOR4_1": "WKCEIL", "FLOOR7_1": "WKCOFFER", "NUKAGE3": "MFLR8_1"}
FLOORS = {"CEIL5_1": "FLOOR0_3", "CEIL5_2": "WKPLANK", "FLAT20": "WKPLANK"}
STABLES = {"BIGDOOR2": "WKDOOR3", "CEIL3_5": "WKPLANK", "CEIL5_1": "WKPLANK"}


def windows(side, sec, line, V):
    """Outer walls that are high and long enough get their windows: whole ones, in the middle of the wall, storey above storey."""
    for j in range(0, len(line), 14):
        a, b, flag, _, _, right, left = struct.unpack_from("<5H2h", line, j)
        x, y, name, s = struct.unpack_from("<2h16x8sh", side, 30 * right)
        floor, ceil, top = struct.unpack_from("<2h8x8s", sec, 26 * s)
        name, long, high = s8(name), np.hypot(*(V[b] - V[a])), ceil - floor
        n = int((long + 76) // 128)
        if left >= 0 or top[:6] != b"F_SKY1" or name not in WINDOWED or high < 150 or n < 1 or long < 128 * n - 52:
            continue
        best = None
        for up in range(0, 128, 16):
            at = [k - up for k in range(20, high + 256, 128) if 0 <= k + 86 - up and k - up < high]
            if at and at[0] >= 0 and at[-1] + 86 <= high - 10:
                best = min(best or (999, 0), (abs(high - at[-1] - 86 - 34), up))
        if best:
            struct.pack_into("<2h", side, 30 * right, int(64 * (n % 2) - long / 2) % 128, (best[1] - (128 - high) * (flag >> 4 & 1)) % 128)
            side[30 * right + 20:30 * right + 28] = WINDOWED[name].encode()


def dress(wad):
    """Old levels only (a new one has WK names in it): change names in their sidedefs and sectors, nothing else."""
    for i, (level, _) in enumerate(wad.lumps):
        m = {l[0]: l for l in wad.lumps[i + 1:i + 11]}
        if not (len(level) == 4 and level[::2] == "EM") or b"WK" in m["SIDEDEFS"][1] + m["SECTORS"][1]:
            continue
        side, sec, line = (bytearray(m[k][1]) for k in ("SIDEDEFS", "SECTORS", "LINEDEFS"))
        stables = STABLES if level in ("E1M8", "E1M9") else {}
        out = [s8(sec[j + 12:j + 20]) == "F_SKY1" for j in range(0, len(sec), 26)]
        for k, j in enumerate(range(0, len(sec), 26)):
            for at, new in ((4, OUTDOORS if out[k] else FLOORS), (12, CEILINGS)):
                n = s8(sec[j + at:j + at + 8])
                sec[j + at:j + at + 8] = (stables | new).get(n, n).encode().ljust(8, b"\0")
        for j in range(0, len(side), 30):
            new = stables | (OUTDOORS if out[struct.unpack_from("<h", side, j + 28)[0]] else {})
            for at in (4, 12, 20):
                n = s8(side[j + at:j + at + 8])
                side[j + at:j + at + 8] = new.get(n, n).encode().ljust(8, b"\0")
        for j in range(0, len(line), 14):  # the way out has its own bell; other switches must not look like it
            special, right = struct.unpack_from("<H2xh", line, j + 6)
            for at in (4, 12, 20):
                q = 30 * right + at
                n = s8(side[q:q + 8])
                if n[:3] == "SW1" and special in (11, 51) and n != "SW1BRCOM":
                    side[q:q + 8] = b"SW1STRTN"
                    if n == "SW1DIRT":  # this one sat higher
                        struct.pack_into("<h", side, 30 * right + 2, struct.unpack_from("<h", side, 30 * right + 2)[0] + 56)
                elif n == "SW1BRCOM" and special not in (11, 51):
                    side[q:q + 8] = b"SW1BROWN"
        windows(side, sec, line, np.frombuffer(m["VERTEXES"][1], "<i2").reshape(-1, 2).astype(int))
        m["SIDEDEFS"][1], m["SECTORS"][1] = bytes(side), bytes(sec)


def preview(folder):
    """Contact sheets of everything, put together from the finished data."""
    wad = Wad(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../build/doom1.wad"))
    install(wad)
    walls = {}
    for n, (w, h, ps) in textures(wad).items():
        walls[n] = a = np.full((h, w), -1)
        for p, x, y in ps:
            q = read_patch(wad[p])[0][:h - y, :w - x]
            s = a[y:y + q.shape[0], x:x + q.shape[1]]
            s[q >= 0] = q[q >= 0]
    i, j = wad.index("F1_START"), wad.index("F1_END")
    flats = {n: np.tile(np.frombuffer(l, np.uint8).reshape(64, 64).astype(int), (2, 2)) for n, l in wad.lumps[i + 1:j]}
    new = lambda n: n[:2] in ("WK", "WP", "WF") or n[:4] in ("FIRE", "GSTF")
    late = {n: a for n, a in walls.items() if n in NEW[NEW.index("WKCELLAR"):].split() and n in walls} | {n: a for n, a in flats.items() if n[:2] == "WF"}
    for name, pics, k in (("new-walls", {n: a for n, a in walls.items() if new(n) and n not in late}, 3), ("new-flats", {n: a for n, a in flats.items() if new(n) and n not in late}, 2), ("cellars-and-steamer", late, 3), ("sky", {"SKY1": walls["SKY1"]}, 5),
                          ("old-walls", {n: a for n, a in walls.items() if not new(n) and n[:2] != "SW" and n != "SKY1"}, 2), ("switches", {n: a for n, a in walls.items() if n[:2] == "SW"}, 2), ("old-flats", {n: a for n, a in flats.items() if not new(n)}, 1)):
        at, x, y, high = [], 6, 6, 0
        for n, a in sorted(pics.items(), key=lambda t: (-t[1].shape[0], t[1].shape[1], t[0]) if k > 1 else 0):
            if x + a.shape[1] * k > 1600:
                x, y, high = 6, y + high + 20, 0
            at.append((x, y, n, a))
            x, high = x + max(a.shape[1] * k, 7 * len(n)) + 8, max(high, a.shape[0] * k)
        sheet = Image.new("RGB", (1610, y + high + 20), (70, 70, 84))
        for x, y, n, a in at:
            q = Image.fromarray(to_rgba(a, wad.pal)).resize((a.shape[1] * k, a.shape[0] * k), 0)
            sheet.paste(q, (x, y), q)
            ImageDraw.Draw(sheet).text((x, y + q.height + 2), n, fill=(255, 255, 255))
        sheet.save(f"{folder}/{name}.png")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--preview"] or len(sys.argv) != 3:
        sys.exit("python3 mansion.py --preview DIR")
    os.makedirs(sys.argv[2], exist_ok=True)
    preview(sys.argv[2])
