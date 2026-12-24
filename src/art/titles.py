"""The cards between two levels: where she has been, where she goes, and how many robots are puppies now."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cast import art, blit, outline, pad
from wad import patch, read_patch, to_palette

FONT = "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Bold.ttf"
SPARE = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
NAMES = {"WILV00": "Wickmere Hall", "WILV01": "The Grounds and Stables", "WILV02": "The Cellars", "WILV03": "Aboard the Evangeline", "WILV04": "The Old Hangar",
         "WILV05": "The Servants' Stairs", "WILV06": "The Attic", "WILV07": "The Boathouse", "WILV08": "The Secret Garden"}
WORDS = {"WIF": "well mopped", "WIENTER": "Next, please:", "WIOSTK": "Puppies", "WIOSTI": "Treasures", "WISCRT2": "Secrets", "WITIME": "Time", "WIPAR": "Par", "WISUCKS": "Fashionably late"}


def card(text, size, wad, top=(255, 236, 160), low=(190, 120, 30)):
    """Gilt letters with a dark rim."""
    try:
        f = ImageFont.truetype(FONT, size)
    except OSError:
        f = ImageFont.truetype(SPARE, size - 4)
    x0, y0, x1, y1 = f.getbbox(text)
    m = Image.new("L", ((x1 - x0) * 4 + 8, (y1 - y0) * 4 + 8))
    g = f.font_variant(size=f.size * 4)
    bx = g.getbbox(text)
    ImageDraw.Draw(m).text((4 - bx[0], 4 - bx[1]), text, font=g, fill=255)
    m = np.asarray(m.crop(m.getbbox()).resize((round(m.width / 4), round(m.height / 4)), Image.BOX)).astype(float) / 255
    k = np.linspace(0, 1, m.shape[0])[:, None, None]
    rgb = np.array(top) * (1 - k) + np.array(low) * k
    a = np.concatenate([np.broadcast_to(rgb, m.shape + (3,)), (m[..., None] > .42) * 255], -1).astype(np.uint8)
    return outline(pad(to_palette(a, wad.pal), 1, 1, 1, 1))


def install(wad):
    for n, t in {**NAMES, **WORDS}.items():
        if n in wad:
            wad.put(n, patch(card(t, 19 if n in NAMES else 17, wad), 0, 0))  # nothing may reach over the edge of the screen: Doom stops
    # behind it: Wickmere by night, and a lawn
    if "SKY1" in wad:
        sky = np.maximum(read_patch(wad["SKY1"])[0], 0)
        h, w = sky.shape
        pic = np.roll(sky[(np.arange(200) * h // 200)[:, None], (np.arange(320) * w // 320)[None]], 68, 1)  # the house in the middle, and no numbers on the moon
        wad.put("WIMAP0", patch(pic, 0, 0))
        for l in wad.lumps:  # id's map had blinking lights
            if l[0].startswith("WIA0"):
                l[1] = patch(np.full((1, 1), -1), 0, 0)
    paw = art("""
..ww..ww..
..ww..ww..
ww......ww
ww.wwww.ww
..wwwwww..
..wwwwww..
...wwww...
""", {"w": 4})
    for n in ("WISPLAT", "WIURH0", "WIURH1"):
        if n in wad:
            wad.put(n, patch(outline(pad(paw, 1, 1, 1, 1)), 6, 5))
