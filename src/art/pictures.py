"""Cuts the lab's characters out of their portraits, once, for pictures/: pictures.py [folder with the originals]"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFilter

from common import PICTURES


def cut_out(im, rect=None, rounds=6):
    """Person in front of a real background -> the same with a see-through background."""
    a = np.asarray(im.convert("RGB"))[..., ::-1].copy()
    m = np.zeros(a.shape[:2], np.uint8)
    b, f = np.zeros((1, 65)), np.zeros((1, 65))
    h, w = m.shape
    cv2.grabCut(a, m, rect or (int(w * .04), int(h * .02), int(w * .92), int(h * .97)), b, f, rounds, cv2.GC_INIT_WITH_RECT)
    al = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    out = im.convert("RGBA")
    out.putalpha(Image.fromarray(al).filter(ImageFilter.MedianFilter(5)))
    return out


def green_out(im):
    """Green screen -> see-through, and no green rim."""
    a = np.asarray(im.convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    spill = g - np.maximum(r, b)
    al = np.clip(255 - (spill - 14) * 9, 0, 255).astype(np.uint8)
    a[..., 1] = np.minimum(g, np.maximum(r, b) + 2)
    out = Image.fromarray(a.astype(np.uint8)).convert("RGBA")
    out.putalpha(Image.fromarray(al).filter(ImageFilter.MinFilter(3)))
    return out.crop(out.getbbox())


if __name__ == "__main__":
    src = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/elya-live/parley"), "")
    os.makedirs(PICTURES, exist_ok=True)
    her = Image.open(src + "costumes/looks/starlet/hub.png").convert("RGB")
    out = {n: green_out(Image.open(f"{src}exports/20261220-azeroth/work/body_{n}_1.png")) for n in ("tnsn", "boris", "janitor")}
    out["elya_face"] = cut_out(her.crop((0, 0, 480, 560)), (30, 8, 420, 545))
    out["elya_portrait"] = cut_out(her.crop((0, 0, 480, 640)), (8, 8, 464, 630))
    for n, im in out.items():
        im.save(f"{PICTURES}/{n}.webp", quality=94, method=6)
        print(n, im.size, os.path.getsize(f"{PICTURES}/{n}.webp"))
