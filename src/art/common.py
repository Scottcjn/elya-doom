"""Helpers for turning the lab's own pictures into Doom-sized ones."""
import os

import numpy as np
from PIL import Image, ImageFilter

PICTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")


def picture(name):
    """One of the lab's own characters, already cut out (pictures.py made them)."""
    return Image.open(f"{PICTURES}/{name}.webp").convert("RGBA")


def shrink(im, w, h, sharp=120, contrast=1.15, light=1.0):
    """Down to a few dozen pixels without turning to mush. Colours are weighted by how solid they are."""
    a = np.asarray(im.convert("RGBA")).astype(float)
    al = a[..., 3:] / 255
    pre = Image.fromarray(np.clip(np.concatenate([a[..., :3] * al, a[..., 3:]], -1), 0, 255).astype(np.uint8), "RGBA")
    s = np.asarray(pre.resize((w, h), Image.LANCZOS)).astype(float)
    k = np.maximum(s[..., 3:] / 255, .02)
    c = np.clip(s[..., :3] / k, 0, 255).astype(np.uint8)
    rgb = Image.fromarray(c).filter(ImageFilter.UnsharpMask(1, sharp, 0))
    c = np.clip((np.asarray(rgb).astype(float) * light - 110) * contrast + 110, 0, 255)
    return Image.fromarray(np.concatenate([c, s[..., 3:]], -1).astype(np.uint8), "RGBA")


def show(ims, path, k=8, cols=8, bg=(96, 96, 104)):
    ims = [i if isinstance(i, Image.Image) else Image.fromarray(i) for i in ims]
    cw, ch = max(i.width for i in ims) * k + 8, max(i.height for i in ims) * k + 8
    W = Image.new("RGB", (cw * min(cols, len(ims)), ch * -(-len(ims) // cols)), bg)
    for n, i in enumerate(ims):
        j = i.convert("RGBA").resize((i.width * k, i.height * k), 0)
        W.paste(j, (n % cols * cw + 4, n // cols * ch + 4), j)
    W.save(path)
