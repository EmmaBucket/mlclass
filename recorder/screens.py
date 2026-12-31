"""
The camera check that comes before reading with the camera on, and which colours to
use. Only drawing happens here, so it can be looked at without a camera. (The dot that
comes next has its own page: dots.html.)

Both use the reading page's own background. Pupils shrink in bright light, so
doing the dots on black and then reading on cream would calibrate a slightly
different eye from the one that reads.
"""
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FACES = {"title": 2, "text": 5}              # demi bold, medium
COLOURS = dict(bg="#FBF7F0", ink="#3D3732", muted="#6E6357")


def theme_for(pref):
    """'light' or 'dark'; anything else follows the Mac's own setting."""
    if pref in ("light", "dark"):
        return pref
    out = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True)
    return "dark" if "Dark" in out.stdout else "light"


def rgb(hexcode):
    return tuple(int(hexcode[i:i + 2], 16) for i in (1, 3, 5))


def bgr(hexcode):
    return rgb(hexcode)[::-1]                # OpenCV stores colours back to front


def font(face, size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=FACES[face])
    except OSError:
        return ImageFont.load_default(size)


def write(img, lines, cx, y):
    """Centred lines of (text, face, size, colour), drawn onto an OpenCV image in place."""
    pic = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pic)
    for text, face, size, colour in lines:
        d.text((cx, y), text, font=font(face, size), fill=rgb(colour), anchor="ma")
        y += int(size * 1.5)
    img[:] = np.asarray(pic)[:, :, ::-1]


def camera_check(frame, message, healthy, width=960):
    """The camera picture, mirrored like a mirror, with one message underneath."""
    h, w = frame.shape[:2]
    view = cv2.flip(cv2.resize(frame, (width, int(h * width / w))), 1)
    c = COLOURS
    strip = np.full((132, width, 3), bgr(c["bg"]), np.uint8)
    strip[:5] = bgr("#2E7D32" if healthy else "#F7CA35")
    write(strip, [(message, "title", 26, c["ink"]),
                  ("Space  start        C  another camera        Esc  stop" if healthy
                   else "C  another camera        Esc  stop", "text", 17, c["muted"])], width // 2, 28)
    return np.vstack([view, strip])
