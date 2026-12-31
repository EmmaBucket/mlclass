"""
The two screens that come before reading with the camera on: the camera check and
the dots. Only drawing happens here, so they can be looked at without a camera.

They use the reading page's own background. Pupils shrink in bright light, so
doing the dots on black and then reading on cream would calibrate a slightly
different eye from the one that reads.
"""
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FACES = {"title": 2, "text": 5}              # demi bold, medium
COLOURS = {"light": dict(bg="#FBF7F0", ink="#3D3732", muted="#6E6357", accent="#6B4A8F", line="#E0D8CB"),
           "dark": dict(bg="#1C1B19", ink="#D4CEC5", muted="#999182", accent="#B79BDA", line="#35322D")}


def theme_for(pref):
    """'light' or 'dark'; anything else follows the Mac's own setting."""
    if pref in COLOURS:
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
    c = COLOURS["light"]
    strip = np.full((132, width, 3), bgr(c["bg"]), np.uint8)
    strip[:5] = bgr("#2E7D32" if healthy else "#F7CA35")
    write(strip, [(message, "title", 26, c["ink"]),
                  ("Space  start        C  another camera        Esc  stop" if healthy
                   else "C  another camera        Esc  stop", "text", 17, c["muted"])], width // 2, 28)
    return np.vstack([view, strip])


def dot_page(w, h, point, i, n, theme):
    """Background for one dot. The words sit in the half the dot is not in."""
    c = COLOURS[theme]
    page = np.full((h, w, 3), bgr(c["bg"]), np.uint8)
    lines = [(f"{i} of {n}", "text", 20, c["muted"])]
    if i == 1:
        lines = [("Look at the middle of the dot, then press Space", "title", 30, c["ink"]),
                 ("Keep looking until it moves. Move your eyes, not your head.", "text", 21, c["muted"])]
    write(page, lines, w // 2, int(h * (.28 if point[1] > h / 2 else .66)))
    return page


def draw_dot(page, point, theme, filled=0.0, pulse=0.0):
    """A small centre to aim at. The ring breathes while waiting and fills while measuring."""
    c, img = COLOURS[theme], page.copy()
    r = int(30 + 7 * pulse)
    cv2.circle(img, point, r, bgr(c["line"]), 4, cv2.LINE_AA)
    if filled:
        cv2.ellipse(img, point, (r, r), -90, 0, 360 * filled, bgr(c["accent"]), 6, cv2.LINE_AA)
    cv2.circle(img, point, 11, bgr(c["accent"]), -1, cv2.LINE_AA)
    cv2.circle(img, point, 3, bgr(c["bg"]), -1, cv2.LINE_AA)
    return img


def message_page(w, h, title, line, keys, theme):
    c = COLOURS[theme]
    page = np.full((h, w, 3), bgr(c["bg"]), np.uint8)
    write(page, [(title, "title", 38, c["ink"]), (line, "text", 23, c["muted"]), ("", "text", 16, c["ink"]),
                 (keys, "title", 23, c["accent"])], w // 2, int(h * .36))
    return page
