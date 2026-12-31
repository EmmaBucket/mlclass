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


def empty_page(w, h, theme, line=None):
    """Just the background. `line` = (left, right, height), as shares: the track the dot will take."""
    c = COLOURS[theme]
    page = np.full((h, w, 3), bgr(c["bg"]), np.uint8)
    if line:
        y = int(line[2] * h)
        cv2.line(page, (int(line[0] * w), y), (int(line[1] * w), y), bgr(c["line"]), 2, cv2.LINE_AA)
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


def message_page(w, h, title, line, keys, theme, second=""):
    c = COLOURS[theme]
    page = np.full((h, w, 3), bgr(c["bg"]), np.uint8)
    write(page, [(title, "title", 38, c["ink"]), (line, "text", 23, c["muted"]), (second, "text", 23, c["muted"]),
                 ("", "text", 10, c["ink"]), (keys, "title", 23, c["accent"])], w // 2, int(h * .36))
    return page


def result_page(w, h, done, theme):
    """How well the eyes can be followed, per direction, and what would help."""
    c = COLOURS[theme]
    page = np.full((h, w, 3), bgr(c["bg"]), np.uint8)
    y = int(h * .26)
    write(page, [(done["title"], "title", 38, c["ink"])], w // 2, y)
    pic = Image.fromarray(page[:, :, ::-1])
    d = ImageDraw.Draw(pic)
    y += 100
    for name, off, ok in done["rows"]:
        d.text((w // 2 - 30, y), name, font=font("text", 25), fill=rgb(c["muted"]), anchor="ra")
        d.text((w // 2 + 30, y), off, font=font("title", 25), fill=rgb(c["ink"]), anchor="la")
        x0, y0 = w // 2 + 48 + int(d.textlength(off, font=font("title", 25))), y + 17
        if ok:                                       # a tick, so the colour is not the only sign
            d.line([(x0, y0), (x0 + 7, y0 + 8), (x0 + 21, y0 - 9)], fill=rgb(c["accent"]), width=4, joint="curve")
        y += 46
    page[:] = np.asarray(pic)[:, :, ::-1]
    y += 34
    lines = [(t, "text", 23, c["ink"]) for t in done["why"]]
    if done["level"] == "rough":
        lines = [("The app can tell which part you are reading, but not which word.", "text", 23, c["ink"])] + [
            (t, "text", 20, c["muted"]) for t in done["why"][:1]]
    elif done["level"] == "poor":
        lines += [("", "text", 12, c["ink"]),
                  ("You can also carry on. Your parts and tapped words count either way, and with Read along", "text", 20, c["muted"]),
                  ("the app learns your eyes from the voice while you read.", "text", 20, c["muted"])]
    write(page, lines + [("", "text", 14, c["ink"]),
                         ({"good": "Space  start reading", "rough": "Space  start reading          Return  try once more",
                           "poor": "Space  try again          Return  carry on"}[done["level"]], "title", 23, c["accent"])],
          w // 2, y)
    return page
