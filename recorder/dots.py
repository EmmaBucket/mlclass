"""
Teaching the app this reader's eyes, before reading with the camera on.

A dot travels along eight lines, the way the eyes will in a moment. That gives
hundreds of measurements instead of nine, and shows by itself whether the dot was
followed: a line that was not followed is simply shown again. Then six still dots,
in places the moving one never stopped, measure how far off the result is. They are
kept out of the learning until that number is known, so it is an honest one.

Someone who did this before on the same screen only gets the six still dots, to move
the earlier result to today's seat.

The camera pictures are not kept. The numbers taken from them are (iris position, lid
opening, head direction), so that a better method can later be tested on real eyes.
"""
import math
import time

import cv2
import numpy as np

from recorder import calibrate, features, screens

WIN = "calibration"
LINES = 8
SPEED, SHORTEST = 110, 4.0      # mm of screen per second, and never less than this many seconds a line
LEFT, RIGHT, TOP, BOTTOM = .08, .92, .09, .91
CHECKS = ((.30, .20), (.75, .30), (.50, .47), (.20, .63), (.80, .72), (.45, .84))
HOLD_S = 0.85
GOOD = 150                      # px, both directions together; and within two lines. Only this may teach the word model
ROUGH = (2.5, 4.5)              # up to this many words and lines off, it still shows which part is being read
WORD_PX = 95                    # about one word of the reading page, to say "off by" in words


def pace(width_mm):
    """Seconds for one line, and for the way back to the next. The speed belongs to the EYE:
    in seconds per line, a dot on a wide monitor runs twice as fast as on a laptop, and the
    first reader who tried that had to turn their head to keep up."""
    line = max(SHORTEST, (RIGHT - LEFT) * width_mm / SPEED)
    return line, max(.9, line / 5)


def how_long(line_s, back_s, lines=LINES):
    """In words, for the start screen."""
    s = lines * (line_s + back_s) + len(CHECKS) * (back_s + .3 + HOLD_S)
    return f"about {round(s / 10) * 10} seconds" if s < 55 else "about a minute" if s < 75 else f"about {round(s / 30) / 2:g} minutes"


class Stopped(Exception):
    """The reader pressed Esc."""


class Eyes:
    """The camera, one frame at a time, and what the picture looked like meanwhile."""

    def __init__(self, cap, mesh):
        self.cap, self.mesh, self.n, self.faces, self.light = cap, mesh, 0, 0, []

    def look(self):
        """(ms, features) for the newest frame; features is None without a usable face."""
        ok, frame = self.cap.read()
        t = time.monotonic() * 1000
        self.n += 1
        if not ok:
            return t, None
        found = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not found:
            return t, None
        self.faces += 1
        marks = found[0].landmark
        if self.faces % 15 == 1:
            self.light.append(brightness(frame, marks))
        f = features.extract(marks, frame.shape)
        return t, f if all(f.get(k) is not None for k in (*calibrate.USED, "ear", "eye_span")) else None


def brightness(frame, marks):
    """How bright the face is, and the picture around it (0 to 255)."""
    grey = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    xs, ys = ([getattr(marks[i], a) for i in (33, 263, 1, 159, 386)] for a in "xy")
    pad = (max(xs) - min(xs)) * .3
    left, right = (int(np.clip(v, 0, 1) * w) for v in (min(xs) - pad, max(xs) + pad))
    top, low = (int(np.clip(v, 0, 1) * h) for v in (min(ys) - pad, max(ys) + pad))
    face = grey[top:low + 1, left:right + 1]
    return (float(face.mean()) if face.size else 0.0), float(grey.mean())


def pack(rows):
    """[(t, features, x, y)] without the blinks -> arrays, or None if hardly anything is left."""
    if len(rows) < 5:
        return None
    ear = np.array([r[1]["ear"] for r in rows])
    rows = [r for r, e in zip(rows, ear) if e > .7 * np.median(ear)]
    return {"t": np.array([r[0] for r in rows]), "x": np.array([r[2] for r in rows], float),
            "y": np.array([r[3] for r in rows], float), "span": np.array([r[1]["eye_span"] for r in rows], float),
            "F": {k: np.array([r[1][k] for r in rows], float) for k in calibrate.USED}}


# --------------------------------------------------------------------- the screens
def show(img):
    cv2.imshow(WIN, img)
    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        raise Stopped
    return k


def wait_for(draw, keys):
    while True:
        cv2.imshow(WIN, draw())
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            raise Stopped
        if k in keys:
            return k


def glide(eyes, page, a, b, theme, seconds):
    """Take the dot from a to b. The frames are thrown away: the eyes are on their way."""
    t0 = time.monotonic()
    while (u := (time.monotonic() - t0) / seconds) < 1:
        s = u * u * (3 - 2 * u)
        show(screens.draw_dot(page, (int(a[0] + (b[0] - a[0]) * s), int(a[1] + (b[1] - a[1]) * s)), theme))
        eyes.look()


def one_line(eyes, page, y, w, theme, seconds):
    rows, t0 = [], time.monotonic()
    where = lambda t: w * (LEFT + (RIGHT - LEFT) * min(1, max(0, t / seconds)))  # noqa: E731
    while (now := time.monotonic() - t0) < seconds:
        show(screens.draw_dot(page, (int(where(now)), int(y)), theme))
        t, f = eyes.look()
        if f:
            rows.append((t, f, where(t / 1000 - t0), y))
    return pack(rows)


def still_dots(eyes, w, h, theme, start, travel):
    page, out, at = screens.empty_page(w, h, theme), [], start
    for fx, fy in CHECKS:
        p = (int(fx * w), int(fy * h))
        glide(eyes, page, at, p, theme, travel)
        glide(eyes, page, p, p, theme, .3)             # the eyes land a little after the dot
        rows, t0 = [], time.monotonic()
        while (now := time.monotonic() - t0) < HOLD_S:
            show(screens.draw_dot(page, p, theme, filled=now / HOLD_S))
            t, f = eyes.look()
            if f:
                rows.append((t, f, *p))
        got, at = pack(rows), p
        if got and len(got["t"]) >= 5:
            out.append((*p, got["F"], got))
    return out


# ----------------------------------------------------------------- what went wrong
def reasons(eyes, lines, alike, px, glasses):
    """What to change, most likely cause first. Only things that were measured."""
    say = []
    if eyes.n and eyes.faces < .9 * eyes.n:
        say.append("Your face was out of the picture part of the time. Sit in the middle of it.")
    if eyes.light:
        face, room = np.median(eyes.light, axis=0)
        if face < 60:
            say.append("Your face was too dark. Put a light in front of you.")
        elif room > 1.5 * face:
            say.append("The light is behind you, so your eyes are in shadow. Turn so the window or lamp is in front of you.")
    got = [v for v in lines if v]
    if got:
        if np.median(np.concatenate([v["span"] for v in got])) < 150:
            say.append("Your eyes are small in the picture. Sit closer to the camera.")
        turn, x = (np.concatenate(v) for v in ([v["F"]["head_turn"] for v in got], [v["x"] for v in got]))
        if abs(np.corrcoef(turn, x)[0, 1]) > .7 and np.ptp(np.percentile(turn, [5, 95])) > .08:
            say.append("Your head turned along with the dot. Keep it still and move only your eyes.")
    if sum(a >= calibrate.FOLLOWED for a in alike) < LINES - 1:
        say.append("On some lines your eyes were not with the dot. Keep looking at the small point in its middle.")
    if px and not say:
        if px["down"] > px["across"]:
            say.append("Up and down shows best when the camera is straight in front of you, at the height of your eyes.")
        if glasses:
            say.append("Glasses can hide the eye behind a reflection. Tilt the screen a little until it is gone.")
    return say[:2]


def in_words(px, line_px):
    """{'across': 60, 'down': 90} -> how far off that is, in words and lines of the page."""
    def about(n, one, many):
        return (f"less than half a {one} off" if n < .5 else f"about a {one} off" if n < 1.5
                else f"about {round(n)} {many} off")
    return {"across": about(px["across"] / WORD_PX, "word", "words"), "down": about(px["down"] / line_px, "line", "lines")}


def verdict(done, line_px):
    """Everything the result screen says, as plain data."""
    px = done["px"]
    if not px:
        return {"title": "That didn\u2019t work yet", "rows": [], "good": False, "level": "poor"}
    words, good = in_words(px, line_px), done["err"] < GOOD and px["down"] < 2 * line_px
    ok = {"across": px["across"] < 1.5 * WORD_PX, "down": px["down"] < 1.5 * line_px}      # as the words say it
    level = ("good" if good else "rough" if px["across"] < ROUGH[0] * WORD_PX and px["down"] < ROUGH[1] * line_px else "poor")
    title = {"good": "That works", "rough": "Good enough to follow along"}.get(level) or (
        "Left and right works. Up and down isn\u2019t clear yet" if ok["across"] else
        "Up and down works. Left and right isn\u2019t clear yet" if ok["down"] else "That isn\u2019t clear enough yet")
    return {"title": title, "good": good, "level": level,
            "rows": [("Left and right", words["across"], ok["across"]), ("Up and down", words["down"], ok["down"])]}


# ---------------------------------------------------------------------- all of it
def measure(eyes, w, h, theme, w_mm, moved=False):
    """The moving dot and the check. Returns a result; its mapping is None if too little was followed."""
    line_s, back_s = pace(w_mm)
    page = screens.message_page(w, h, "Follow the dot with your eyes",
                                "It moves like reading: eight lines, left to right, then six dots that stand still. "
                                + how_long(line_s, back_s).capitalize() + ".",
                                "Space  start          Esc  stop", theme,
                                "You\u2019re sitting differently from last time, so once the longer way." if moved
                                else "Keep your head still. Blinking is fine.")
    ys = np.linspace(TOP, BOTTOM, LINES) * h
    start = (int(w * LEFT), int(ys[0]))
    wait_for(lambda: screens.draw_dot(page, start, theme, pulse=(math.sin(time.monotonic() * 3) + 1) / 2), (32,))
    lines, alike, at, todo = [None] * LINES, [0.0] * LINES, start, list(range(LINES))
    for go in range(3):
        if go:
            note = screens.message_page(w, h, "A few lines once more", "Your eyes were somewhere else there.", "", theme)
            glide(eyes, note, at, (int(w * LEFT), int(ys[todo[0]])), theme, 1.8)
            at = (int(w * LEFT), int(ys[todo[0]]))
        for k in todo:
            page = screens.empty_page(w, h, theme, line=(LEFT, RIGHT, ys[k] / h))
            slower = 1 + .4 * go                          # a missed line comes back slower
            glide(eyes, page, at, (int(w * LEFT), int(ys[k])), theme, back_s * slower)
            got = one_line(eyes, page, ys[k], w, theme, line_s * slower)
            at = (int(w * RIGHT), int(ys[k]))
            r = calibrate.followed(got["F"]["iris_side"], got["x"]) if got else 0.0
            if lines[k] is None or r > alike[k]:
                lines[k], alike[k] = got, r
        todo = [k for k in range(LINES) if alike[k] < calibrate.FOLLOWED]
        if not todo or len(todo) == LINES:                # all good, or it is not about attention
            break
    checks = still_dots(eyes, w, h, theme, at, back_s)
    keep = [k for k in range(LINES) if alike[k] >= calibrate.FOLLOWED]
    mapping = err = None
    if len(keep) >= 5 and min(keep) < 3 and max(keep) >= LINES - 3 and len(checks) >= 4:
        join = lambda key: np.concatenate([lines[k][key] for k in keep])  # noqa: E731
        F = {c: np.concatenate([lines[k]["F"][c] for k in keep]) for c in calibrate.USED}
        mapping, err = calibrate.fit_follow(join("t"), F, join("x"), join("y"),
                                            np.concatenate([[k] * len(lines[k]["t"]) for k in keep]), [c[:3] for c in checks])
    return {"mapping": mapping, "err": err, "px": mapping and mapping["px"], "lines": lines, "checks": checks,
            "alike": [round(a, 2) for a in alike], "how": "eight lines"}


def check_only(eyes, w, h, theme, w_mm, earlier):
    page = screens.message_page(w, h, "A quick check", "Look at each dot until it moves on. "
                                + how_long(*pace(w_mm), lines=0).capitalize() + ".",
                                "Space  start          Esc  stop", theme)
    start = (int(w * .5), int(h * .2))
    wait_for(lambda: screens.draw_dot(page, start, theme, pulse=(math.sin(time.monotonic() * 3) + 1) / 2), (32,))
    checks = still_dots(eyes, w, h, theme, start, pace(w_mm)[1])
    if len(checks) < 4:
        return None
    mapping, err = calibrate.shift(earlier, [c[:3] for c in checks])
    return {"mapping": mapping, "err": err, "px": mapping["px"], "lines": [], "checks": checks, "alike": [], "how": "quick check"}


def numbers(done):
    """What the eyes did, as short lists, to test better methods on later. No pictures."""
    def short(v):
        return {"t": [int(t - v["t"][0]) for t in v["t"]], "x": v["x"].round().tolist(), "y": float(v["y"][0]),
                **{k: np.round(a, 5).tolist() for k, a in v["F"].items()}}
    return {"lines": [v and short(v) for v in done["lines"]], "checks": [short(c[3]) for c in done["checks"]]}


def run(cap, mesh, w, h, theme="light", earlier=None, line_px=46, glasses=False, w_mm=None):
    """None = stopped with Esc. Otherwise the best result: {mapping, err, px, why, ...};
    its mapping is None if the eyes could not be read and the reader carried on."""
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    best, w_mm = None, w_mm or w * .25                    # a guess, if the screen does not say
    if earlier and any("head_nod" in earlier[a]["use"] for a in ("across", "down")):
        earlier = None                                    # see calibrate.py: learned the wrong thing
    try:
        if earlier:
            best = check_only(Eyes(cap, mesh), w, h, theme, w_mm, earlier)
            said = best and verdict(best, line_px)
            if best and (said["good"] or said["level"] == "rough" and best["err"] < 1.2 * np.hypot(*earlier["px"].values())):
                return {**best, "why": [], **said}         # about as good as it was: read
            best, earlier = None, "moved"                  # sitting differently: learn it afresh
        while True:
            eyes = Eyes(cap, mesh)
            done = measure(eyes, w, h, theme, w_mm, moved=earlier == "moved" and best is None)
            said = verdict(done, line_px)
            done = {**done, **said, "why": [] if said["good"] else reasons(eyes, done["lines"], done["alike"], done["px"], glasses)}
            if best and said["level"] == "poor":           # the same tip twice helps nobody
                done["why"] = done["why"][:1] + ["This may be as exact as it gets with this camera and light. Carrying on is fine."]
            print(f"eyes: {done['title']}" + (f" (across {done['px']['across']} px, down {done['px']['down']} px on dots it had not seen; "
                  f"lines followed {sum(a >= calibrate.FOLLOWED for a in done['alike'])} of {LINES})" if done["px"] else ""))
            if best is None or (done["err"] or 1e9) < (best["err"] or 1e9):
                best = done
            page = screens.result_page(w, h, done, theme)
            again = {"good": (), "rough": (13, 10), "poor": (32,)}[done["level"]]
            if wait_for(lambda: page, (32, 13, 10)) not in again:
                return best
    except Stopped:
        return None
    finally:
        cv2.destroyWindow(WIN)
