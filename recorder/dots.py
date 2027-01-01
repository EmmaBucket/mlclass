"""
Teaching the app this reader's eyes, before reading with the camera on.

A dot travels along six lines, down the page like a river, and the eyes go with it.
That gives hundreds of measurements instead of nine, and shows by itself whether the dot
was followed: a line that was not followed is simply shown again. Then six still dots, in
places the moving one never stopped, measure how far off the result is. They are kept out
of the learning until that number is known, so it is an honest one.

There is a short version, with four lines and four still dots. The reader picks it on the
first screen.

The browser draws the dot (dots.html), as often as the screen can show it. The camera is
read here, at its own pace, and each picture is matched to where the dot was at that moment.
While one loop did both, the dot could only move when the camera had a picture ready: 24
small jumps a second, which readers saw as a stutter and could not follow.

Someone who did this before on the same screen only gets the still dots, to move
the earlier result to today's seat.

The camera pictures are not kept. The numbers taken from them are (iris position, lid
opening, head direction), so that a better method can later be tested on real eyes.
"""
import base64
import html
import json
import math
import os
import time

import cv2
import numpy as np

from selenium.common.exceptions import WebDriverException

from recorder import calibrate, features
from recorder.theme import TOKENS

LENGTHS = {"full": 6, "short": 4}   # lines to follow; the reader picks, and it is remembered
SPEEDS = (30, 42, 55, 72, 95)   # mm of screen per second; the reader picks one, and it is remembered
USUAL = 2
SPAN_MM = 300                   # the lines are at least this wide (if the screen is), and wider for a wide text
TOP, BOTTOM, EDGE = .09, .91, .08
CHECKS = {"full": ((.25, .20), (.80, .30), (.50, .47), (.14, .63), (.86, .72), (.44, .84)),      # share of the lines, of the height
          "short": ((.25, .22), (.80, .45), (.14, .56), (.60, .80))}
SETTLE_S, HOLD_S = .35, .85     # the eyes land a little after the dot does
GOOD = 150                      # px, both directions together; and within two lines. Only such a reading counts for the reader's pace
ROUGH = (2.5, 4.5)              # up to this many words and lines off, it still shows which part is being read
WORD_PX = 95                    # about one word of the reading page, to say "off by" in words
STEP = 20                       # ms between two points of the path


class Stopped(Exception):
    """The reader pressed Esc."""


# ------------------------------------------------------------------- where the dot goes
class Path:
    """The way of the dot: where it is at every moment, written down before it leaves."""

    def __init__(self, x, y):
        self.t, self.x, self.y, self.full = [0.0], [float(x)], [float(y)], [0.0]

    @property
    def ms(self):
        return self.t[-1]

    def add(self, t, x, y, full=None):
        """t: ms from here on."""
        at = self.ms
        self.t += [at + float(v) for v in t]
        self.x += [float(v) for v in x]
        self.y += [float(v) for v in y]
        self.full += [0.0] * len(t) if full is None else [float(v) for v in full]

    def glide(self, x, y, seconds):
        """There without a jolt: slow at both ends."""
        u = np.linspace(0, 1, max(2, int(seconds * 1000 / STEP)) + 1)[1:]
        s = u * u * (3 - 2 * u)
        self.add(u * seconds * 1000, self.x[-1] + (x - self.x[-1]) * s, self.y[-1] + (y - self.y[-1]) * s)

    def rest(self, seconds, fill=False):
        u = np.linspace(0, 1, max(2, int(seconds * 1000 / STEP)) + 1)[1:]
        self.add(u * seconds * 1000, [self.x[-1]] * len(u), [self.y[-1]] * len(u), u if fill else None)

    def river(self, lines, x0, x1, speed):
        """Along the lines (their heights in px), to and fro with a bend in between, at one
        steady speed. A way back to the left would be a jump the eyes cannot follow.
        Returns the first and last ms of every line."""
        right = abs(self.x[-1] - x0) <= abs(self.x[-1] - x1)
        px, py, ends, bend = [], [], [], np.linspace(-math.pi / 2, math.pi / 2, 40)
        for n, y in enumerate(lines):
            a, b = (x0, x1) if right else (x1, x0)
            if n:                                         # half an ellipse from the line before
                gap = y - lines[n - 1]
                out = min(abs(gap) / 2, 90) * (-1 if right else 1)
                px += list(a + out * np.cos(bend))[1:-1]
                py += list(lines[n - 1] + gap * (np.sin(bend) + 1) / 2)[1:-1]
            ends.append(len(px))
            px += list(np.linspace(a, b, 60))
            py += [y] * 60
            ends.append(len(px) - 1)
            right = not right
        way = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
        fine = np.linspace(0, way[-1], int(way[-1] / 2) + 2)
        ramp = np.minimum(fine, way[-1] - fine) / (.4 * speed)     # .8 s to get going, and to come to rest
        v = speed * np.sqrt(np.clip(ramp, .02, 1))
        t = np.concatenate([[0], np.cumsum(np.diff(fine) / ((v[1:] + v[:-1]) / 2))]) * 1000
        grid, start = np.append(np.arange(STEP, t[-1], STEP), t[-1]), self.ms
        s = np.interp(grid, t, fine)
        self.add(grid, np.interp(s, way, px), np.interp(s, way, py))
        when = start + np.interp(way[ends], fine, t)
        return list(zip(when[::2], when[1::2]))

    def at(self, ms):
        return np.interp(ms, self.t, self.x), np.interp(ms, self.t, self.y)

    def keys(self):
        return np.round(np.column_stack([self.t, self.x, self.y, self.full]), 2).tolist()

    def line(self):
        """As an SVG path, so the reader sees where the dot will go."""
        return "M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in zip(self.x, self.y))


# --------------------------------------------------------------- the window it is shown in
class Stage:
    """The page with the dot, in the window the text will open in: same place, same colours."""

    def __init__(self, browser, theme):
        self.b = browser
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dots.html"), encoding="utf-8") as fh:
            page = fh.read().replace("__TOKENS__", TOKENS).replace("__THEME__", f' data-theme="{html.escape(theme)}"')
        browser.get("data:text/html;charset=utf-8;base64," + base64.b64encode(page.encode()).decode())
        self.w, self.h = self.ask("size()")
        rect = browser.get_window_rect()
        self.off = rect["x"], rect["y"] + rect["height"] - self.h      # its corner on the screen
        best = None
        for _ in range(9):                                # the page's clock and ours, to a millisecond or two
            a = time.monotonic()
            js = self.ask("now()")
            b = time.monotonic()
            if best is None or b - a < best[0]:
                best = b - a, (a + b) / 2 * 1000 - js
        self.ahead = best[1]

    def ask(self, call, *args):
        return self.b.execute_script("return stage." + call, *args)

    def play(self, path, wait=80, loop=False, since=0.0):
        """Sends the dot on its way. Returns the moment it leaves, in ms of our own clock."""
        at = time.monotonic() * 1000 + (-since if loop else wait)
        self.ask("play(arguments[0], arguments[1], arguments[2])", path.keys(), at - self.ahead, loop)
        return at

    def card(self, **what):
        self.ask("card(arguments[0])", what)

    def hold(self, gone=False):
        """Stops the dot where it is (or takes it away), and says where that is."""
        return self.ask("hold(arguments[0])", gone)

    def hide(self):
        self.ask("hide()")

    def track(self, d=""):
        self.ask("track(arguments[0])", d)

    def pressed(self):
        keys = self.ask("keys()")
        if "stop" in keys:
            raise Stopped
        return keys

    def wait(self, *keys):
        """The first of these keys or buttons that is pressed."""
        while True:
            for k in self.pressed():
                if k in keys:
                    return k
            time.sleep(.04)

    def drawn(self):
        """The moments the dot was drawn, in ms since it left."""
        return np.array(self.ask("seen()") or [], float)


# ------------------------------------------------------------------------- the camera
class Eyes:
    """The camera, one frame at a time, and what the picture looked like meanwhile."""

    def __init__(self, cap, mesh):
        self.cap, self.mesh, self.n, self.faces, self.light = cap, mesh, 0, 0, []
        self.stood, self.drawn = 0, []                    # longest moment the dot stood still, and how often it was drawn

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


def watch(stage, eyes, path):
    """The dot goes its way; every camera picture is noted with where the dot was then."""
    t0, rows, n = stage.play(path), [], 0
    while time.monotonic() * 1000 < t0 + path.ms:
        t, f = eyes.look()
        n += 1
        if n % 8 == 0:
            stage.pressed()                               # Esc works at any moment
        if f and t >= t0:
            rows.append((t - t0, f))
    seen = stage.drawn()                                  # if the screen itself stood still, so did the dot
    if len(seen) > 1:
        gap = np.diff(seen)
        eyes.stood = max(eyes.stood, int(gap.max()))
        eyes.drawn.append(1000 / np.median(gap))
        frozen = [(a, a + g) for a, g in zip(seen, gap) if g > 120]
        rows = [r for r in rows if not any(a < r[0] < b + 100 for a, b in frozen)]
    return [(t, f, *path.at(t)) for t, f in rows]


def heights(length, h):
    """How high the lines are, in px."""
    return np.linspace(TOP, BOTTOM, LENGTHS[length]) * h


def still(path, box, h, speed, length):
    """Adds the still dots to a path. Returns [(x, y, from ms, to ms)]."""
    out, (x0, x1) = [], box
    for fx, fy in CHECKS[length]:
        x, y = x0 + fx * (x1 - x0), fy * h
        path.glide(x, y, max(1.0, math.hypot(x - path.x[-1], y - path.y[-1]) / (1.5 * speed)))
        path.rest(SETTLE_S)
        a = path.ms
        path.rest(HOLD_S, fill=True)
        out.append((x, y, a, path.ms))
    return out


def looked(rows, dots):
    """The frames of each still dot: [(x, y, F, packed)]."""
    out = []
    for x, y, a, b in dots:
        got = pack([r for r in rows if a <= r[0] <= b])
        if got and len(got["t"]) >= 5:
            out.append((x, y, got["F"], got))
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
    if sum(a >= calibrate.FOLLOWED for a in alike) < len(alike) - 1:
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
def span(w, mm, text_px=0):
    """Left and right end of the lines, in px. As wide as the text and a little more, in the
    middle, where the text is: on a wide monitor the rest is never read, and following a dot
    to its far corners takes the head along."""
    px = min(max(SPAN_MM * w / mm, 1.2 * text_px), (1 - 2 * EDGE) * w)
    return (w - px) / 2, (w + px) / 2


def in_time(ms):
    s = ms / 1000
    return f"about {round(s / 5) * 5} seconds" if s < 55 else "about a minute" if s < 78 else "about a minute and a half" if s < 105 else "about two minutes"


def start(stage, box, mm_px, step, length, moved):
    """The first screen. The dot already runs up and down the first line, so the reader can
    set its speed by looking at it, and pick the short version or the full one.
    Returns the speed step, the length and where the dot was."""
    y, loop, t0 = TOP * stage.h, None, None

    def lasts(length, speed):
        whole = Path(box[0], y)
        whole.river(list(heights(length, stage.h)), *box, speed)
        still(whole, box, stage.h, speed, length)
        return in_time(whole.ms)
    while True:
        speed = SPEEDS[step] * mm_px
        new = Path(box[0], y)
        new.river([y], *box, speed)                       # there
        new.river([y], *box, speed)                       # and back
        since = 0.0 if loop is None else ((time.monotonic() * 1000 - t0) % loop.ms) / loop.ms * new.ms       # carry on from the same spot
        loop, t0 = new, stage.play(new, loop=True, since=since)
        many = {6: "six", 4: "four"}[LENGTHS[length]]
        stage.card(title="Follow the dot with your eyes",
                   lines=[["You\u2019re sitting differently from last time, so the dot moves once more." if moved else
                           f"It winds down the page in {many} slow lines, then {many} dots stand still.", False],
                          ["Keep your head still and move only your eyes. Blinking is fine.", False]],
                   speed=[step, len(SPEEDS)], after="This is how fast it will go.",
                   pick=[["short", "Short", lasts("short", speed), length == "short"],
                         ["full", "Full", lasts("full", speed), length == "full"]],
                   buttons=[["go", "Start", "Space", "main"], ["stop", "Stop", "Esc", "quiet"]])
        asked = stage.wait("go", "slower", "faster", "short", "full", "other")
        if asked == "go":
            return step, length, stage.hold()
        if asked in LENGTHS or asked == "other":
            length = asked if asked in LENGTHS else "full" if length == "short" else "short"
        else:
            step = min(len(SPEEDS) - 1, max(0, step + (1 if asked == "faster" else -1)))


def learn(lines, alike, checks):
    """From the followed lines to (mapping, error), or (None, None) if too few were followed."""
    n, keep = len(lines), [k for k, a in enumerate(alike) if lines[k] and a >= calibrate.FOLLOWED]
    if len(keep) < min(4, n - 1) or min(keep) > n // 4 or max(keep) < n - 1 - n // 4 or len(checks) < (4 if n > 4 else 3):
        return None, None                                 # top, bottom and most between are needed
    join = lambda key: np.concatenate([lines[k][key] for k in keep])  # noqa: E731
    F = {c: np.concatenate([lines[k]["F"][c] for k in keep]) for c in calibrate.USED}
    mapping, err = calibrate.fit_follow(join("t"), F, join("x"), join("y"),
                                        np.concatenate([[k] * len(lines[k]["t"]) for k in keep]), [c[:3] for c in checks])
    mapping["dot"] = "river"
    return mapping, err


def again(raw):
    """An earlier calibration, learned once more from its saved numbers, so that a better way
    of learning does not cost the reader another round of dots."""
    def full(v):
        return {"t": np.array(v["t"], float), "x": np.array(v["x"], float), "y": np.full(len(v["t"]), float(v["y"])),
                "F": {k: np.array(v[k], float) for k in calibrate.USED}}
    lines = [v and full(v) for v in raw.get("lines") or []]
    if not lines:
        return None
    alike = [calibrate.followed(v["F"]["iris_side"], v["x"]) if v else 0.0 for v in lines]
    return learn(lines, alike, [(float(np.median(v["x"])), v["y"], full(v)["F"]) for v in raw["checks"]])[0]


def up_to_date(conn, sid, mapping):
    """The mapping of an earlier session, as today's method would have learned it."""
    if all(mapping[a]["use"] == list(use) for a, use in calibrate.AXES.items()):
        return mapping
    row = conn.execute("SELECT value FROM events WHERE session_id = ? AND kind = 'eyes_raw'", (sid,)).fetchone()
    return (row and again(json.loads(row[0]))) or None


def measure(stage, eyes, box, mm_px, step, length, moved=False):
    """The moving dot and the check. Returns a result; its mapping is None if too little was followed."""
    step, length, at = start(stage, box, mm_px, step, length, moved)
    speed, ys, n = SPEEDS[step] * mm_px, heights(length, stage.h), LENGTHS[length]
    lines, alike, todo = [None] * n, [0.0] * n, list(range(n))
    for go in range(3):
        path, slower = Path(*at), 1 / (1 + .3 * go)       # a missed line comes back slower
        path.glide(box[0], ys[todo[0]], 2.0 if go else max(1.2, abs(at[0] - box[0]) / (1.5 * speed)))
        path.rest(.5)
        river = Path(path.x[-1], path.y[-1])
        river.river([ys[k] for k in todo], *box, speed * slower)
        ends = path.river([ys[k] for k in todo], *box, speed * slower)
        if go:
            stage.card(title="A few lines once more", lines=[["Your eyes were somewhere else there.", False]])
            stage.track()
            time.sleep(1.6)
        stage.hide()
        stage.track(river.line())
        rows = watch(stage, eyes, path)
        for k, (a, b) in zip(todo, ends):
            got = pack([r for r in rows if a <= r[0] <= b])
            r = calibrate.followed(got["F"]["iris_side"], got["x"]) if got else 0.0
            if lines[k] is None or r > alike[k]:
                lines[k], alike[k] = got, r
        at, todo = (path.x[-1], path.y[-1]), [k for k in range(n) if alike[k] < calibrate.FOLLOWED]
        if not todo or len(todo) == n:                    # all good, or it is not about attention
            break
    stage.track()
    path = Path(*at)
    dots = still(path, box, stage.h, speed, length)
    checks = looked(watch(stage, eyes, path), dots)
    ox, oy = stage.off                                    # from the window to the screen, where the reading is measured
    for v in [v for v in lines if v] + [c[3] for c in checks]:
        v["x"], v["y"] = v["x"] + ox, v["y"] + oy
    checks = [(x + ox, y + oy, F, v) for x, y, F, v in checks]
    mapping, err = learn(lines, alike, checks)
    return {"mapping": mapping, "err": err, "px": mapping and mapping["px"], "lines": lines, "checks": checks,
            "alike": [round(a, 2) for a in alike], "how": f"{n} lines", "step": step, "speed": SPEEDS[step], "length": length}


def check_only(stage, eyes, box, mm_px, step, length, earlier):
    speed = SPEEDS[step] * mm_px
    path = Path((box[0] + box[1]) / 2, TOP * stage.h)
    path.rest(.3)
    dots = still(path, box, stage.h, speed, length)
    wait = Path(path.x[0], path.y[0])
    wait.rest(1)
    stage.play(wait, loop=True)
    stage.card(title="A quick check", lines=[["Look at each dot until it moves on.", False], [in_time(path.ms).capitalize() + ".", False]],
               buttons=[["go", "Start", "Space", "main"], ["stop", "Stop", "Esc", "quiet"]])
    stage.wait("go")
    stage.hide()
    checks = looked(watch(stage, eyes, path), dots)
    if len(checks) < len(dots) - (2 if len(dots) > 4 else 1):
        return None
    ox, oy = stage.off
    checks = [(x + ox, y + oy, F, {**v, "x": v["x"] + ox, "y": v["y"] + oy}) for x, y, F, v in checks]
    mapping, err = calibrate.shift(earlier, [c[:3] for c in checks])
    return {"mapping": mapping, "err": err, "px": mapping["px"], "lines": [], "checks": checks, "alike": [], "how": "quick check",
            "step": step, "speed": SPEEDS[step], "length": length}


def numbers(done):
    """What the eyes did, as short lists, to test better methods on later. No pictures."""
    def short(v):
        return {"t": [int(t - v["t"][0]) for t in v["t"]], "x": v["x"].round().tolist(), "y": float(v["y"][0]),
                **{k: np.round(a, 5).tolist() for k, a in v["F"].items()}}
    return {"lines": [v and short(v) for v in done["lines"]], "checks": [short(c[3]) for c in done["checks"]],
            **{k: done[k] for k in ("speed", "length", "drawn", "stood") if k in done}}


def show_result(stage, done):
    """How well the eyes can be followed, per direction, and what would help."""
    level, lines = done["level"], [[t, True] for t in done["why"]]
    if level == "rough":
        lines = [["The app can tell which part you are reading, but not which word.", True]] + [[t, False] for t in done["why"][:1]]
    elif level == "poor":
        lines += [["You can also carry on. Your parts and tapped words count either way, and with Read along "
                   "the app learns your eyes from the voice while you read.", False]]
    stage.hold(gone=True)
    stage.card(title=done["title"], rows=[list(r) for r in done["rows"]], lines=lines, buttons={
        "good": [["go", "Start reading", "Space", "main"]],
        "rough": [["go", "Start reading", "Space", "main"], ["enter", "Try once more", "Return", ""]],
        "poor": [["go", "Try again", "Space", "main"], ["enter", "Carry on", "Return", ""]]}[level])


def run(cap, mesh, browser, theme="light", earlier=None, line_px=46, text_px=0, glasses=False, w_mm=None, screen_w=None,
        step=USUAL, length="full"):
    """None = stopped with Esc. Otherwise the best result: {mapping, err, px, why, step, ...};
    its mapping is None if the eyes could not be read and the reader carried on."""
    stage = Stage(browser, theme)
    mm_px = (screen_w or stage.w) / (w_mm or 350)         # px of screen per mm of desk
    box, step, best = span(stage.w, stage.w / mm_px, text_px), min(len(SPEEDS) - 1, max(0, step)), None
    length = length if length in LENGTHS else "full"
    if earlier and earlier.get("dot") != "river":
        earlier = None                                    # learned from a dot that stuttered: learn it afresh
    try:
        if earlier:
            best = check_only(stage, Eyes(cap, mesh), box, mm_px, step, length, earlier)
            said = best and verdict(best, line_px)
            if best and (said["good"] or said["level"] == "rough" and best["err"] < 1.2 * np.hypot(*earlier["px"].values())):
                return {**best, "why": [], **said}         # about as good as it was: read
            best, earlier = None, "moved"                  # sitting differently: learn it afresh
        while True:
            eyes = Eyes(cap, mesh)
            done = measure(stage, eyes, box, mm_px, step, length, moved=earlier == "moved" and best is None)
            step, length, said = done["step"], done["length"], verdict(done, line_px)
            done = {**done, **said, "why": [] if said["good"] else reasons(eyes, done["lines"], done["alike"], done["px"], glasses),
                    "drawn": round(float(np.median(eyes.drawn))) if eyes.drawn else None, "stood": eyes.stood}
            if best and said["level"] == "poor":           # the same tip twice helps nobody
                done["why"] = done["why"][:1] + ["This may be as exact as it gets with this camera and light. Carrying on is fine."]
            print(f"eyes: {done['title']}" + (f" (across {done['px']['across']} px, down {done['px']['down']} px on dots it had not seen; "
                  f"lines followed {sum(a >= calibrate.FOLLOWED for a in done['alike'])} of {len(done['alike'])}; "
                  f"dot drawn {done['drawn']} times a second)" if done["px"] else ""))
            if best is None or (done["err"] or 1e9) < (best["err"] or 1e9):
                best = done
            show_result(stage, done)
            retry = {"good": (), "rough": ("enter",), "poor": ("go",)}[done["level"]]
            if stage.wait("go", "enter") not in retry:
                return {**best, "step": step, "length": length}
    except Stopped:
        return None
    except WebDriverException:                             # the window was closed
        return None
