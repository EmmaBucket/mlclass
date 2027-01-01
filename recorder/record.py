"""
The recorder, rebuilt around the database.

    python recorder/record.py            -> pick a user, calibrate, read, record

Flow: user picker (click a name or add one) -> 9-dot calibration -> the browser
opens the text -> recording runs until you press q in the camera window -> a
"how hard was that?" prompt -> session summary saved.

Kept from your original: MediaPipe face mesh, the word-map idea (every word
wrapped in a span so gaze can be attributed to a word), Selenium for scroll.
Changed: eye geometry (recorder/features.py -- the old vertical math divided by
zero), norm->screen mapping is now calibrated per sitting (recorder/calibrate.py),
and storage is SQLite keyed by user_id instead of loose CSVs keyed by whatever
name was typed that day ("Emma" and "Emma B" are different people to a CSV).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from recorder import _env  # noqa: E402,F401  -- re-launches in the mlclass env if needed
import json
import math
import re
import subprocess
import time
import tkinter as tk
from tkinter import simpledialog

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recorder import db, dots, features, calibrate, follow, rhythm, screens, struggle, words

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reading.db")

# Started from the home page (app.py): the answers arrive here instead of being
# asked in windows, and progress goes back as lines that begin with "@".
FROM_HOME = "ADAPTIVE_SETUP" in os.environ


def tell_home(kind, text=""):
    if FROM_HOME:
        print(f"@{kind} {text}", flush=True)


class CannotRead(Exception):
    """The chosen page gave too little text to build a reading page from."""
DEFAULT_URL = "https://gsas.harvard.edu/news/reading-between-leaves-importance-being-good-reader"


# ---------------------------------------------------------------- user picker
def pick_user(conn):
    """A window with one button per known user, plus 'new user...'.
    Clicking 'Emma' returns Emma's user_id -- the pairing you asked for."""
    result = {}
    root = tk.Tk()
    root.title("Who is reading?")
    root.geometry("300x400")
    tk.Label(root, text="Who is reading?", font=("Helvetica", 16)).pack(pady=10)

    def choose(uid):
        result["uid"] = uid
        root.destroy()

    for uid, name, n_sessions in db.list_users(conn):
        tk.Button(root, text=f"{name}  ({n_sessions} sessions)", width=24,
                  command=lambda u=uid: choose(u)).pack(pady=4)

    def new_user():
        name = simpledialog.askstring("New user", "Name:", parent=root)
        if name and name.strip():
            choose(db.get_or_create_user(conn, name.strip()))

    tk.Button(root, text="+ new user...", width=24, command=new_user).pack(pady=12)
    root.mainloop()
    return result.get("uid")


def display_info():
    """Physical screen size in mm (macOS). Pixels alone can't compare devices:
    2560px on a 27-inch monitor and on a 13-inch laptop are ~2x different letter
    heights on the retina, and reading behaviour follows the physical size."""
    try:
        import Quartz
        d = Quartz.CGMainDisplayID()
        size = Quartz.CGDisplayScreenSize(d)
        return float(size.width), float(size.height)
    except Exception:
        return None, None


def setup_form(conn, uid):
    """One window, every pre-session question -- her call: many sequential
    dialogs fatigue the user before the reading even starts. Returns a dict:
    device, glasses, feeling, source(kind, value), reuse_calibration."""
    from tkinter import ttk, filedialog
    known = db.known_devices(conn, uid)
    root = tk.Tk(); root.title("Session setup"); root.geometry("460x720")
    root.resizable(True, True)
    pad = {"padx": 14, "pady": 5, "anchor": "w"}

    out = {}

    def start():
        cam = camera.get().strip()
        out.update(camera=(None if cam.startswith("(") else cam),
                   no_camera=bool(nocam.get()),
                   chapters=int(chapters.get() or 3),
                   device=(device.get() or "unnamed").strip(),
                   glasses=int(glasses.get()),
                   feeling=(feeling.get() or None),
                   reuse=bool(reuse.get()),
                   kind=kind.get(),
                   url=(url_box.get().strip() or DEFAULT_URL),
                   file=picked["file"])
        root.destroy()

    # packed FIRST with side="bottom": the button owns the bottom strip no
    # matter how tall the rest grows -- packed last, it was the first thing
    # clipped when macOS fonts made the column taller than the window.
    tk.Button(root, text="Start session", font=("Helvetica", 13, "bold"),
              command=start).pack(side="bottom", pady=14)

    tk.Label(root, text="Session setup", font=("Helvetica", 16, "bold")).pack(**pad)

    tk.Label(root, text="Camera (which one is pointed at you):",
             font=("Helvetica", 12, "bold")).pack(**pad)
    cam_names = [n for n, _ in camera_inventory()]
    camera = ttk.Combobox(root, values=cam_names + ["(choose visually)"], width=28)
    remembered_name = db.get_setting(conn, "camera_name")
    camera.set(remembered_name if remembered_name in cam_names
               else (cam_names[0] if cam_names else "(choose visually)"))
    camera.pack(**pad)

    tk.Label(root, text="Screen you are reading on:",
             font=("Helvetica", 12, "bold")).pack(**pad)
    device = ttk.Combobox(root, values=known, width=28)
    if known: device.set(known[0])
    device.pack(**pad)

    glasses = tk.BooleanVar()
    tk.Checkbutton(root, text="wearing glasses", variable=glasses).pack(**pad)

    tk.Label(root, text="How do you feel?").pack(**pad)
    feeling = ttk.Combobox(root, values=["Energized", "Rested", "Neutral",
                                         "Tired", "Fatigued"], width=28)
    feeling.pack(**pad)

    reuse = tk.BooleanVar(value=True)
    tk.Checkbutton(root, text="reuse last good calibration for this device",
                   variable=reuse).pack(**pad)
    # app.py passes the home screen's choice through the environment; otherwise
    # fall back to whatever was used last time
    _env_nocam = os.environ.get("CLAUDE_READ_NO_CAMERA")
    nocam = tk.BooleanVar(value=(_env_nocam == "1") if _env_nocam is not None
                          else bool(int(db.get_setting(conn, "last_no_camera", "0") or 0)))
    tk.Checkbutton(root, text="just read  (no camera, no calibration -- page, voice and notes only)",
                   variable=nocam).pack(**pad)

    tk.Label(root, text="Chapters to prepare ahead:").pack(**pad)
    chapters = ttk.Combobox(root, values=["1", "3", "5", "10"], width=6)
    chapters.set("3")
    chapters.pack(**pad)

    tk.Label(root, text="Read:").pack(**pad)
    kind = tk.StringVar(value="url_adaptive")
    tk.Radiobutton(root, text="web page -- ADAPTIVE layout", variable=kind,
                   value="url_adaptive").pack(**pad)
    tk.Radiobutton(root, text="web page -- original look", variable=kind,
                   value="url").pack(**pad)
    url_box = tk.Entry(root, width=44); url_box.pack(**pad)
    picked = {"file": None}

    def browse():
        f = filedialog.askopenfilename(parent=root, title="Choose a text file",
            filetypes=[("text", "*.txt *.md *.html *.htm"), ("all", "*.*")])
        if f:
            picked["file"] = f
            kind.set("file")
            file_btn.config(text="file: " + os.path.basename(f))

    file_btn = tk.Button(root, text="...or choose a file on this computer", command=browse)
    file_btn.pack(**pad)

    root.mainloop()
    return out or None


def pick_device(conn, uid):
    """This user's known screens as buttons, plus 'new screen...'. Same idea as
    the user picker: a stored label beats retyping (and re-typo-ing) it."""
    known = db.known_devices(conn, uid)
    if not known:
        return ask("Device", "Short name for this machine/screen (e.g. 'macbook-13'):")
    result = {}
    root = tk.Tk(); root.title("Which screen?"); root.geometry("300x300")
    tk.Label(root, text="Which screen are you on?", font=("Helvetica", 14)).pack(pady=10)

    def choose(label):
        result["d"] = label; root.destroy()

    for label in known:
        tk.Button(root, text=label, width=24, command=lambda l=label: choose(l)).pack(pady=4)

    def new():
        name = simpledialog.askstring("New screen", "Short name:", parent=root)
        if name and name.strip():
            choose(name.strip())

    tk.Button(root, text="+ new screen...", width=24, command=new).pack(pady=12)
    root.mainloop()
    return result.get("d")


def ask(title, prompt):
    root = tk.Tk(); root.withdraw()
    answer = simpledialog.askstring(title, prompt, parent=root)
    root.destroy()
    return answer


# ------------------------------------------------------------------ camera picker
from recorder.cameras import camera_inventory  # noqa: E402  (kept light: see that file)


def camera_fingerprint():
    """A stable signature of the current camera line-up: sorted Unique IDs.
    Same fingerprint => a saved index still means the same physical device."""
    return "|".join(sorted(uid for _, uid in camera_inventory()))


def _alive(cap, deadline_s=2.0):
    """A camera is alive if ANY read succeeds within the deadline. macOS needs
    warm-up frames, and a single failed first read used to send the user
    straight back to the picker."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        ok, _ = cap.read()
        if ok:
            return True
        time.sleep(0.1)
    return False


def _sees_a_face(cap, face_mesh, tries=8):
    """Does this camera have a person in front of it? The only question that
    actually matters -- and unlike names or indices, the camera itself answers."""
    for _ in range(tries):
        ok, frame = cap.read()
        if not ok:
            continue
        if face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks:
            return True
    return False


def auto_camera(face_mesh, preferred_name=None, max_probe=6):
    """Open the camera that sees the reader -- no questions asked.

    Naming cameras turned out to be unreliable on macOS: system_profiler omits
    Continuity cameras, and even AVFoundation's order did not match OpenCV's
    indices on this machine (verified from a user screenshot: labels landed on
    the wrong tiles). So we stop trusting names and ask each camera directly.

    Order tried: the remembered/preferred one, then everything else, with
    phone-ish devices LAST so a nearby iPhone never wins by default.
    """
    inv = camera_inventory()
    names = [n for n, _ in inv]
    n_cams = max(len(inv), 2)

    def phoneish(i):
        n = names[i].lower() if i < len(names) else ""
        return any(w in n for w in ("iphone", "ipad", "continuity", "desk view"))

    order = list(range(min(n_cams, max_probe)))
    if preferred_name and preferred_name in names:
        p = names.index(preferred_name)
        order = [p] + [i for i in order if i != p]
    # snapshot positions BEFORE sorting: .index() on a list being sorted reads
    # the half-sorted list and raises/misorders
    pos = {v: k for k, v in enumerate(order)}
    order.sort(key=lambda i: (phoneish(i), pos[i]))           # phones last, stable

    opened = None
    for i in order:
        cap = open_camera(i, warm=1.0)
        if cap is None:
            continue
        if _sees_a_face(cap, face_mesh):
            label = names[i] if i < len(names) else f"index {i}"
            print(f"camera: index {i} ({label}) -- it can see you")
            auto_camera.chosen = i
            return cap
        if opened is None:                    # keep the first working one as a backup
            opened = (i, cap)
        else:
            cap.release()
    if opened:
        i, cap = opened
        if phoneish(i):
            # nobody in frame anywhere and the only working camera is a phone:
            # do not quietly adopt it -- that is how the iPhone became the saved
            # camera. Hand back to the picker instead.
            cap.release()
            return None
        print(f"camera: index {i} (no face detected yet -- press C in the preview "
              f"to try another)")
        auto_camera.chosen = i
        return cap
    return None


def open_camera(index, warm=1.2):
    """Open one camera index and confirm it actually delivers frames."""
    cap = cv2.VideoCapture(int(index))
    if cap.isOpened() and _alive(cap, deadline_s=warm):
        return cap
    cap.release()
    return None


def pick_camera(max_probe=5, remembered=None, fingerprint=None, preferred_name=None):
    """Show a live thumbnail from every camera macOS offers; press its number.

    Why not just VideoCapture(0): on a Mac, index 0 is whichever camera the OS
    currently favours -- often the iPhone (Continuity Camera) or a monitor's
    webcam, not the laptop. Indices also reshuffle as devices come and go, so a
    hardcoded number breaks next week. Seeing the pictures is the only robust
    answer to 'which camera is which'.
    """
    # A remembered camera opens directly -- probing every device wakes them all
    # (a Continuity iPhone chimes every time).
    #
    # But an OpenCV index is not an identity: macOS renumbers devices when the
    # iPhone appears or disappears, so index 1 can be the laptop today and gone
    # tomorrow. So we remember the index TOGETHER with a fingerprint of the
    # camera list at the time it was chosen, and only trust the index when the
    # list still looks the same. The inventory check opens nothing.
    pick_camera.chosen = None
    pick_camera.explicit = False               # only a real user click saves a preference

    # The reader named a camera in the setup form: use its position in the
    # system_profiler list. Names are stable; indices are not.
    if preferred_name:
        names = [n for n, _ in camera_inventory()]
        if preferred_name in names:
            idx = names.index(preferred_name)
            cap = open_camera(idx)
            if cap is not None:
                pick_camera.chosen = idx
                pick_camera.explicit = True
                print(f"camera: index {idx} = {preferred_name} "
                      f"(press C in the preview if that is the wrong one)")
                return cap
            print(f"'{preferred_name}' (index {idx}) would not start -- falling back")
    now_fp = camera_fingerprint()
    # A remembered index is only meaningful together with the camera line-up it
    # was chosen from. Without a stored fingerprint we do NOT trust it -- that
    # is how a stale '1' opened an iPhone's rear camera.
    if remembered is not None and fingerprint and fingerprint == now_fp:
        try:
            cap = cv2.VideoCapture(int(remembered))
        except (TypeError, ValueError):
            cap = None
        if cap is not None:
            if cap.isOpened() and _alive(cap):
                pick_camera.chosen = int(remembered)
                return cap
            cap.release()
    elif remembered is not None:
        print("camera line-up changed since last time -- re-checking")

    found = []                                     # (index, VideoCapture, frame)
    n_known = len(camera_inventory()) or max_probe
    for i in range(max(max_probe, n_known)):
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened() and _alive(cap, deadline_s=0.8)
        frame = cap.read()[1] if ok else None
        if ok and frame is not None:
            found.append((i, cap, frame))
        else:
            cap.release()
            # stop once we have seen every camera the OS reported (a transient
            # failure on one index used to hide every camera after it)
            if len(found) >= n_known:
                break
    if not found:
        return None
    if len(found) == 1:                            # nothing to choose between
        pick_camera.chosen = found[0][0]
        return found[0][1]

    win = "press the number of the camera showing YOU (Esc = first)"
    choice = found[0][0]
    names = [n for n, _ in camera_inventory()]
    while True:
        tiles = []
        for k, (i, cap, last) in enumerate(found):  # live view, not a stale frame
            ok, frame = cap.read()
            if not ok:
                frame = last                        # one dropped read != blank strip
            t = cv2.resize(frame, (320, 240))
            # label by the camera's OWN index (found may skip indices), and
            # strip non-ASCII -- OpenCV's font drew a curly apostrophe as "???"
            raw = names[i] if i < len(names) else ""
            label = f"{i}: {raw.encode('ascii', 'ignore').decode()}" if raw else str(i)
            cv2.putText(t, label[:22], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(t)
        if not tiles:                               # np.hstack([]) would raise
            break
        cv2.imshow(win, np.hstack(tiles))
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            break
        if ord("0") <= k <= ord("9") and any(i == k - ord("0") for i, _, _ in found):
            choice = k - ord("0")
            pick_camera.explicit = True             # a real choice: worth saving
            break
    cv2.destroyWindow(win)
    keep = None
    for i, cap, _ in found:
        if i == choice:
            keep = cap
        else:
            cap.release()
    pick_camera.chosen = choice
    return keep


# ------------------------------------------------------------ tracking preview
def tracking_preview(cap, face_mesh):
    """Show the user their own face with the tracker's dots drawn on their irises,
    BEFORE calibration. If the dots aren't on your pupils, no amount of
    calibration can fix it -- fix seating/lighting here instead.

    SPACE continues (only enabled once tracking is healthy), C switches to the
    next camera (wrong one opened?), Esc aborts.
    Returns True to continue, "switch" to try another camera, False to abort."""
    win = "Camera check"
    while True:
        ok, frame = cap.read()
        if not ok:
            return False
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        msgs, healthy = [], False
        # lighting: mean brightness of the frame centre, where the face should be
        h, w = frame.shape[:2]
        brightness = float(frame[h//4:3*h//4, w//4:3*w//4].mean())
        if brightness < 60:
            msgs.append("It\u2019s too dark. Put a light in front of you, not behind.")
        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            f = features.extract(lms, frame.shape)
            # draw where the tracker thinks the irises are
            for idx_set in (features.R_IRIS, features.L_IRIS):
                c = np.mean([[lms[i].x * w, lms[i].y * h] for i in idx_set], axis=0)
                cv2.circle(frame, (int(c[0]), int(c[1])), 4, (0, 255, 0), -1)
            for i in (features.R_CORNER_OUT, features.R_CORNER_IN, features.R_LID_UP,
                      features.R_LID_LOW, features.L_CORNER_OUT, features.L_CORNER_IN,
                      features.L_LID_UP, features.L_LID_LOW):
                cv2.circle(frame, (int(lms[i].x * w), int(lms[i].y * h)), 2, (255, 200, 0), -1)
            if f["norm_x"] is None:
                msgs.append("Move closer to the camera.")
            elif f["ear"] is not None and f["ear"] < 0.18:
                msgs.append("Your eyes look nearly closed. Raise the screen or your chin.")
            elif f["eye_span"] < 90:
                msgs.append("Sit a little closer.")
            else:
                healthy = True
                msgs.append("Your eyes are being followed. Press Space.")
        else:
            msgs.append("I can\u2019t see a face yet. Look at the camera.")
        cv2.imshow(win, screens.camera_check(frame, msgs[0], healthy))
        k = cv2.waitKey(15) & 0xFF
        if k == 27:
            cv2.destroyWindow(win); return False
        if k in (ord("c"), ord("C")):
            cv2.destroyWindow(win); return "switch"
        if k == 32 and healthy:
            cv2.destroyWindow(win); return True


# ---------------------------------------------------------------- calibration
def line_height(prefs):
    """Pixels from one line of text to the next on this reader's page."""
    own = ((prefs or {}).get("typo") or {}).get("comfort") or {}
    return own.get("size", 22) * own.get("lead", 2.0)


def text_width(prefs):
    """Pixels from the left to the right end of the text on this reader's page, roughly:
    a letter is about .55 of the text size wide."""
    own = ((prefs or {}).get("typo") or {}).get("comfort") or {}
    return own.get("measure", 62) * own.get("size", 22) * .55


# ------------------------------------------------------------------- reading material
def measured_wpm(conn, uid, default=135):
    """The reader's own pace: distinct words visited per minute, averaged over
    their sessions with trustworthy calibration (<150 px). Becomes the
    read-along default -- the voice starts at the speed their eyes go."""
    row = conn.execute("""
        SELECT SUM(n)*60.0/SUM(dur) FROM (
          SELECT COUNT(DISTINCT sa.word_index) n, MAX(sa.t_ms)/1000.0 dur
          FROM samples sa JOIN sessions se USING(session_id)
          WHERE se.user_id=? AND se.calib_error < 150 AND sa.word_index IS NOT NULL
          GROUP BY sa.session_id HAVING dur > 30)""", (uid,)).fetchone()
    return round(row[0]) if row and row[0] else default


def _next_link(html_text, base_url):
    """Where does this page say the NEXT one is? Books are chapters, and a
    reader who finishes one should not have to go hunting for the next."""
    import urllib.parse
    pats = [r'<link[^>]+rel="next"[^>]+href="([^"]+)"',
            r'<a[^>]+href="([^"]+)"[^>]*class="[^"]*navigation-next',
            r'<a[^>]+class="[^"]*navigation-next[^"]*"[^>]*href="([^"]+)"',
            r'<a[^>]+rel="next"[^>]+href="([^"]+)"']
    for pat in pats:
        m = re.search(pat, html_text, re.I)
        if m:
            return urllib.parse.urljoin(base_url, m.group(1))
    return None


_DECOR = {"rounded-full", "avatar", "icon", "logo", "emoji", "badge", "invisible", "sr-only"}     # how pages name their small change
SMALL = 64                              # px: anything this small is an icon, not a figure


def picture_line(a):
    """An <img> tag's attributes -> its line in the text file, or "" if it only decorates the page.

    The line keeps the width the author gave it: ![what it shows](address){w=672}. Pages carry
    many pictures that are not part of the article. One blog post of 2,500 words had 25 of them,
    all portraits of its readers and covers of other posts, each a few millimetres wide on the
    original page and up to a full column wide here (31 December 2026)."""
    names = {c.strip("!").split(":")[-1] for c in (a.get("class") or "").split()}
    alt = re.sub(r"[\[\]\s]+", " ", a.get("alt") or "").strip()

    def px(side):
        m = (re.match(r"\s*(\d+)(?:px)?\s*$", a.get(side) or "")
             or re.search(rf"(?:^|;)\s*{side}\s*:\s*(\d+)(?:\.\d+)?px", a.get("style") or ""))
        if m:
            return int(m.group(1))
        for c in names:                                    # Tailwind: size-9 is 36 px
            m = re.match(rf"(?:size|{side[0]})-(\d+)$", c)
            if m:
                return int(m.group(1)) * 4
        return None
    w, h = px("width"), px("height")
    if (not a.get("src") or names & _DECOR or a.get("aria-hidden") == "true" or a.get("role") == "presentation"
            or re.search(r"\b(?:avatar|logo|icon)$", alt, re.I) or max(w or 0, h or 0) in range(1, SMALL)):
        return ""
    return f"![{alt}]({a['src']})" + (f"{{w={w}}}" if w and w >= SMALL else "")


_FURNITURE = re.compile(r"(?:^|[\s_-])(?:infobox|navbox|sidebar|metadata|[a-z]*mbox|toc|highlighttable|rouge-table)", re.I)


# A box that asks for an email address in the middle of an article. Left out only when it is small:
# some sites put a whole article in a container with such a name.
_SIGNUP = re.compile(r"(?:^|[\s_-])(?:newsletter|marketo|mailchimp|subscribe|sign-?up)(?:[\s_-]|$)", re.I)
_SIGNUP_WORDS = 60


def table_lines(rows, caption=""):
    """A table of a page -> lines for the text file, as markdown writes tables, or "" if it only arranges the page.
    rows: [[(text, columns wide, rows high, is it a heading), ...], ...]."""
    grid, heads, hang = [], [], {}                         # hang: column -> how many more rows a tall cell covers
    for r in rows:
        line, head, cells = [], [], list(r)
        while cells or hang.get(len(line)):
            if hang.get(len(line)):
                hang[len(line)] -= 1
                line.append("")
                continue
            text, wide, high, is_head = cells.pop(0)
            for i in range(max(1, min(int(wide), 50))):
                if int(high) > 1:
                    hang[len(line)] = int(high) - 1
                line.append("" if i else " ".join(text.split()).replace("|", "\\|"))
            head.append(bool(is_head) or not text.strip())
        if any(line):
            grid.append(line)
            heads.append(all(head))
    if len(grid) > 2 and heads[0] and sum(map(bool, grid[0])) == 1 < len(grid[0]) and grid[0][0]:
        caption = caption or grid[0][0]                    # one heading across the whole table is its title
        del grid[0], heads[0]
    wide = max(map(len, grid), default=0)
    full = [c for line in grid for c in line if c]
    if len(grid) < 2 or wide < 2 or len(full) < .4 * wide * len(grid) or max(len(c.split()) for c in full) > 80:
        return ""
    if not heads[0]:
        grid.insert(0, [""] * wide)
    row = lambda line: "| " + " | ".join(line + [""] * (wide - len(line))) + " |"  # noqa: E731
    return "\n".join(([" ".join(caption.split())] if caption.strip() else []) + [row(grid[0]), "|" + " --- |" * wide, *map(row, grid[1:])])


def fetch_article_text(url):
    """Pull the readable text out of a web page: headings, paragraphs, list
    items -- skipping script/style/nav chrome. Deliberately simple (stdlib
    HTMLParser); good for article-like pages, not web apps."""
    import urllib.request
    from html.parser import HTMLParser

    class Grab(HTMLParser):
        KEEP = {"p", "h1", "h2", "h3", "h4", "li", "dt", "dd", "figcaption"}
        CODE = {"pre"}                      # code and console output: keep verbatim
        SKIP = {"script", "style", "nav", "footer", "header", "aside"}
        EMPH = {"strong": "**", "b": "**", "em": "*", "i": "*", "code": "`"}
        LEVEL = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "### "}

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.blocks, self.buf, self.keeping, self.skipping = [], [], 0, 0
            self.tables = []                # the ones we are inside of, innermost last
            self.boxes = []                 # sign-up boxes: [tag, how many of that tag are open, first block]

        def cell_done(self):
            t = self.tables[-1]
            if t["cell"]:
                tag, text, wide, high = t["cell"]
                if tag == "caption": t["caption"] = "".join(text)
                else:
                    if not t["rows"]: t["rows"].append([])
                    t["rows"][-1].append(("".join(text), wide, high, tag == "th"))
            t["cell"] = None

        def in_table(self, tag, a):
            """Notes what a table holds while its text is also read the normal way, because only at
            its end is it clear whether it is a table or a page arranged with one."""
            if tag == "table":
                for t in self.tables: t["data"] = False            # a table with a table in it arranges the page
                data = not (_FURNITURE.search(a.get("class") or "") or a.get("role") in ("presentation", "none") or "hidden" in a)
                self.tables.append({"rows": [], "cell": None, "caption": "", "data": data, "at": len(self.blocks), "buf": len(self.buf)})
            elif not self.tables: return
            elif tag == "tr":
                self.cell_done(); self.tables[-1]["rows"].append([])
            elif tag in ("td", "th", "caption"):
                self.cell_done()
                n = [int(m.group()) if (m := re.match(r"\d+", a.get(k) or "")) else 1 for k in ("colspan", "rowspan")]
                self.tables[-1]["cell"] = (tag, [], *n)
            elif tag == "pre": self.tables[-1]["data"] = False     # code with line numbers
            elif self.tables[-1]["cell"] and tag in ("p", "br", "li", "div"): self.tables[-1]["cell"][1].append(" ")
            elif self.tables[-1]["cell"] and tag in self.EMPH: self.tables[-1]["cell"][1].append(" " + self.EMPH[tag])

        def table_done(self):
            self.cell_done()
            t = self.tables.pop()
            lines = table_lines(t["rows"], t["caption"]) if t["data"] else ""
            if lines:                       # its cells are in it, so not once more as loose lines
                self.blocks[t["at"]:] = [lines] + [b for b in self.blocks[t["at"]:] if b.startswith("![")]
                del self.buf[t["buf"]:]

        def handle_starttag(self, tag, attrs):
            if tag == "img" and not self.skipping:
                # figures are blocks of their own, not text inside a paragraph
                line = picture_line(dict(attrs))
                if line:
                    self.blocks.append(line)
                return
            if not self.skipping:
                self.in_table(tag, dict(attrs))
                for b in self.boxes: b[1] += b[0] == tag
                if tag in ("div", "section", "form") and not self.tables and _SIGNUP.search(dict(attrs).get("class") or ""):
                    self.boxes.append([tag, 1, len(self.blocks)])
            if tag in self.SKIP: self.skipping += 1
            elif tag in self.CODE and not self.skipping:
                self.in_code = True; self.buf = []
            elif tag in self.KEEP and not self.skipping and not getattr(self, "in_code", False):
                self.keeping += 1
                self.level = self.LEVEL.get(tag, "")
            elif tag in self.EMPH and self.keeping and not self.skipping:
                self.buf.append(" " + self.EMPH[tag])

        def handle_startendtag(self, tag, attrs):
            self.handle_starttag(tag, attrs)

        def handle_endtag(self, tag):
            if tag == "img": return
            if not self.skipping:
                for b in self.boxes: b[1] -= b[0] == tag
                while self.boxes and not self.boxes[-1][1]:
                    at = self.boxes.pop()[2]
                    if sum(len(x.split()) for x in self.blocks[at:]) < _SIGNUP_WORDS: del self.blocks[at:]
            if self.tables and not self.skipping:
                if tag == "table": self.table_done(); return
                if tag in ("td", "th", "caption", "tr"): self.cell_done()
                elif self.tables[-1]["cell"] and tag in self.EMPH: self.tables[-1]["cell"][1].append(self.EMPH[tag] + " ")
            if tag in self.SKIP: self.skipping = max(0, self.skipping - 1)
            elif tag in self.CODE and getattr(self, "in_code", False):
                self.in_code = False
                code = "".join(self.buf).strip("\n")
                if code.strip():
                    # fenced, so the page builder can render it as untouched code
                    self.blocks.append("```\n" + code + "\n```")
                self.buf = []
            elif tag in self.EMPH and self.keeping:
                self.buf.append(self.EMPH[tag] + " ")
            elif tag in self.KEEP and self.keeping:
                self.keeping -= 1
                text = " ".join("".join(self.buf).split())
                # keep natural spacing around markers: squeezing them made
                # "the **console** (the" render as "the**console**(the"
                text = re.sub(r"\s{2,}", " ", text)
                if tag == "figcaption":             # belongs to the picture above it: same block, next line
                    if text and self.blocks and re.match(r"!\[[^\n]*$", self.blocks[-1]):
                        self.blocks[-1] += "\n" + text
                elif tag == "dt" and text:          # the word a definition list explains, however short
                    self.blocks.append("**" + text.replace("*", "").strip() + "**")
                elif len(text.split()) >= 3 or (getattr(self, "level", "") and text):
                    self.blocks.append(getattr(self, "level", "") + text)
                self.buf = []
                self.level = ""

        def handle_data(self, data):
            if self.tables and self.tables[-1]["cell"] and not self.skipping:
                self.tables[-1]["cell"][1].append(data)
            if getattr(self, "in_code", False) and not self.skipping:
                self.buf.append(data)                       # whitespace matters here
            elif self.keeping and not self.skipping:
                self.buf.append(data)

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html_bytes = urllib.request.urlopen(req, timeout=20).read()
    html_text = html_bytes.decode("utf-8", errors="replace")
    fetch_article_text.next_url = _next_link(html_text, url)
    g = Grab(); g.feed(html_text)
    text = "\n\n".join(g.blocks)
    if len(text.split()) >= 50:
        return text
    # thin shell -> the page paints its content with JavaScript (bookdown does
    # this: 51 KB of HTML, zero <p> tags). urllib sees the skeleton; a real
    # browser sees the text. Render it headless and harvest what a reader sees.
    print("static fetch too thin -- rendering the page in a headless browser...")
    from selenium import webdriver
    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    d = webdriver.Chrome(options=opts)
    try:
        d.get(url)
        time.sleep(3)                       # let the scripts paint
        blocks, nxt = d.execute_script("""
            // keep code/output blocks verbatim and IN ORDER with the prose --
            // a programming textbook is unreadable without them
            // Keep the author's own emphasis. A textbook bolds the terms that
            // matter; stripping that throws away the writer's own difficulty
            // signal, which is better than anything we can infer.
            function markup(el){
              let out = '';
              for (const n of el.childNodes){
                if (n.nodeType === 3) out += n.nodeValue;
                else if (n.nodeType === 1){
                  const inner = markup(n).trim(), t = n.tagName;
                  if (t === 'BR') out += ' ';
                  if (!inner) continue;
                  if (t === 'STRONG' || t === 'B') out += ' **' + inner + '** ';
                  else if (t === 'EM' || t === 'I') out += ' *' + inner + '* ';
                  else if (t === 'CODE') out += ' `' + inner + '` ';
                  else if (/^(P|DIV|LI)$/.test(t)) out += ' ' + inner + ' ';
                  else out += markup(n);
                }
              }
              return out;
            }
            const drawn = (el) => { const b = el.getBoundingClientRect(), s = getComputedStyle(el);      // a figure, or decoration?
              return s.visibility !== 'hidden' && s.display !== 'none' && !(Math.max(b.width, b.height) < SMALL_PX && el.complete)
                && !/\\b(avatar|logo|icon)$/i.test(el.alt || ''); };
            // a real table, or a page arranged with one? (table_lines judges the rest)
            const cells = (t) => [...t.rows].map(r => [...r.cells].map(c => [markup(c).replace(/\\s+/g, ' ').trim(), c.colSpan, c.rowSpan, c.tagName === 'TH']));
            const isData = (t) => !/FURNITURE/i.test(t.className) && !/^(presentation|none)$/.test(t.getAttribute('role') || '') && !t.querySelector('table, pre')
                && t.getBoundingClientRect().width > 0 && t.rows.length > 1 && [...t.rows].some(r => r.cells.length > 1) && !cells(t).flat().some(c => c[0].split(' ').length > 80);
            const data = new Set([...document.querySelectorAll('table')].filter(isData));
            const signup = [...document.querySelectorAll('div, section, form')].filter(e => /SIGNUP/i.test(e.getAttribute('class') || '') && e.innerText.split(/\\s+/).length < BOXWORDS);
            const blocks = [...document.querySelectorAll('p, h1, h2, h3, h4, li, dt, dd, pre, img, figcaption, table')]
              .filter(el => el.tagName === 'TABLE' ? data.has(el) : el.tagName === 'IMG' || !data.has(el.closest('table')))
              .filter(el => !el.closest('nav, footer, aside, header') && !signup.some(b => b.contains(el)))
              .filter(el => !(el.tagName !== 'PRE' && el.closest('pre')))
              .filter(el => el.tagName !== 'IMG' || drawn(el))
              .filter(el => el.tagName === 'FIGCAPTION' || !el.closest('figcaption'))
              .map(el => {
                if (el.tagName === 'IMG')            // plots, diagrams, figures
                  return '![' + (el.alt || '').replace(/[\\[\\]\\s]+/g, ' ').trim() + '](' + el.src + ')'
                       + (el.getBoundingClientRect().width >= SMALL_PX ? '{w=' + Math.round(el.getBoundingClientRect().width) + '}' : '');
                if (el.tagName === 'TABLE') return 'TABLE ' + JSON.stringify([cells(el), el.caption ? el.caption.innerText : '']);
                if (el.tagName === 'DT') return '**' + el.innerText.replace(/[*\\s]+/g, ' ').trim() + '**';
                if (el.tagName === 'FIGCAPTION') return 'CAPTION ' + markup(el).replace(/\\s+/g, ' ').trim();
                if (el.tagName === 'PRE')
                  return '```\\n' + el.innerText.replace(/\\s+$/, '') + '\\n```';
                const txt = markup(el).replace(/\\s+/g, ' ').trim();
                const level = {H1: '# ', H2: '## ', H3: '### ', H4: '### '}[el.tagName] || '';
                return level + txt;
              })
              .filter(t => t.startsWith('```') || t.startsWith('#') || t.startsWith('![') || t.startsWith('TABLE ') || /^[*]{2}[^*]+[*]{2}$/.test(t)
                           || t.split(' ').length >= 3);
            const n = document.querySelector('link[rel=next], a.navigation-next, a[rel=next]');
            return [blocks, n ? n.href : null];
        """.replace("SMALL_PX", str(SMALL)).replace("FURNITURE", _FURNITURE.pattern)
            .replace("SIGNUP", _SIGNUP.pattern).replace("BOXWORDS", str(_SIGNUP_WORDS)))
        blocks = [table_lines(*json.loads(b[6:])) if b.startswith("TABLE ") else b for b in blocks]
        blocks = [b for b in blocks if b]
        for i in range(len(blocks) - 1, 0, -1):            # a caption goes into its picture's block, on the next line
            if blocks[i].startswith("CAPTION "):
                if blocks[i - 1].startswith("![") and len(blocks[i]) > 8:
                    blocks[i - 1] += "\n" + blocks[i][8:]
                del blocks[i]
        fetch_article_text.next_url = nxt
        return "\n\n".join(blocks)
    finally:
        d.quit()


def fetch_images(text, base_url, out_dir):
    """Pull every figure into the local text folder and rewrite the links.

    Remote links would work while online, but this page is a local file she may
    reopen later or print into a study sheet, so the plots have to live here.
    """
    import hashlib
    import urllib.parse
    import urllib.request

    from recorder import adapt
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    got = [0]

    def grab(m):
        alt, src = m.group(1), urllib.parse.urljoin(base_url, m.group(2))
        if src.startswith("data:"):
            return m.group(0)
        given = m.group(3) or ""
        ext = os.path.splitext(urllib.parse.urlparse(src).path)[1][:5] or ".png"
        name = hashlib.sha1(src.encode()).hexdigest()[:16] + ext
        path = os.path.join(img_dir, name)
        if not os.path.exists(path):
            try:
                req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=20).read()
                if len(data) < 200:                    # spacer gif / tracking pixel
                    return ""
                with open(path, "wb") as fh:
                    fh.write(data)
            except Exception as e:
                print(f"  (figure not fetched: {e})")
                return ""
        if not given and max(adapt.picture_size(path) or (SMALL,)) < SMALL:      # an icon after all
            return ""
        got[0] += 1
        return f"![{alt}](img/{name}){given}"

    out = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)(\{w=\d+\})?", grab, text)
    if got[0]:
        print(f"  {got[0]} figure(s) saved with the chapter")
    return out


def build_chapter_chain(url, depth=3):
    """Adapt this chapter AND the next few, each linking on to the following one.

    Reading a book means finishing a chapter and continuing. Building only the
    page you started on turns every chapter boundary into a dead end -- so we
    follow the book's own 'next' link and pre-build ahead. Cheap: a chapter is
    ~1,000 words of text and a few hundred KB of HTML.
    """
    from recorder import adapt
    tmp_dir = os.path.join(os.path.dirname(DB_PATH), "texts")
    os.makedirs(tmp_dir, exist_ok=True)

    chapters, seen, nxt = [], set(), url
    while nxt and len(chapters) < max(1, depth) and nxt not in seen:
        seen.add(nxt)
        fetch_article_text.next_url = None
        try:
            text = fetch_article_text(nxt)
        except Exception as e:
            print(f"  could not fetch {nxt}: {e}")
            break
        following = fetch_article_text.next_url
        if len(text.split()) >= 50:
            text = fetch_images(text, nxt, tmp_dir)
            name = re.sub(r"[^\w.-]+", "_", nxt.split("//")[-1])[:60]
            src = os.path.join(tmp_dir, name + ".txt")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(text)
            blocks = [b for b in text.split("\n\n") if b.strip()]
            title = next((b for b in blocks[:4] if re.match(r"\s*(chapter|part|\d+[.\s])",
                                                            b, re.I)), None)
            if not title:                       # else the first block that isn't the
                title = blocks[1] if len(blocks) > 1 else blocks[0]   # book's own title
            chapters.append({"src": src, "url": nxt, "title": title.strip()[:70]})
        elif chapters:
            print(f"  skipping {nxt.split('/')[-1]} (stub, {len(text.split())} words)")
        nxt = following

    if not chapters:
        return []
    built = []
    for i, ch in enumerate(chapters):          # build backwards so each knows its next
        pass
    for i in range(len(chapters) - 1, -1, -1):
        ch = chapters[i]
        next_href = os.path.basename(built[0]) if built else None
        next_title = chapters[i + 1]["title"] if i + 1 < len(chapters) else None
        out = adapt.build_page(ch["src"], tmp_dir, wpm=pick_text.wpm,
                               model=resolve_text.model, profile=resolve_text.profile,
                               next_href=next_href, next_title=next_title,
                               prefs=resolve_text.prefs, density=resolve_text.density,
                               memory=resolve_text.memory)
        built.insert(0, out)
    print(f"  adapted {len(built)} chapter(s); Next moves through them without leaving "
          f"the adaptive layout")
    return built


def marking_density(conn, user_id, default=0.12):
    """How much of a page to mark as 'hard'.

    She reads more and more in focus mode, which shows no difficulty marks at
    all. Rather than ignoring that, let it pull the marked share down: all-comfort
    reading keeps 12% of words marked, all-focus reading settles at 4%, and
    anything between interpolates. Her behaviour tunes the page, not a constant.
    """
    perf = db.profile_performance(conn, user_id)
    total = sum(d["seconds"] for d in perf.values())
    if total < 300:                       # under five minutes of evidence: leave it alone
        return default
    calm = (perf.get("focus", {}).get("seconds", 0)
            + 0.5 * perf.get("skim", {}).get("seconds", 0)) / total
    return round(0.12 - 0.08 * calm, 3)


def favourite_profile(conn, user_id, default="comfort"):
    """The reading mode this reader actually spends the most time in."""
    rows = conn.execute("""
        SELECT e.value, COUNT(*) FROM events e JOIN sessions s USING(session_id)
        WHERE s.user_id = ? AND e.kind = 'profile' AND e.value IS NOT NULL
        GROUP BY e.value ORDER BY COUNT(*) DESC LIMIT 1""", (user_id,)).fetchone()
    return rows[0] if rows else default


def resolve_text(cfg):
    """Turn the setup form's answers into (url_for_selenium, human_name)."""
    if cfg["kind"] == "file" and cfg["file"]:
        path = cfg["file"]
        if path.lower().endswith((".html", ".htm")):
            return "file://" + os.path.abspath(path), os.path.basename(path)
        from recorder import adapt
        out = adapt.build_page(path, os.path.join(os.path.dirname(DB_PATH), "texts"),
                               wpm=pick_text.wpm, model=resolve_text.model,
                               profile=resolve_text.profile, prefs=resolve_text.prefs,
                               density=resolve_text.density, test=bool(cfg.get("test")),
                               memory=resolve_text.memory)
        return "file://" + os.path.abspath(out), os.path.basename(path)
    url = cfg["url"]
    if cfg["kind"] == "url_adaptive":
        try:
            chain = build_chapter_chain(url, depth=int(cfg.get("chapters", 3)))
            if not chain:
                raise ValueError("page yielded too little text")
            return "file://" + os.path.abspath(chain[0]), url
        except Exception as e:
            # LOUD failure. This used to print only to a terminal the reader
            # wasn't watching, so the session silently recorded the plain
            # website and the adaptive design appeared "not to work".
            if FROM_HOME:
                raise CannotRead(str(e))         # the home page says so, beside the link
            print(f"could not adapt {url} ({e}); asking the reader")
            retry = ask("Adaptive layout not possible",
                        f"This page gave too little text to adapt ({e}).\n\n"
                        "It is probably a contents page or a stub chapter.\n\n"
                        "Enter a different URL to adapt instead, or leave blank "
                        "to read the ORIGINAL page with no adaptive layout:")
            if retry and retry.strip():
                return resolve_text({**cfg, "url": retry.strip()})
            print("continuing with the ORIGINAL page (no adaptive layout)")
    return url, url


def pick_text():
    """URL, or a local file (.txt/.md/.html). Local text is wrapped in a clean,
    readable page -- which later becomes the page the adaptive layout rewrites.
    Returns (url_for_selenium, human_name)."""
    from tkinter import filedialog
    root = tk.Tk(); root.title("What to read?"); root.geometry("320x180")
    choice = {}

    def use_url_adaptive():
        choice["v"] = ("url_adaptive", None); root.destroy()

    def use_url():
        choice["v"] = ("url", None); root.destroy()

    def use_file():
        path = filedialog.askopenfilename(parent=root, title="Choose a text file",
            filetypes=[("text", "*.txt *.md *.html *.htm"), ("all", "*.*")])
        if path:
            choice["v"] = ("file", path); root.destroy()

    tk.Label(root, text="Read from:", font=("Helvetica", 14)).pack(pady=10)
    tk.Button(root, text="web page -- ADAPTIVE layout", width=26,
              command=use_url_adaptive).pack(pady=4)
    tk.Button(root, text="web page -- original look", width=26,
              command=use_url).pack(pady=4)
    tk.Button(root, text="a file on this computer", width=26,
              command=use_file).pack(pady=4)
    root.mainloop()
    kind, path = choice.get("v", ("url", None))
    if kind in ("url", "url_adaptive"):
        url = ask("Text", "URL to read (blank = default):") or DEFAULT_URL
        if kind == "url_adaptive":
            try:
                text = fetch_article_text(url)
                if len(text.split()) < 50:
                    raise ValueError("page yielded too little text")
                tmp_dir = os.path.join(os.path.dirname(DB_PATH), "texts")
                os.makedirs(tmp_dir, exist_ok=True)
                name = re.sub(r"[^\w.-]+", "_", url.split("//")[-1])[:60]
                src = os.path.join(tmp_dir, name + ".txt")
                with open(src, "w", encoding="utf-8") as fh:
                    fh.write(text)
                from recorder import adapt
                out = adapt.build_page(src, tmp_dir, wpm=pick_text.wpm)
                return "file://" + os.path.abspath(out), url
            except Exception as e:
                print(f"could not adapt {url} ({e}); opening as-is")
        return url, url
    if path.lower().endswith((".html", ".htm")):
        return "file://" + os.path.abspath(path), os.path.basename(path)
    # plain text/markdown -> the adaptive page (profiles + hard-word styling)
    from recorder import adapt
    out = adapt.build_page(path, os.path.join(os.path.dirname(DB_PATH), "texts"),
                           wpm=pick_text.wpm)
    return "file://" + os.path.abspath(out), os.path.basename(path)


# ------------------------------------------------------------------- browser
def open_window(url, theme="light"):
    """Chrome, in a window of its own that fills the screen. The dot is shown here first, and
    then the text, so nothing jumps between the two."""
    from selenium import webdriver

    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    if ".adaptive.html" in url:              # our own page: a plain window, nothing but the text
        options.add_argument("--app=data:text/html,<body bgcolor=%23" + ("1C1B19" if theme == "dark" else "FBF7F0") + ">")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
    try:
        driver = webdriver.Chrome(options=options)
    except Exception:
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager
        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    if ".adaptive.html" in url:              # a plain window opens small: use the whole screen
        try:
            driver.set_window_rect(0, 0, *pyautogui.size())
        except Exception:
            pass
    return driver


def open_text(driver, url):
    """Open the page in that window and map its words.

    Selenium's own driver manager resolves chromedriver from a local cache, so
    there is no network round-trip on every launch (webdriver_manager cost
    ~1.3 s per start and failed offline). And instead of a fixed 3 s sleep we
    wait until the page is actually ready -- usually well under a second."""
    is_ours = ".adaptive.html" in url
    driver.get(url)
    deadline = time.monotonic() + (8 if is_ours else 3)
    while time.monotonic() < deadline:
        try:
            ready = driver.execute_script(
                "return document.readyState === 'complete' && "
                "(arguments[0] ? !!document.querySelector('span[data-w]') : true);", is_ours)
        except Exception:
            ready = False
        if ready:
            break
        time.sleep(0.05)
    if not is_ours:
        time.sleep(1.0)                      # third-party pages: let scripts paint
    word_map = read_word_map(driver)
    rect = driver.get_window_rect()
    header = rect["height"] - driver.execute_script("return window.innerHeight;")
    return word_map, rect["x"], rect["y"] + header


SCROLLER_JS = """
// Find the element that actually scrolls this page. On our own adaptive pages
// that is the window; on a gitbook/bookdown page the window NEVER moves --
// an inner container (.body-inner) scrolls instead, so window.scrollY stays 0
// forever and every gaze gets attributed to whatever word was at that screen
// position when the page loaded.
(function(){
  const text = document.querySelector('#text') || document.body;
  let el = text, found = null;
  while (el && el !== document.body){
    const st = getComputedStyle(el);
    if (/(auto|scroll)/.test(st.overflowY) && el.scrollHeight > el.clientHeight + 4){
      found = el; break;
    }
    el = el.parentElement;
  }
  if (!found){
    for (const c of document.querySelectorAll('div,main,section,article')){
      const st = getComputedStyle(c);
      if (/(auto|scroll)/.test(st.overflowY) && c.scrollHeight > c.clientHeight + 40
          && c.clientHeight > window.innerHeight * 0.5){ found = c; break; }
    }
  }
  window.__mlScroller = found;
  window.__mlScrollTop = function(){
    return window.__mlScroller ? window.__mlScroller.scrollTop
                               : (window.scrollY || document.documentElement.scrollTop || 0);
  };
  return found ? (found.id || found.className || found.tagName) : "window";
})();
"""


def install_scroller(driver):
    """Teach the page how to report its own scroll position. Returns a label."""
    try:
        return driver.execute_script(SCROLLER_JS) or "window"
    except Exception as e:
        print(f"  (could not detect the scroller: {e})")
        return "window"


def read_word_map(driver):
    """Where every word sits on the page right now. Re-run after navigation."""
    install_scroller(driver)
    return driver.execute_script("""
        var wordMap = [];
        var own = document.querySelectorAll('span[data-w]');
        if (own.length > 0) {              // adaptive page: it brings its own
            var st0 = window.__mlScrollTop ? window.__mlScrollTop() : window.scrollY;
            own.forEach(span => {          // indexed spans -- rewrapping would
                var r = span.getBoundingClientRect();   // destroy its styling
                if (r.width <= 0 || r.height <= 0) return;
                wordMap.push({text: span.innerText.trim(), left: r.left,
                              top: r.top + st0,
                              right: r.right, bottom: r.bottom + st0});
            });
            return wordMap;
        }
        // Only LEAF blocks, and never site chrome. Rewriting a parent <li>
        // detaches its nested children (a gitbook sidebar is ~200 nested <li>),
        // which produced ~1,600 zero-area duplicate "words" and destroyed every
        // navigation link on the page.
        [...document.querySelectorAll('p, h1, h2, li')]
          .filter(n => !n.querySelector('p, h1, h2, li'))
          .filter(n => !n.closest('nav, aside, header, footer'))
          .forEach(node => {
            node.innerHTML = node.innerText.split(/\\s+/)
                .map(w => `<span>${w}</span>`).join(' ');
            node.querySelectorAll('span').forEach(span => {
                var r = span.getBoundingClientRect();
                // a zero-area box is a hidden or collapsed element: it can never
                // be looked at, and it would pollute the words table
                var st = window.__mlScrollTop ? window.__mlScrollTop() : window.scrollY;
                if (span.innerText.trim().length > 0 && r.width > 0 && r.height > 0)
                    wordMap.push({text: span.innerText.trim(), left: r.left,
                                  top: r.top + st,               // scroller coords
                                  right: r.right, bottom: r.bottom + st});
            });
        });
        return wordMap;
    """)


class WordIndex:
    """Which word is under the gaze? Four numpy comparisons over every box at once.

    The obvious python loop costs ~3.5 ms per frame on a 3000-word page; this
    costs ~0.02 ms. Same answer (verified against the loop on 2000 random
    gazes) -- the win is that numpy does the comparisons in C, in bulk."""

    def __init__(self, word_map):
        self.L = np.array([w["left"] for w in word_map], float)
        self.R = np.array([w["right"] for w in word_map], float)
        self.T = np.array([w["top"] for w in word_map], float)
        self.B = np.array([w["bottom"] for w in word_map], float)

    def at(self, gx, gy, scroll_y, off_x, off_y):
        x, y = gx - off_x, gy - off_y + scroll_y      # screen -> document coords
        hit = np.flatnonzero((self.L <= x) & (x <= self.R) & (self.T <= y) & (y <= self.B))
        return int(hit[0]) if hit.size else None


# ---------------------------------------------------------------------- main
RECORDER_VERSION = "v37: skipped parts are shown, and a place for daydreams"


def main():
    print(f"recorder {RECORDER_VERSION}")
    conn = db.connect(DB_PATH)
    cfg = json.loads(os.environ["ADAPTIVE_SETUP"]) if FROM_HOME else None
    uid = cfg["uid"] if cfg else pick_user(conn)
    if uid is None:
        print("no user chosen"); return

    screen_w, screen_h = pyautogui.size()   # calibration + session row need these

    cfg = cfg or setup_form(conn, uid)
    if not cfg:
        print("setup cancelled"); return
    db.set_setting(conn, "last_no_camera", int(cfg.get("no_camera", False)))

    pick_text.wpm = measured_wpm(conn, uid)
    from recorder import personalize
    resolve_text.model = personalize.load(conn, uid)      # None until enough data
    resolve_text.prefs = db.get_prefs(conn, uid)
    resolve_text.profile = resolve_text.prefs.get("profile") or favourite_profile(conn, uid)
    resolve_text.density = (resolve_text.prefs.get("mark_density")
                            or marking_density(conn, uid))
    resolve_text.prefs["stretch"] = struggle.stretch_words(conn, uid)      # words in one part
    resolve_text.memory = words.for_page(conn, uid)       # words and parts that were hard before
    if resolve_text.memory["active"] or resolve_text.memory["lost"]:
        print(f"remembered: {len(resolve_text.memory['active'])} words you are working on, "
              f"{len(resolve_text.memory['lost'])} parts that slipped away")
    if cfg.get("test"):
        # The test passage looks the same for everyone, with no word marked: data
        # collected on a page the model had already marked would teach it its own guesses.
        resolve_text.prefs = {**db.DEFAULT_PREFS, "profile": "focus", "theme": "light",
                              "hint_seen": 1}
        resolve_text.profile, resolve_text.model = "focus", None
    p = resolve_text.prefs
    print(f"your settings: mode {resolve_text.profile}, "
          f"{p.get('wpm') or pick_text.wpm} wpm, voice {p.get('voice') or 'best available'}, "
          f"hardest {resolve_text.density:.0%} of words set the pace of the breaks")
    if resolve_text.model:
        print(f"word difficulty: {resolve_text.model['weight_you']:.0%} learned from "
              f"the {resolve_text.model['taps']} words you tapped")
    else:
        print("word difficulty: general model (yours starts at 15 tapped words)")
    try:
        url, text_name = resolve_text(cfg)
    except CannotRead:
        tell_home("problem", "There wasn\u2019t enough text on that page. Check that the link opens in your "
                             "browser and goes to a chapter or article, not a contents page.")
        return
    print("ADAPTIVE layout: " + ("YES -> " + os.path.basename(url)
                                 if url.endswith(".adaptive.html")
                                 else "NO (reading the original page)"))

    if cfg.get("no_camera"):
        cap = face_mesh = mapping = err = eyes_done = None
        browser = open_window(url)
        calib_note = "reading-only session (no eye tracking)"
        print("reading-only: no camera, no calibration")
    else:
        tell_home("phase", "camera")
        face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
        cap = auto_camera(face_mesh,
                          preferred_name=cfg.get("camera") or db.get_setting(conn, "camera_name"))
        if cap is None:
            print("no camera found -- check System Settings > Privacy & Security > Camera")
            tell_home("problem", "No camera answered. Check System Settings, Privacy & Security, Camera, "
                                 "or turn off \u201cFollow my eyes\u201d to read without it.")
            return
        pick_camera.chosen = getattr(auto_camera, "chosen", 0)

        # Can the tracker see your pupils -- and is this even the right camera?
        # C cycles to the next one, so a wrong camera is never a dead end.
        names = [n for n, _ in camera_inventory()]
        while True:
            verdict = tracking_preview(cap, face_mesh)
            if verdict is True:
                break
            cap.release()
            if verdict is False:
                print("aborted at tracking check"); return
            start = (pick_camera.chosen or 0) + 1        # "switch": try the next one
            cap = None
            for step in range(max(len(names), 5)):
                idx = (start + step) % max(len(names), 5)
                cap = open_camera(idx)
                if cap is not None:
                    pick_camera.chosen = idx
                    pick_camera.explicit = True
                    print(f"camera: {names[idx] if idx < len(names) else 'index ' + str(idx)}")
                    break
            if cap is None:
                print("no other camera responded"); return

        # Save the choice the reader CONFIRMED by pressing SPACE on a good preview,
        # together with the camera line-up it belongs to.
        if pick_camera.chosen is not None:
            db.set_setting(conn, "camera_index", pick_camera.chosen)
            db.set_setting(conn, "camera_fingerprint", camera_fingerprint())
            if pick_camera.chosen < len(names):
                db.set_setting(conn, "camera_name", names[pick_camera.chosen])

        calib_note = None
        prev = (db.last_calibration(conn, uid, cfg["device"], max_error=400, screen_w=screen_w, screen_h=screen_h)
            if cfg["reuse"] else None)                # rough ones too: the check judges them again
        # a returning reader on a known screen gets the short check: it moves the earlier
        # result to today's seat, and measures whether that worked
        earlier = json.loads(prev[1]) if prev else None
        if earlier and earlier.get("kind") != "follow":        # made with the nine dots: learn it afresh
            earlier = None
        if earlier:
            earlier = dots.up_to_date(conn, prev[0], earlier)
        theme = screens.theme_for((resolve_text.prefs or {}).get("theme"))   # same background as the page
        tell_home("phase", "dots")
        browser = open_window(url, theme)
        try:
            eyes_done = dots.run(cap, face_mesh, browser, theme, earlier, line_height(resolve_text.prefs),
                                 text_width(resolve_text.prefs), cfg["glasses"], display_info()[0], screen_w,
                                 int(db.get_setting(conn, f"dot_speed_{uid}", dots.USUAL)),
                                 db.get_setting(conn, f"dot_length_{uid}", "full"))
        except BaseException:
            browser.quit(); cap.release()                 # never leave an empty window behind
            raise
        if eyes_done is None:
            print("stopped before reading"); browser.quit(); cap.release(); return
        db.set_setting(conn, f"dot_speed_{uid}", eyes_done["step"])
        db.set_setting(conn, f"dot_length_{uid}", eyes_done["length"])
        mapping, err = eyes_done["mapping"], eyes_done["err"]
        if eyes_done["how"] == "quick check":
            calib_note = f"calibration reused from session {prev[0]} ({prev[3][:10]}), moved to today's seat"

    word_map, off_x, off_y = open_text(browser, url)

    mm_w, mm_h = display_info()
    sid = db.start_session(conn, uid, text_source=text_name, screen_w=screen_w,
                           screen_h=screen_h, self_report=cfg["feeling"],
                           screen_w_mm=mm_w, screen_h_mm=mm_h,
                           device_label=cfg["device"], glasses=cfg["glasses"])
    if calib_note:
        conn.execute("UPDATE sessions SET notes = ? WHERE session_id = ?",
                     (calib_note, sid)); conn.commit()
    if mapping is not None:
        db.save_calibration(conn, sid, mapping, err)
    if eyes_done:
        db.add_event(conn, sid, 0, "eyes", json.dumps({k: eyes_done[k] for k in ("how", "px", "alike", "why", "level")}))
        db.add_event(conn, sid, 0, "eyes_raw", json.dumps(dots.numbers(eyes_done)))
    conn.execute("UPDATE sessions SET scroll_source = ? WHERE session_id = ?",
                 (str(install_scroller(browser))[:60], sid)); conn.commit()
    db.save_words(conn, sid, word_map)

    # one screenshot of the page as this reader saw it (~60 KB, ~0.7 s, once).
    # Layout analysis uses the word boxes; this is for human eyes -- rendering
    # heatmaps over the real page when hunting for where readers bottleneck.
    shots = os.path.join(os.path.dirname(DB_PATH), "screenshots")
    os.makedirs(shots, exist_ok=True)
    shot_path = os.path.join(shots, f"session_{sid}.png")
    try:
        browser.save_screenshot(shot_path)
        db.set_screenshot(conn, sid, shot_path)
    except Exception as e:
        print(f"screenshot failed ({e}); continuing without")
    writer = db.SampleWriter(conn, sid)
    tell_home("phase", "reading")

    word_index = WordIndex(word_map)
    t0 = time.monotonic()          # monotonic: wall clocks jump (NTP), session clocks must not
    n_frames = 0
    scroll_y = 0.0                 # asked every 5th frame: a 2 ms browser round-trip
                                   # per frame buys nothing -- people scroll on a
                                   # scale of seconds, gaze moves on a scale of ms
    profile = None                 # current reading mode, logged on every change
    tts_state = None               # read-along state, logged on every change
    marks_state = None             # marked passages + notes, mirrored to the db
    recall_state = None            # say-it-back answers, as the page reports them
    recall_saved = 0               # how many of them are already in the database
    help_saved = read_saved = parts_saved = 0    # the same: word cards, paragraphs read, parts finished
    typo_state = None              # her text settings, logged when they change
    prefs_state = None             # voice / speed / mode, saved as she changes them
    layout_seen = 0                # page reflow counter: a change means re-map the words
    offer_state = None             # answer to the "shall I read along?" offer
    spoken_state = None            # position of the word the voice is on
    page_href = browser.current_url  # watched so a chapter change remaps the words
    from collections import deque
    COOLDOWN_MS, SETTLE_MS = 30_000, 15_000
    beat = rhythm.Rhythm()           # are the eyes going through the lines? needs no dots, no voice
    beat_at, going = 0.0, None       # when it last looked, and what the page was told
    plain = 0                        # is there running text on the screen, and nothing else going on?
    looks = deque(maxlen=900)        # where on the page the eyes were, the last half minute
    said = deque(maxlen=400)         # (t, x, y, word, paragraph) of every word the voice said
    stopped_at = {}                  # {when the lines stopped: around which words}
    attention = None                 # last level pushed to the page
    att_cand, att_cand_since, last_flip, back_at = None, None, -1e9, -1e9
    away_since = None                # face gone: reader is doing something else
    away_state = False
    word_offset = 0                  # keeps word_index unique across chapters
    tap_started = []
    eyes = follow.Follow()           # are the eyes with the voice? needs no dots
    steady, now_at = calibrate.Steady(), None    # where the eyes are, by the dots
    part_now, part_from = None, 0    # paragraph the voice is on, and where its words start
    strain, faces = struggle.Window(), []        # face numbers per part of ~300 words (struggle.py)
    heavy = struggle.load(conn, uid)             # None until the face has earned its place

    def judge_part():
        """Tell the page, and remember, whether the eyes were with the paragraph just read."""
        nonlocal part_from
        pairs, part_from = eyes.pairs[part_from:], len(eyes.pairs)
        verdict = eyes.paragraphs(pairs).get(part_now)
        if verdict is None or follow.LOST <= verdict < follow.IN_STEP:
            return                       # too short, or too close to call
        away = verdict < follow.LOST
        opening, say = browser.execute_script(
            "return window.setDrift ? window.setDrift(arguments[0], arguments[1], arguments[2]) : ['', '']",
            part_now, away, left_at([w for w in said if w[4] == part_now])[1] if away else 0)
        db.add_event(conn, sid, t_last[0], "part", json.dumps({"opening": opening, "step": verdict, "away": away, "say": say}))
    t_last = [0.0]

    def left_at(heard):
        """[paragraph, word] where the eyes stopped following the voice, give or take a line."""
        return [heard[beat.left(heard)][k] for k in (4, 3)] if heard else [part_now, 0]

    def look_for_lines(t_ms, silent):
        """Once a second: is the reader going through the lines? The page hears only of a change,
        and then stops or starts the clock that decides which parts were really read."""
        nonlocal beat_at, going
        if t_ms - beat_at < 1000:
            return
        beat_at = t_ms
        now = beat.step(t_ms, bool(plain) and not away_state and t_ms - back_at > 5_000, silent)
        if now is going:
            return
        going = now
        if now is False:
            began = beat.stops[-1][0]
            near = [y for t, y in looks if began - 4_000 < t <= began + 1_000]
            say = browser.execute_script("return window.setReading ? window.setReading(false, arguments[0], arguments[1]) : ''",
                                         (t_ms - began) / 1000, float(np.median(near)) if near else None)
            stopped_at.setdefault(began, say)
        else:
            browser.execute_script("window.setReading && window.setReading(arguments[0], arguments[1])",
                                   now, (t_ms - beat.since) / 1000 if now and beat.since else 0)

    def poll_page(t_ms):
        """Read what the page is doing (scroll, mode, voice, marks, prefs, chapter)
        and act on it. Runs every 5th frame with a camera, every tick without one."""
        nonlocal prefs_state, recall_state, page_href, word_offset, word_map, word_index
        nonlocal scroll_y, profile, tts_state, attention, att_cand, att_cand_since, going
        nonlocal last_flip, marks_state, layout_seen, offer_state, spoken_state
        nonlocal recall_saved, typo_state, help_saved, read_saved, part_now, part_from, parts_saved, plain
        t_last[0] = t_ms
        try:
            (sy, prof, tts, marks, href, recall,
             prefs_json, layout_n, offer, spoken, helped, read, tapping, done, plain) = browser.execute_script(
                "return [(window.__mlScrollTop ? window.__mlScrollTop()"
                " : window.scrollY), window.__profile || null,"
                " window.__tts || null, window.__marks || null,"
                " location.href, window.__recall || null,"
                " window.__prefs || null, window.__layout || 0,"
                " window.__offer || null, window.__spoken || null,"
                " window.__help || null, (window.__read || []).slice(arguments[0]),"
                " window.__tapping || 0, (window.__parts || []).slice(arguments[1]),"
                " window.__plain || 0];", read_saved, parts_saved)
            if href != page_href:               # a new chapter counts from zero again
                help_saved = read_saved = parts_saved = 0
                helped, read, done = None, [], []         # picked up whole on the next look
            for item in json.loads(helped or "[]")[help_saved:]:
                words.save_help(conn, sid, uid, item)
                db.add_event(conn, sid, t_ms, "word", f"{item.get('kind')}: {item.get('word')}")
                help_saved += 1
            for pairs in read:                  # one paragraph at a time, once it was really read
                words.save_read(conn, sid, pairs)
                read_saved += 1
            for item in done:                   # a part finished, an answer about it, or a reward
                parts_saved += 1
                what = item.pop("what")
                item["page"] = href.split("/")[-1]
                if what == "stretch":
                    item["face"] = strain.take()
                    if struggle.looks_hard(heavy, item, faces):
                        browser.execute_script("window.looksHard && window.looksHard(arguments[0])", item["n"])
                    faces.append(item["face"])
                if what == "wander":                # had the camera seen anything by then?
                    item["quiet"], item["stopped"] = beat.quiet(t_ms), going is False
                db.add_event(conn, sid, t_ms, what, json.dumps(item))
            if tapping and not tap_started:
                tap_started.append(t_ms)        # gaze from here on is hunting, not reading
                db.add_event(conn, sid, t_ms, "tapping", "")
            if spoken and spoken != spoken_state:
                spoken_state = spoken      # ground truth for where she is looking
                db.add_event(conn, sid, t_ms, "spoken", spoken)
                if cap is not None:
                    v = json.loads(spoken)
                    eyes.voice(t_ms, v["x"] + off_x, v["y"] - float(sy or 0) + off_y, v["par"])
                    said.append((t_ms, v["x"], v["y"], v["word"], v["par"]))
                    if v["par"] != part_now:         # a paragraph is finished: were the eyes there?
                        judge_part()
                        part_now = v["par"]
            if offer and offer != offer_state:
                offer_state = offer
                try:
                    o = json.loads(offer)
                    db.add_event(conn, sid, t_ms, f"ask_{o.get('kind')}", o.get("answer"))
                except Exception:
                    pass
            if prefs_json and prefs_json != prefs_state:
                prefs_state = prefs_json
                try:
                    new = json.loads(prefs_json)
                    if not cfg.get("test"):      # the test layout is not their choice
                        db.save_prefs(conn, uid, new)
                    if new.get("typo") != typo_state:
                        typo_state = new.get("typo")     # so layouts can be compared later
                        db.add_event(conn, sid, t_ms, "typo", json.dumps(typo_state))
                except Exception:
                    pass
            if recall != recall_state:
                recall_state = recall
                # The page sends its whole list each time, so save only what is new
                # (saving all of it stored answer 1 again with every later answer).
                items = json.loads(recall or "[]")
                if len(items) < recall_saved:
                    recall_saved = 0                     # new chapter, new list
                for item in items[recall_saved:]:
                    rating = item.get("rating")
                    db.add_check(conn, sid, "recall",
                                 f"section {item.get('at')}: {item.get('opening', '')}",
                                 item.get("text") or f"said aloud: {rating}",
                                 correct={"got it": 1, "lost it": 0}.get(rating))
                recall_saved = len(items)
            if layout_n != layout_seen and href == page_href:
                # mode switch, panel opened, text resized: the page reflowed and
                # every word moved. Re-measure now, or every gaze from here on
                # lands on the wrong word.
                layout_seen = layout_n
                word_map = read_word_map(browser)
                word_index = WordIndex(word_map)
                db.save_words(conn, sid, word_map, offset=word_offset)
                db.add_event(conn, sid, t_ms, "layout", str(layout_n))
            if href != page_href:
                # reader moved to the next chapter: the old word
                # map describes a page that is no longer on screen.
                page_href = href
                part_now, part_from = None, len(eyes.pairs)
                beat.rest(t_ms); looks.clear(); said.clear()
                going = None
                layout_seen = 0
                new_map = read_word_map(browser)   # re-installs the scroller
                word_offset += len(word_map)
                word_map = new_map
                word_index = WordIndex(word_map)
                db.save_words(conn, sid, word_map, offset=word_offset)
                db.add_event(conn, sid, t_ms, "page", href.split("/")[-1])
                print(f"  -> chapter change: {len(word_map)} words remapped")
            if sy is not None:          # None while the page is mid-load
                scroll_y = float(sy)
            if prof != profile:         # reader switched mode: that's data
                profile = prof
                db.add_event(conn, sid, t_ms, "profile", prof)
            if tts != tts_state:        # read-along toggled / speed changed
                tts_state = tts
                db.add_event(conn, sid, t_ms, "tts", tts)
            # ATTENTION. With the voice on: are the eyes moving with it (follow.py)? In silence: are
            # they going through the lines (rhythm.py)? Neither needs the dots. The rule before this one
            # asked whether the eyes were "on a word" more or less often than usual, and in one
            # real reading it called a screen full of code a lack of attention.
            # A reader who has just looked away gets a moment to find the place again.
            voice_on = bool(json.loads(tts_state or "{}").get("on"))
            if cap is not None:
                look_for_lines(t_ms, not voice_on)
            want, why, hold, place = None, "", 6_000, None
            if not away_state and t_ms - back_at > SETTLE_MS and t_ms - last_flip > COOLDOWN_MS:
                if voice_on:
                    step = eyes.in_step(t_ms)
                    if step is not None:                 # the window is already 20 s long
                        want = "low" if step < follow.LOST else "ok" if step >= follow.IN_STEP else attention
                        why = f"in step {step:.2f}"
                elif going is not None:                  # the evidence is already about ten seconds long
                    want, why, hold = "ok" if going else "low", "lines", 0
            if why:
                if want != att_cand:
                    att_cand, att_cand_since = want, t_ms
                elif want != attention and t_ms - (att_cand_since or t_ms) > hold:
                    attention = want
                    last_flip = t_ms
                    if voice_on and want == "low" and part_now is not None:      # perhaps already in the paragraph before
                        place = left_at([w for w in said if w[0] > t_ms - 60_000])
                    browser.execute_script(
                        "window.setAttention && window.setAttention(arguments[0], arguments[1]);",
                        attention, place)
                    db.add_event(conn, sid, t_ms, "attention", f"{attention} ({why})")
            if marks != marks_state:    # reader marked/annotated a passage
                marks_state = marks
                db.add_event(conn, sid, t_ms, "mark", marks)
                try:
                    db.save_notes(conn, sid, json.loads(marks or "[]"))
                except Exception:
                    pass
        except Exception:
            pass                        # browser busy/navigating: keep last value

    def pressed_finish():
        try:
            return bool(browser.execute_script("return !!window.__finish"))
        except Exception:
            return False                    # busy or changing chapter: ask again next time

    print("reading -- press Finish on the page, or close its window, when you are done")
    try:
        while True:
            if cap is None:
                # reading-only: no frames, just keep the page's state flowing to
                # the database until she closes the browser
                time.sleep(0.25)
                t_ms = (time.monotonic() - t0) * 1000
                n_frames += 1
                try:
                    browser.current_url            # raises once the window is closed
                except Exception:
                    break
                poll_page(t_ms)                    # first, so a last answer is not lost
                if pressed_finish():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = (time.monotonic() - t0) * 1000
            n_frames += 1
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if res.multi_face_landmarks:
                f = features.extract(res.multi_face_landmarks[0].landmark, frame.shape)
                if away_state:
                    away_state = False
                    try:
                        browser.execute_script(
                            "window.setPresence && window.setPresence('back');")
                    except Exception:
                        pass
                    db.add_event(conn, sid, t_ms, "presence", f"back after {(t_ms-(away_since or t_ms))/1000:.1f}s")
                    back_at = t_ms           # give them a moment to find their place
                away_since = None
                strain.add({**f, "t": t_ms})
                gaze_x = gaze_y = wi = None
                if f["norm_x"] is not None:
                    if f["ear"] is not None:
                        seen = calibrate.look(mapping, f) if mapping else None
                        if eyes.eye(t_ms, f["norm_x"], f["norm_y"], f["ear"], seen) and seen is not None:
                            now_at = steady(t_ms, seen)       # through a blink, the last place counts
                        beat.eye(t_ms, f["norm_x"], f["ear"])
                    if n_frames % 5 == 1:
                        poll_page(t_ms)
                        eyes.step(t_ms)
                    # the dots, unless the voice has since proved the better guide
                    gaze = eyes.gaze(f["norm_x"], f["norm_y"], now_at)
                    if gaze is not None:
                        gaze_x, gaze_y = gaze
                        wi = word_index.at(gaze_x, gaze_y, scroll_y, off_x, off_y)
                    if wi is not None:
                        wi += word_offset
                    if gaze is not None:
                        looks.append((t_ms, gaze_y - off_y + scroll_y))
                writer.add(t_ms, 1, f["norm_x"], f["norm_y"], gaze_x, gaze_y,
                           f["eye_span"], f["frown"], f["ear"],
                           scroll_y if f["norm_x"] is not None else None, wi,
                           [f[k] for k in db.EYE_COLS])
            else:
                writer.add(t_ms, 0)
                # No face: the reader is looking away -- at paper, at a keyboard,
                # at another screen. That is ABSENCE, not distraction, and the
                # page must not "help" by dimming text at someone who is
                # deliberately taking notes. Sustained absence pauses the voice
                # and freezes the attention estimate instead.
                if away_since is None:
                    away_since = t_ms
                elif not away_state and t_ms - away_since > 2500:
                    away_state = True
                    try:
                        browser.execute_script(
                            "window.setPresence && window.setPresence('away');")
                    except Exception:
                        pass
                    db.add_event(conn, sid, t_ms, "presence", "away")

            if not FROM_HOME:                      # your own face beside the text is a distraction;
                cv2.imshow("recording (q to stop)", frame)      # the check before reading is enough
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if n_frames % 30 == 0:
                try:
                    browser.current_url            # she closed the browser: we are done
                except Exception:
                    break
                if pressed_finish():
                    poll_page(t_ms)
                    break
    finally:
        tell_home("phase", "saving")
        # runs on q, on Ctrl-C, and on any bug: the session is ALWAYS closed out
        # and every resource released. Previously only the flush was protected,
        # so Ctrl-C left the session unsummarised and Chrome/camera running.
        writer.flush()
        fps = n_frames / max(time.monotonic() - t0, 1e-9)
        db.end_session(conn, sid, camera_fps=fps)
        followed = None
        if eyes.pairs:
            try:
                judge_part()                       # the paragraph the voice stopped in
            except Exception:
                pass                               # the window is already closed
            followed = follow.save(conn, sid, eyes, t_last[0])
            if followed is not None:
                print(f"your eyes were with the voice {followed:.0%} of the time")
        beat.rest(t_last[0])
        for a, b in beat.stops:
            db.add_event(conn, sid, a, "stop", json.dumps({"s": round((b - a) / 1000, 1), "say": stopped_at.get(a, "")}))
        rhythm.save(conn, sid, beat, t_last[0])
        flags = db.flag_data_quality(conn, sid)
        if flags:
            print(f"WARNING: this session is flagged {flags} -- its word-level data "
                  f"will not be used to personalise your pages")
        for release in (browser.quit, (cap.release if cap is not None else (lambda: None)),
                        cv2.destroyAllWindows):
            try:
                release()
            except Exception:
                pass

    # ground truth, while the reading is fresh
    difficulty = None if FROM_HOME else ask("After reading", "How hard was that, 1 (easy) to 5 (very hard)?")
    if difficulty:
        db.add_check(conn, sid, "self_report", "difficulty 1-5", difficulty,
                     word_start=0, word_end=max(len(word_map) - 1, 0))

    # offer to keep the notes as a file, so the reading outlives the app
    n_notes = conn.execute("SELECT COUNT(*) FROM notes WHERE session_id = ?",
                           (sid,)).fetchone()[0]
    if n_notes and not FROM_HOME:
        want = ask("Your notes", f"You marked {n_notes} passage(s).\n\n"
                   "Save them as a file you can keep? (y/n)")
        if (want or "").strip().lower().startswith("y"):
            from recorder import export_notes, notes_pdf
            path = export_notes.export_session(conn, sid)
            print(f"notes saved: {path}")
            try:
                pdf = notes_pdf.export_pdf(conn, sid)
                if pdf:
                    print(f"study sheet: {pdf}")
            except Exception as e:
                print(f"(could not build the PDF study sheet: {e})")
        else:
            print("notes kept in the database only "
                  "(python3 recorder/export_notes.py to save them later)")

    # re-fit the reader's difficulty model with this session included, so the
    # NEXT page they open is tuned a little more to them
    try:
        from recorder import personalize
        m = personalize.fit(uid, DB_PATH, verbose=False)
        if m:
            print(f"personal model updated: {m['weight_you']:.0%} you ({m['taps']} tapped words)")
    except Exception as e:
        print(f"(could not update personal model: {e})")

    try:
        s = struggle.check(conn, uid)
        if s["rated"]:
            print(f"parts you rated: {s['rated']}; "
                  + ("your face now helps to spot hard parts" if s["ready"] else "your face is recorded, but not used yet"))
    except Exception as e:
        print(f"(could not check the struggle model: {e})")

    try:
        from recorder import progress
        prof_path = progress.build(uid, look_back=0)     # older readings wait for the app: "saved" should not
        if prof_path:
            print(f"your reading profile updated: {prof_path}")
    except Exception as e:
        print(f"(could not update the profile page: {e})")

    print(f"\nsession {sid} saved ({n_frames} frames at {fps:.0f} fps)")
    seconds = (conn.execute("SELECT duration_s FROM session_summary WHERE session_id = ?", (sid,)).fetchone()
               or [None])[0] or n_frames / max(fps, 1e-9)
    tell_home("saved", json.dumps({
        "sid": sid, "seconds": round(seconds), "notes": n_notes, "test": bool(cfg.get("test")),
        # good: exact enough to measure the reader's pace
        "tracking": None if cap is None else "good" if eyes_done["level"] == "good" and not flags else "poor",
        "eyes": eyes_done and {"off": eyes_done["px"] and dots.in_words(eyes_done["px"], line_height(resolve_text.prefs)),
                               "level": eyes_done["level"], "why": eyes_done["why"]},
        "followed": followed,
        "parked": [t for t in (json.loads(v).get("thought") for v, in conn.execute(
            "SELECT value FROM events WHERE session_id = ? AND kind = 'wander' ORDER BY t_ms", (sid,))) if t]}))
    print("history for this user:")
    for row in db.user_progress(conn, uid):
        # a session that captured no frames has NULL summary stats; formatting
        # None with :.0f raises, which used to crash the run AFTER the data was
        # already safely saved -- the worst kind of cosmetic bug.
        dur = f"{row[4]:.0f}s" if row[4] is not None else "  -  "
        face = f"{row[5]:.0%}" if row[5] is not None else " - "
        print(f"  session {row[0]}  {row[1]}  feel={row[2]}  {dur}  "
              f"face {face}  {row[6] or 0} words  median dwell {row[7] or 0:.0f} ms")


if __name__ == "__main__":
    main()
