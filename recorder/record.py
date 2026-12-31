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
from recorder import db, features, calibrate, follow, screens, struggle, words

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
def run_calibration(cap, face_mesh, screen_w, screen_h, theme="light"):
    """Fullscreen dots; hold your gaze on each, press SPACE, we sample 15 frames.
    Returns (mapping, mean_error_px) or (None, None) if aborted."""
    pts = calibrate.grid_points(screen_w, screen_h)
    norm_obs, screen_obs, dot_jitter = [], [], []
    win = "calibration"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    for i, (px, py) in enumerate(pts, 1):
        # wait for SPACE while showing the dot
        page = screens.dot_page(screen_w, screen_h, (px, py), i, len(pts), theme)
        while True:
            pulse = (math.sin(time.monotonic() * 3) + 1) / 2
            cv2.imshow(win, screens.draw_dot(page, (px, py), theme, pulse=pulse))
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                cv2.destroyWindow(win); return None, None
            if k == 32:
                break
        # sample frames, then keep the MEDIAN of blink-free ones.
        # A blink is a TRANSIENT dip in eye openness. It cannot be an absolute
        # cutoff: session 2 proved that looking at the bottom of the screen
        # lowers the lids legitimately (mean EAR 0.24 down there vs 0.28 up
        # top), so a fixed 0.22 threshold rejected the bottom dots entirely and
        # the fit extrapolated -- 398 px error. Instead: compare each frame to
        # the MEDIAN EAR AT THIS DOT. Sustained low (gazing down) keeps a low
        # median and passes; a blink dips far below whatever the median is.
        raw = []
        for n in range(25):
            cv2.imshow(win, screens.draw_dot(page, (px, py), theme, filled=(n + 1) / 25))
            cv2.waitKey(1)                   # also swallows extra taps on Space
            ok, frame = cap.read()
            if not ok:
                continue
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                f = features.extract(res.multi_face_landmarks[0].landmark, frame.shape)
                if f["norm_x"] is not None and f["ear"] is not None:
                    raw.append((f["norm_x"], f["norm_y"], f["ear"]))
        if len(raw) < 5:
            print(f"  dot ({px},{py}): face lost, skipping")
            continue
        med_ear = float(np.median([r[2] for r in raw]))
        samples = [(nx, ny) for nx, ny, ear in raw
                   if ear > 0.7 * med_ear and -0.5 <= ny <= 1.5]
        if len(samples) < 5:
            print(f"  dot ({px},{py}): too few stable frames, skipping")
            continue
        norm_obs.append(np.median(samples, axis=0))
        screen_obs.append((px, py))
        dot_jitter.append(np.std(samples, axis=0))   # how steady the iris read is here

    cv2.destroyWindow(win)
    if len(norm_obs) < 6:
        return None, None
    mapping, err = calibrate.fit(norm_obs, screen_obs)
    run_calibration.seating = report_resolution(norm_obs, dot_jitter, screen_h)
    return mapping, err


def try_again(err, screen_w, screen_h, theme):
    """Shaky dots: offer another go in the same window. True = do them again."""
    win = "calibration"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    page = screens.message_page(screen_w, screen_h, "That wasn\u2019t steady enough",
                                "You can also carry on: if you use Read along, the app learns from the voice instead.",
                                "Space  try again          Return  carry on anyway", theme)
    while True:
        cv2.imshow(win, page)
        k = cv2.waitKey(30) & 0xFF
        if k in (32, 13, 10, 27):
            cv2.destroyWindow(win)
            return k == 32


def report_resolution(norm_obs, dot_jitter, screen_h, line_px=35.0):
    """Say, before she starts reading, how finely this seating can be read.

    Calibration error alone does not answer the question she actually has --
    "can it tell which line I am on?" -- for two reasons. It is training error
    on the same nine dots the mapping was fitted to, so it flatters itself by
    roughly 2.3x. And it measures the mapping, not the signal: a perfect mapping
    of a noisy iris read is still noisy.

    What decides line-level tracking is one ratio: how much the iris wobbles
    between frames, against how far the iris travels per line of text. Across
    this reader's own sessions that ratio ranged 15x with identical code -- so
    it is worth knowing which kind of session this is BEFORE reading, not after.
    """
    if not dot_jitter:
        return None
    norm = np.array(norm_obs, float)
    jitter_y = float(np.median([j[1] for j in dot_jitter]))
    travel_y = float(norm[:, 1].max() - norm[:, 1].min())
    if travel_y <= 1e-6:
        print("  seating check: the iris barely moved between dots -- recalibrate")
        return None
    px_per_unit = screen_h / travel_y                  # how the mapping must stretch
    err_px = jitter_y * px_per_unit                    # per-frame noise in screen px
    lines = err_px / line_px
    print(f"  seating check: iris travels {travel_y:.3f} across the screen, "
          f"wobbles {jitter_y:.4f} per frame")
    print(f"  -> about {err_px:.0f} px of vertical noise per frame "
          f"({lines:.1f} lines of text)")
    if lines <= 1.0:
        print("  -> good enough to follow individual lines")
    elif lines <= 2.5:
        print("  -> good for paragraphs; lines will be roughly right")
        print("     to sharpen it: more light on your face, and sit a little closer")
    else:
        print("  -> this session can tell paragraphs apart, not lines")
        print("     biggest wins: a brighter, even light in front of you; sit closer;")
        print("     keep your head still at the dots so the nine points spread wide")
    return {"jitter_y": jitter_y, "travel_y": travel_y, "err_px": err_px, "lines": lines}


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


def fetch_article_text(url):
    """Pull the readable text out of a web page: headings, paragraphs, list
    items -- skipping script/style/nav chrome. Deliberately simple (stdlib
    HTMLParser); good for article-like pages, not web apps."""
    import urllib.request
    from html.parser import HTMLParser

    class Grab(HTMLParser):
        KEEP = {"p", "h1", "h2", "h3", "li"}
        CODE = {"pre"}                      # code and console output: keep verbatim
        SKIP = {"script", "style", "nav", "footer", "header", "aside"}
        EMPH = {"strong": "**", "b": "**", "em": "*", "i": "*", "code": "`"}
        LEVEL = {"h1": "# ", "h2": "## ", "h3": "### "}

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.blocks, self.buf, self.keeping, self.skipping = [], [], 0, 0

        def handle_starttag(self, tag, attrs):
            if tag == "img" and not self.skipping:
                # figures are blocks of their own, not text inside a paragraph
                src = dict(attrs).get("src", "")
                alt = dict(attrs).get("alt", "figure")
                if src:
                    self.blocks.append(f"![{alt}]({src})")
                return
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
                if len(text.split()) >= 3 or getattr(self, "level", ""):
                    self.blocks.append(getattr(self, "level", "") + text)
                self.buf = []
                self.level = ""

        def handle_data(self, data):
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
                  const inner = markup(n).trim();
                  if (!inner) continue;
                  const t = n.tagName;
                  if (t === 'STRONG' || t === 'B') out += ' **' + inner + '** ';
                  else if (t === 'EM' || t === 'I') out += ' *' + inner + '* ';
                  else if (t === 'CODE') out += ' `' + inner + '` ';
                  else out += markup(n);
                }
              }
              return out;
            }
            const blocks = [...document.querySelectorAll('p, h1, h2, h3, li, pre, img')]
              .filter(el => !el.closest('nav, footer, aside, header'))
              .filter(el => !(el.tagName !== 'PRE' && el.closest('pre')))
              .map(el => {
                if (el.tagName === 'IMG')            // plots, diagrams, figures
                  return '![' + (el.alt || 'figure').replace(/[\\[\\]]/g, '') + '](' + el.src + ')';
                if (el.tagName === 'PRE')
                  return '```\\n' + el.innerText.replace(/\\s+$/, '') + '\\n```';
                const txt = markup(el).replace(/\\s+/g, ' ').trim();
                const level = {H1: '# ', H2: '## ', H3: '### '}[el.tagName] || '';
                return level + txt;
              })
              .filter(t => t.startsWith('```') || t.startsWith('#') || t.startsWith('![')
                           || t.split(' ').length >= 3);
            const n = document.querySelector('link[rel=next], a.navigation-next, a[rel=next]');
            return [blocks, n ? n.href : null];
        """)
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
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    got = [0]

    def grab(m):
        alt, src = m.group(1), urllib.parse.urljoin(base_url, m.group(2))
        if src.startswith("data:"):
            return m.group(0)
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
        got[0] += 1
        return f"![{alt}](img/{name})"

    out = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", grab, text)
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
def open_text(url):
    """Open the page in Chrome and map its words.

    Selenium's own driver manager resolves chromedriver from a local cache, so
    there is no network round-trip on every launch (webdriver_manager cost
    ~1.3 s per start and failed offline). And instead of a fixed 3 s sleep we
    wait until the page is actually ready -- usually well under a second."""
    from selenium import webdriver

    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    if ".adaptive.html" in url:              # our own page: a plain window, nothing but the text
        options.add_argument("--app=" + url)
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
    try:
        driver = webdriver.Chrome(options=options)
    except Exception:
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager
        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    is_ours = ".adaptive.html" in url
    if is_ours:                          # a plain window opens small: use the whole screen
        try:
            driver.set_window_rect(0, 0, *pyautogui.size())
        except Exception:
            pass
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
    return driver, word_map, rect["x"], rect["y"] + header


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
RECORDER_VERSION = "v31: questions and rewards by choice, learns which parts are hard work"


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
              f"your own reading ({resolve_text.model['n_words']:,} words)")
    else:
        print("word difficulty: general model (not personalised yet)")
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
        cap = face_mesh = mapping = err = None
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
        prev = (db.last_calibration(conn, uid, cfg["device"], screen_w=screen_w, screen_h=screen_h)
            if cfg["reuse"] else None)
        if prev:
            # returning reader on a known screen: skip the dots. The trade is drift
            # (today's seating differs from that day's), so the reuse is on record.
            mapping, err = json.loads(prev[1]), prev[2]
            calib_note = f"calibration reused from session {prev[0]} ({prev[3][:10]})"
            print(f"reusing calibration from session {prev[0]}: {err:.0f} px on {cfg['device']}")
        else:
            while True:
                print("calibrating...")
                theme = screens.theme_for((resolve_text.prefs or {}).get("theme"))   # same background as the page
                tell_home("phase", "dots")
                mapping, err = run_calibration(cap, face_mesh, screen_w, screen_h, theme)
                if mapping is None:
                    print("calibration aborted"); cap.release(); return
                verdict = ("word-level ok" if err < 40 else
                           "line-level only" if err < 120 else "poor")
                print(f"calibration error: {err:.0f} px ({verdict})")
                if err < 120:
                    break
                if not try_again(err, screen_w, screen_h, theme):
                    break

    browser, word_map, off_x, off_y = open_text(url)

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
        # what the seating check predicted, kept so it can be compared with the
        # noise this session actually shows -- that comparison has not been done yet
        if getattr(run_calibration, "seating", None):
            db.add_event(conn, sid, 0, "seating", json.dumps(run_calibration.seating))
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
    # (t_ms, hit) pairs evicted BY TIME, not by count. Counting frames made the
    # windows stretch with the camera's frame rate and with how often the reader
    # looked away -- on the note-taking session the "10 s" window really spanned
    # 13-63 s, exactly when the rule mattered most.
    on_text = deque()                # last 10 s of frames where a face was visible
    on_text_base = deque()           # last 100 s: this reader's normal, this session
    WIN_MS, BASE_MS = 10_000, 100_000
    HOLD_MS, COOLDOWN_MS, SETTLE_MS = 12_000, 30_000, 15_000
    attention = None                 # last level pushed to the page
    att_cand, att_cand_since, last_flip, back_at = None, None, -1e9, -1e9
    away_since = None                # face gone: reader is doing something else
    away_state = False
    word_offset = 0                  # keeps word_index unique across chapters
    tap_started = []
    eyes = follow.Follow()           # are the eyes with the voice? needs no dots
    part_now, part_from = None, 0    # paragraph the voice is on, and where its words start
    strain, faces = struggle.Window(), []        # face numbers per part of ~300 words (struggle.py)
    heavy = struggle.load(conn, uid)             # None until the face has earned its place

    def judge_part():
        """Tell the page, and remember, whether the eyes were with the paragraph just read."""
        nonlocal part_from
        said, part_from = eyes.pairs[part_from:], len(eyes.pairs)
        verdict = eyes.paragraphs(said).get(part_now)
        if verdict is None or follow.LOST <= verdict < follow.IN_STEP:
            return                       # too short, or too close to call
        away = verdict < follow.LOST
        opening = browser.execute_script("return window.setDrift ? window.setDrift(arguments[0], arguments[1]) : ''",
                                         part_now, away)
        db.add_event(conn, sid, t_last[0], "part", json.dumps({"opening": opening, "step": verdict, "away": away}))
    t_last = [0.0]

    def poll_page(t_ms):
        """Read what the page is doing (scroll, mode, voice, marks, prefs, chapter)
        and act on it. Runs every 5th frame with a camera, every tick without one."""
        nonlocal prefs_state, recall_state, page_href, word_offset, word_map, word_index
        nonlocal scroll_y, profile, tts_state, attention, att_cand, att_cand_since
        nonlocal last_flip, marks_state, layout_seen, offer_state, spoken_state
        nonlocal recall_saved, typo_state, help_saved, read_saved, part_now, part_from, parts_saved
        t_last[0] = t_ms
        try:
            (sy, prof, tts, marks, href, recall,
             prefs_json, layout_n, offer, spoken, helped, read, tapping, done) = browser.execute_script(
                "return [(window.__mlScrollTop ? window.__mlScrollTop()"
                " : window.scrollY), window.__profile || null,"
                " window.__tts || null, window.__marks || null,"
                " location.href, window.__recall || null,"
                " window.__prefs || null, window.__layout || 0,"
                " window.__offer || null, window.__spoken || null,"
                " window.__help || null, (window.__read || []).slice(arguments[0]),"
                " window.__tapping || 0, (window.__parts || []).slice(arguments[1])];", read_saved, parts_saved)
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
            # ATTENTION, measured RELATIVE to this reader's own
            # baseline. An absolute threshold is wrong here: replaying
            # the recorded sessions, on-text rate is only ~35% even
            # while reading normally (words are small, webcam gaze is
            # coarse), so any fixed cutoff flagged 83-100% of every
            # session as distracted. Comparing the last ~10 s to the
            # last ~100 s of the SAME session flags 2-15% instead --
            # drops relative to how this person reads today.
            span = (on_text[-1][0] - on_text[0][0]) if len(on_text) > 1 else 0
            base_span = ((on_text_base[-1][0] - on_text_base[0][0])
                         if len(on_text_base) > 1 else 0)
            # Only judge attention when the reader is present, the
            # windows are actually full, they have had a moment to
            # settle after looking away, and we have not just
            # changed state. Then require the new reading to PERSIST
            # for HOLD_MS before acting: a 12 s sustained drop is a
            # drifting reader, a 3 s one is a glance at the clock.
            # Tuned by replaying her real sessions: this took the
            # note-taking session from 51 state changes / 27.6% of the
            # session dimmed to 9 changes / 13.5%.
            # With the voice on there is a better question, one that needs no dots:
            # are the eyes moving with it (follow.py)? The old rule is for silent reading.
            voice_on = json.loads(tts_state or "{}").get("on")
            want, why, hold = None, "", HOLD_MS
            if not away_state and t_ms - back_at > SETTLE_MS and t_ms - last_flip > COOLDOWN_MS:
                if voice_on:
                    step = eyes.in_step(t_ms)
                    if step is not None:
                        want = "low" if step < follow.LOST else "ok" if step >= follow.IN_STEP else attention
                        why, hold = f"in step {step:.2f}", 6_000          # the window is already 20 s long
                elif span > 8_000 and base_span > 60_000 and len(on_text) >= 60:
                    base = sum(h for _, h in on_text_base) / len(on_text_base)
                    cur = sum(h for _, h in on_text) / len(on_text)
                    if base > 0.02:
                        want = ("low" if cur < 0.55 * base else
                                "ok" if cur > 0.80 * base else attention)
                        why = f"now {cur:.2f} vs base {base:.2f}"
            if why:
                if want != att_cand:
                    att_cand, att_cand_since = want, t_ms
                elif want != attention and t_ms - (att_cand_since or t_ms) > hold:
                    attention = want
                    last_flip = t_ms
                    browser.execute_script(
                        "window.setAttention && window.setAttention(arguments[0]);",
                        attention)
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
                    on_text.clear()          # the last 10 s were spent writing, not reading
                    back_at = t_ms           # and give them a moment to find their place
                away_since = None
                strain.add({**f, "t": t_ms})
                gaze_x = gaze_y = wi = None
                if f["norm_x"] is not None:
                    if f["ear"] is not None:
                        eyes.eye(t_ms, f["norm_x"], f["norm_y"], f["ear"])
                    if n_frames % 5 == 1:
                        poll_page(t_ms)
                        eyes.step(t_ms, lambda a, b: calibrate.apply(mapping, a, b)[0])
                    # the dots, unless the voice has since proved the better guide
                    gaze_x, gaze_y = eyes.gaze(f["norm_x"], f["norm_y"],
                                               calibrate.apply(mapping, f["norm_x"], f["norm_y"])[0])
                    wi = word_index.at(gaze_x, gaze_y, scroll_y, off_x, off_y)
                    if wi is not None:
                        wi += word_offset
                    hit = 1 if wi is not None else 0
                    on_text.append((t_ms, hit)); on_text_base.append((t_ms, hit))
                    while on_text and t_ms - on_text[0][0] > WIN_MS: on_text.popleft()
                    while on_text_base and t_ms - on_text_base[0][0] > BASE_MS: on_text_base.popleft()
                writer.add(t_ms, 1, f["norm_x"], f["norm_y"], gaze_x, gaze_y,
                           f["eye_span"], f["frown"], f["ear"],
                           scroll_y if f["norm_x"] is not None else None, wi)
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
            print(f"personal model updated: {m['weight_you']:.0%} you "
                  f"({m['n_words']:,} words, {m['sessions']} sessions)")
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
        prof_path = progress.build(uid)
        if prof_path:
            print(f"your reading profile updated: {prof_path}")
    except Exception as e:
        print(f"(could not update the profile page: {e})")

    print(f"\nsession {sid} saved ({n_frames} frames at {fps:.0f} fps)")
    seconds = (conn.execute("SELECT duration_s FROM session_summary WHERE session_id = ?", (sid,)).fetchone()
               or [None])[0] or n_frames / max(fps, 1e-9)
    tell_home("saved", json.dumps({
        "sid": sid, "seconds": round(seconds), "notes": n_notes, "test": bool(cfg.get("test")),
        # the same rule personalize.py uses to decide what it may learn from
        "tracking": None if mapping is None else "good" if err < 150 and not flags else "poor",
        "followed": followed}))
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
