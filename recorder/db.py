"""
Storage for reading sessions.

Design rules this file follows:
  1. RAW IS SACRED. Samples go in exactly as measured. Anything computed
     (z-scores, struggle labels, "was this hard") is derived later, in analysis,
     where you can fix a bug and recompute. You cannot re-record a session.
  2. One row per camera frame, batched. Committing per frame would stall the
     capture loop and you would silently drop frames.
  3. Every session stores the conditions it was recorded under -- screen size,
     calibration, self-reported tiredness. Your whole "vs themselves" idea needs
     to know which day it was.
"""
import json
import sqlite3
from datetime import datetime, timezone

SCHEMA_VERSION = 9

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name TEXT NOT NULL UNIQUE,          -- what you click on
    created_at   TEXT NOT NULL,
    notes        TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(user_id),
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    text_source  TEXT,                          -- url or title of what they read
    screen_w     INTEGER,
    screen_h     INTEGER,
    screen_w_mm  REAL,                          -- physical size: 15" laptop vs 27" monitor
    screen_h_mm  REAL,                          --   (same pixels can be very different text sizes)
    device_label TEXT,                          -- 'macbook-air-13' / 'office-monitor' / later: 'phone'
    glasses      INTEGER,                       -- 1/0: lenses reflect and refract; the model should know
    scroll_source TEXT,                         -- which element actually scrolled
    data_quality TEXT,                          -- '' = usable; else why not (e.g. scroll_frozen)
    screenshot_path TEXT,                       -- one full-page capture of what was read
    camera_fps   REAL,
    calibration  TEXT,                          -- JSON: the fitted gaze mapping
    calib_error  REAL,                          -- mean px error at calibration points
    self_report  TEXT,                          -- "tired" / "rested" / free text
    notes        TEXT
);

-- one row per camera frame
CREATE TABLE IF NOT EXISTS samples (
    session_id    INTEGER NOT NULL REFERENCES sessions(session_id),
    t_ms          REAL NOT NULL,                -- ms since session start (monotonic)
    face_detected INTEGER NOT NULL,
    norm_x        REAL,                         -- raw iris position in the eye, 0..1
    norm_y        REAL,
    gaze_x        REAL,                         -- calibrated screen pixels
    gaze_y        REAL,
    eye_span      REAL,                         -- lean-in proxy (px between eye corners)
    frown         REAL,                         -- brow-to-eye distance / eye_span
    ear           REAL,                         -- eye aspect ratio (low = blink)
    scroll_y      REAL,
    word_index    INTEGER                       -- which word was under the gaze
);
CREATE INDEX IF NOT EXISTS idx_samples ON samples(session_id, t_ms);

-- where each word sat on screen during THIS session (layout changes per window size)
CREATE TABLE IF NOT EXISTS words (
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    word_index INTEGER NOT NULL,
    word       TEXT NOT NULL,
    left       REAL, top REAL, right REAL, bottom REAL,
    PRIMARY KEY (session_id, word_index)
);

-- things that happen during a session (reading-mode switches, future: layout
-- experiments). value at time t, queryable next to the samples timeline.
CREATE TABLE IF NOT EXISTS events (
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    t_ms       REAL NOT NULL,
    kind       TEXT NOT NULL,
    value      TEXT
);

-- GROUND TRUTH. Without this you are predicting eye movement, not comprehension.
CREATE TABLE IF NOT EXISTS checks (
    check_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(session_id),
    asked_at    TEXT NOT NULL,
    word_start  INTEGER,                        -- which passage it refers to
    word_end    INTEGER,
    kind        TEXT,                           -- 'self_report' | 'question'
    prompt      TEXT,
    answer      TEXT,
    correct     INTEGER                         -- 1/0, NULL for self-reports
);

-- written once at session end, so progress queries stay fast
CREATE TABLE IF NOT EXISTS session_summary (
    session_id     INTEGER PRIMARY KEY REFERENCES sessions(session_id),
    n_samples      INTEGER,
    duration_s     REAL,
    face_rate      REAL,                        -- fraction of frames with a face
    mean_eye_span  REAL,
    mean_frown     REAL,
    words_visited  INTEGER,
    median_dwell_ms REAL
);

-- passages the reader marked while reading, with any note they wrote.
-- word_index ties a note to the exact word, so it can be shown again next time
-- the same text is opened, and analysed against gaze (did marking follow a
-- re-read? a long dwell?).
CREATE TABLE IF NOT EXISTS notes (
    note_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    word_index INTEGER,
    quote      TEXT,
    note       TEXT,
    tag        TEXT,                            -- question / definition / important / todo
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_notes ON notes(session_id, word_index);

-- one row per different word per session: was it read past, and did it need help?
-- Exact, because it comes from taps and not from the eye tracker (see words.py).
CREATE TABLE IF NOT EXISTS word_log (
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    word       TEXT NOT NULL,
    base       TEXT NOT NULL,                   -- dictionary form: consolidates -> consolidate
    seen       INTEGER NOT NULL DEFAULT 0,
    helped     INTEGER NOT NULL DEFAULT 0,
    helped_at  TEXT,
    PRIMARY KEY (session_id, word)
);
CREATE INDEX IF NOT EXISTS idx_word_base ON word_log(base);

-- what a reader decided about a word: their own meaning for it, or "I know this one"
CREATE TABLE IF NOT EXISTS word_memory (
    user_id  INTEGER NOT NULL REFERENCES users(user_id),
    base     TEXT NOT NULL,
    meaning  TEXT,
    known_at TEXT,
    PRIMARY KEY (user_id, base)
);

-- small app preferences (last camera index, ...): survive across sessions
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
"""


def connect(path="recorder/reading.db"):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")     # capture loop never blocks on a reader
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
        conn.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
    # additive migration: bring v1 databases up to the current column set
    have = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    for col, typ in [("screen_w_mm", "REAL"), ("screen_h_mm", "REAL"),
                     ("device_label", "TEXT"), ("screenshot_path", "TEXT"),
                     ("glasses", "INTEGER"), ("scroll_source", "TEXT"),
                     ("data_quality", "TEXT")]:
        if col not in have:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} {typ}")
    have = {r[1] for r in conn.execute("PRAGMA table_info(samples)")}
    for col in EYE_COLS:
        if col not in have:
            conn.execute(f"ALTER TABLE samples ADD COLUMN {col} REAL")
    note_cols = {r[1] for r in conn.execute("PRAGMA table_info(notes)")}
    if note_cols and "tag" not in note_cols:
        conn.execute("ALTER TABLE notes ADD COLUMN tag TEXT")
    conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))
    conn.commit()
    return conn


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------- users
def list_users(conn):
    """[(user_id, display_name, n_sessions), ...] -- what the picker shows."""
    return conn.execute("""
        SELECT u.user_id, u.display_name, COUNT(s.session_id)
        FROM users u LEFT JOIN sessions s ON s.user_id = u.user_id
        GROUP BY u.user_id ORDER BY u.display_name
    """).fetchall()


def get_or_create_user(conn, display_name):
    """Click 'Emma' -> always the same user_id, even after a rename typo elsewhere."""
    row = conn.execute("SELECT user_id FROM users WHERE display_name = ?",
                       (display_name,)).fetchone()
    if row:
        return row[0]
    cur = conn.execute("INSERT INTO users (display_name, created_at) VALUES (?, ?)",
                       (display_name, now()))
    conn.commit()
    return cur.lastrowid


# -------------------------------------------------------------- sessions
def start_session(conn, user_id, text_source=None, screen_w=None, screen_h=None,
                  self_report=None, screen_w_mm=None, screen_h_mm=None, device_label=None,
                  glasses=None):
    cur = conn.execute("""
        INSERT INTO sessions (user_id, started_at, text_source, screen_w, screen_h,
                              self_report, screen_w_mm, screen_h_mm, device_label, glasses)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (user_id, now(), text_source, screen_w, screen_h, self_report,
         screen_w_mm, screen_h_mm, device_label, glasses))
    conn.commit()
    return cur.lastrowid


def save_calibration(conn, session_id, mapping, error_px):
    conn.execute("UPDATE sessions SET calibration = ?, calib_error = ? WHERE session_id = ?",
                 (json.dumps(mapping), error_px, session_id))
    conn.commit()


def get_setting(conn, key, default=None):
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, str(value)))
    conn.commit()


def last_calibration(conn, user_id, device_label, max_error=150,
                     screen_w=None, screen_h=None):
    """Most recent trustworthy calibration for this user on this SCREEN, or None.

    Keyed on pixel geometry as well as the device nickname: a mapping fitted on
    a 2560x1440 monitor is nonsense on a 1440x900 laptop, even if both were
    called 'monitor' in the form (that is exactly what happened in sessions 26
    and 27, which read 0.9% on-text under a 'good' 139 px error)."""
    geo = ""
    args = [user_id, device_label, max_error]
    if screen_w and screen_h:
        geo = " AND screen_w = ? AND screen_h = ?"
        args += [screen_w, screen_h]
    return conn.execute(f"""
        SELECT session_id, calibration, calib_error, started_at
        FROM sessions
        WHERE user_id = ? AND device_label = ? AND calibration IS NOT NULL
              AND calib_error IS NOT NULL AND calib_error < ?{geo}
              AND COALESCE(data_quality, '') = ''
        ORDER BY started_at DESC LIMIT 1""", args).fetchone()


def flag_calibration_mismatch(conn):
    """Sessions whose reused calibration came from a different screen size."""
    flagged = []
    rows = conn.execute("""SELECT session_id, notes, screen_w, screen_h FROM sessions
                           WHERE notes LIKE 'calibration reused from session %'""").fetchall()
    for sid, note, w, h in rows:
        # walk back to the session where the dots were actually shown: a
        # mapping reused from a reused mapping still belongs to the original
        # screen (session 27 inherited 26, which had inherited a 2560x1440 fit)
        src, hops = sid, 0
        while hops < 12:
            row = conn.execute("SELECT notes FROM sessions WHERE session_id=?", (src,)).fetchone()
            n2 = (row[0] or "") if row else ""
            if not n2.startswith("calibration reused from session "):
                break
            try:
                src = int(n2.split("session")[1].split()[0]); hops += 1
            except Exception:
                break
        if src == sid:
            continue
        sw, sh = conn.execute("SELECT screen_w, screen_h FROM sessions WHERE session_id=?",
                              (src,)).fetchone() or (None, None)
        if sw and w and (sw != w or sh != h):
            cur = conn.execute("SELECT COALESCE(data_quality,'') FROM sessions WHERE session_id=?",
                               (sid,)).fetchone()[0]
            if "calib_mismatch" not in cur:
                newq = ",".join(x for x in [cur, "calib_mismatch"] if x)
                conn.execute("UPDATE sessions SET data_quality=? WHERE session_id=?", (newq, sid))
                flagged.append(sid)
    conn.commit()
    return flagged


def save_notes(conn, session_id, items):
    """Replace this session's notes with the page's current set."""
    conn.execute("DELETE FROM notes WHERE session_id = ?", (session_id,))
    conn.executemany(
        "INSERT INTO notes (session_id, word_index, quote, note, tag, updated_at) "
        "VALUES (?,?,?,?,?,?)",
        [(session_id, (it.get("ws") or [it.get("w")])[0], it.get("text"),
          it.get("note"), it.get("tag"), now()) for it in items])
    conn.commit()


def flag_data_quality(conn, session_id):
    """Mark sessions whose word attribution cannot be trusted.

    scroll_frozen: the recorded scroll offset never moved although the reader
    was on the page long enough to have scrolled. Every gaze then lands on
    whatever word occupied that screen position at load time -- the numbers look
    fine and mean nothing, which is the most dangerous kind of broken.
    """
    row = conn.execute("""
        SELECT MIN(scroll_y), MAX(scroll_y), COUNT(*), MAX(t_ms)/1000.0,
               COUNT(DISTINCT word_index)
        FROM samples WHERE session_id = ? AND scroll_y IS NOT NULL""",
        (session_id,)).fetchone()
    flags = []
    if row and row[2] and row[0] == row[1] == 0.0 and (row[3] or 0) > 60 and (row[4] or 0) > 20:
        flags.append("scroll_frozen")
    conn.execute("UPDATE sessions SET data_quality = ? WHERE session_id = ?",
                 (",".join(flags), session_id))
    conn.commit()
    return flags


def backfill_data_quality(conn):
    """Apply the quality checks to sessions recorded before the checks existed."""
    flagged = []
    for (sid,) in conn.execute("SELECT session_id FROM sessions WHERE data_quality IS NULL"):
        if flag_data_quality(conn, sid):
            flagged.append(sid)
    flagged += flag_calibration_mismatch(conn)
    return flagged


def add_event(conn, session_id, t_ms, kind, value):
    conn.execute("INSERT INTO events VALUES (?,?,?,?)", (session_id, t_ms, kind, value))
    conn.commit()


DEFAULT_PREFS = {"wpm": None, "voice": None, "profile": None,
                 "autofocus_off": 0, "hint_seen": 0, "mark_density": None,
                 "theme": "auto", "typo": None,
                 # the reader's choice, off until they say yes: questions between parts, and rewards
                 "questions": 0, "rewards": 0, "goal": "half", "treat": "",
                 "skips": 1}                # colour the parts that were passed over; on, because it was asked for


def get_prefs(conn, user_id):
    """Reading preferences that must OUTLIVE the browser.

    Selenium starts Chrome with a throwaway profile, so anything the page keeps
    in localStorage (chosen voice, speed, reading mode) is gone by the next
    session. Verified: set them, quit, relaunch -> all null. So they live here.
    """
    raw = get_setting(conn, f"prefs_user_{user_id}")
    prefs = dict(DEFAULT_PREFS)
    if raw:
        try:
            prefs.update(json.loads(raw))
        except Exception:
            pass
    return prefs


def save_prefs(conn, user_id, updates):
    prefs = get_prefs(conn, user_id)
    prefs.update({k: v for k, v in (updates or {}).items() if k in DEFAULT_PREFS})
    set_setting(conn, f"prefs_user_{user_id}", json.dumps(prefs))
    return prefs


def profile_performance(conn, user_id):
    """How the reader actually does in each reading mode.

    Time spent is not the same as reading well: this pairs each profile stretch
    with the words covered and the times the eyes left the lines, so 'which mode
    should be the default' can be answered with evidence instead of a guess.
    """
    rows = conn.execute("""
        SELECT e.session_id, e.t_ms, e.value, sm.duration_s
        FROM events e JOIN sessions s USING(session_id)
        LEFT JOIN session_summary sm ON sm.session_id = e.session_id
        WHERE s.user_id = ? AND e.kind = 'profile' AND e.value IS NOT NULL
        ORDER BY e.session_id, e.t_ms""", (user_id,)).fetchall()
    out = {}
    for i, (sid, t0, prof, dur) in enumerate(rows):
        t1 = rows[i + 1][1] if i + 1 < len(rows) and rows[i + 1][0] == sid else (dur or 0) * 1000
        if t1 <= t0:
            continue
        words = conn.execute("""
            SELECT COUNT(DISTINCT word_index) FROM samples
            WHERE session_id = ? AND t_ms BETWEEN ? AND ? AND word_index IS NOT NULL""",
            (sid, t0, t1)).fetchone()[0]
        on_text = conn.execute("""
            SELECT AVG(CASE WHEN word_index IS NOT NULL THEN 1.0 ELSE 0 END)
            FROM samples WHERE session_id = ? AND t_ms BETWEEN ? AND ? AND face_detected = 1""",
            (sid, t0, t1)).fetchone()[0]
        # only in readings where the camera could see the lines (rhythm.py), or "none" would mean "not measured"
        seen = conn.execute("SELECT 1 FROM events WHERE session_id = ? AND kind = 'rhythm' AND value LIKE '%\"seen\": true%'", (sid,)).fetchone()
        stops = conn.execute("SELECT COUNT(*) FROM events WHERE session_id = ? AND kind = 'stop' AND t_ms BETWEEN ? AND ?",
                             (sid, t0, t1)).fetchone()[0]
        d = out.setdefault(prof, {"seconds": 0.0, "words": 0, "on_text": [], "stops": 0, "judged": 0.0})
        d["seconds"] += (t1 - t0) / 1000.0
        d["words"] += words or 0
        if on_text is not None:
            d["on_text"].append(on_text)
        if seen:
            d["stops"] += stops
            d["judged"] += (t1 - t0) / 60_000.0
    for prof, d in out.items():
        mins = d["seconds"] / 60.0
        d["wpm"] = (d["words"] / mins) if mins > 0.5 else None
        d["on_text_pct"] = (sum(d["on_text"]) / len(d["on_text"])) if d["on_text"] else None
        d["stops_per_10min"] = (d["stops"] / d["judged"] * 10) if d["judged"] > 2 else None
    return out


def known_devices(conn, user_id):
    """Device labels this user has recorded on before, most recent first."""
    return [r[0] for r in conn.execute("""
        SELECT device_label FROM sessions
        WHERE user_id = ? AND device_label IS NOT NULL AND device_label != ''
        GROUP BY device_label ORDER BY MAX(started_at) DESC""", (user_id,))]


def set_screenshot(conn, session_id, path):
    conn.execute("UPDATE sessions SET screenshot_path = ? WHERE session_id = ?",
                 (path, session_id))
    conn.commit()


def save_words(conn, session_id, word_map, offset=0):
    """offset lets a session span several chapters without word_index colliding."""
    conn.executemany(
        "INSERT OR REPLACE INTO words VALUES (?,?,?,?,?,?,?)",
        [(session_id, offset + i, w["text"], w["left"], w["top"], w["right"], w["bottom"])
         for i, w in enumerate(word_map)])
    conn.commit()


def add_check(conn, session_id, kind, prompt, answer, correct=None,
              word_start=None, word_end=None):
    conn.execute("""INSERT INTO checks
        (session_id, asked_at, word_start, word_end, kind, prompt, answer, correct)
        VALUES (?,?,?,?,?,?,?,?)""",
        (session_id, now(), word_start, word_end, kind, prompt, answer, correct))
    conn.commit()


# Since v32: the iris measured against the eye corners, the lid opening, and where the
# head points (features.py). Kept so that better eye tracking can be tried on old readings.
EYE_COLS = ("iris_side", "iris_drop", "lid_gap", "head_turn", "head_nod")


class SampleWriter:
    """Buffers frames and writes them in batches.

    Why: one INSERT+commit per frame is a disk sync per frame, ~5-10 ms, at 30 fps.
    That is how a capture loop starts dropping frames without ever telling you.
    """

    COLS = ("session_id, t_ms, face_detected, norm_x, norm_y, gaze_x, gaze_y, "
            "eye_span, frown, ear, scroll_y, word_index, " + ", ".join(EYE_COLS))

    def __init__(self, conn, session_id, batch=200):
        self.conn, self.session_id, self.batch, self.buf = conn, session_id, batch, []
        self.n = 0

    def add(self, t_ms, face_detected, norm_x=None, norm_y=None, gaze_x=None,
            gaze_y=None, eye_span=None, frown=None, ear=None, scroll_y=None,
            word_index=None, eye=(None,) * 5):
        self.buf.append((self.session_id, t_ms, int(face_detected), norm_x, norm_y,
                         gaze_x, gaze_y, eye_span, frown, ear, scroll_y, word_index, *eye))
        self.n += 1
        if len(self.buf) >= self.batch:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.conn.executemany(
            f"INSERT INTO samples ({self.COLS}) VALUES ({','.join('?' * 17)})", self.buf)
        self.conn.commit()
        self.buf.clear()


def end_session(conn, session_id, camera_fps=None):
    """Close the session and precompute the numbers you will look at often."""
    SampleWriter(conn, session_id).flush()
    s = conn.execute("""
        SELECT COUNT(*), MAX(t_ms)/1000.0, AVG(face_detected), AVG(eye_span), AVG(frown),
               COUNT(DISTINCT word_index)
        FROM samples WHERE session_id = ?""", (session_id,)).fetchone()
    dwell = conn.execute("""
        SELECT COUNT(*) * 1000.0 / NULLIF(:fps, 0)
        FROM samples WHERE session_id = :sid AND word_index IS NOT NULL
        GROUP BY word_index ORDER BY 1""",
        {"sid": session_id, "fps": camera_fps or 30}).fetchall()
    median = dwell[len(dwell) // 2][0] if dwell else None
    conn.execute("""INSERT OR REPLACE INTO session_summary VALUES (?,?,?,?,?,?,?,?)""",
                 (session_id, s[0], s[1], s[2], s[3], s[4], s[5], median))
    conn.execute("UPDATE sessions SET ended_at = ?, camera_fps = ? WHERE session_id = ?",
                 (now(), camera_fps, session_id))
    conn.commit()


def user_progress(conn, user_id):
    """One row per session -- this is the 'track your own progress' view."""
    return conn.execute("""
        SELECT s.session_id, s.started_at, s.self_report, s.text_source,
               sm.duration_s, sm.face_rate, sm.words_visited, sm.median_dwell_ms,
               sm.mean_eye_span, sm.mean_frown
        FROM sessions s JOIN session_summary sm USING (session_id)
        WHERE s.user_id = ? ORDER BY s.started_at""", (user_id,)).fetchall()
