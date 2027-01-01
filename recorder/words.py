"""
Remember which words a reader needed help with, and use it.

The camera cannot do this job: its error is about three lines of text, so "she
looked at this word for a long time" is usually about some other word. A tap is
exact. So the memory is built from what the reader DOES:

    tap a word      -> it needed help (helped)
    read past it    -> it did not (seen)

Three things come out of that one table (word_log):
    memory()   the words this reader is still working on, and when to let one go
    fit()      the pattern behind them, so new words can be marked BEFORE a tap
    for_page() both of those, ready for adapt.build_page
"""
import json
import re
from functools import lru_cache

import numpy as np

from recorder import adapt, db

CALM = 3               # sessions a word must be read past, untapped, before its help fades
MIN_TAPS = 15          # below this, a pattern is a guess
TAP_STRENGTH = 40.0    # taps it takes for them to outweigh everything else by half
TRIM = " \t.,;:!?\"'()[]{}<>*_`“”‘’—–-…/\\"


def clean(word):
    return word.strip(TRIM).lower().replace("’", "'").removesuffix("'s")


# ------------------------------------------------------------------- meanings
@lru_cache(maxsize=1)
def _dictionary():
    """The Mac's own dictionary: offline, so no word is ever sent anywhere."""
    try:
        import objc
        from Foundation import NSBundle
        found = {}
        objc.loadBundleFunctions(NSBundle.bundleWithPath_(
            "/System/Library/Frameworks/CoreServices.framework/Frameworks/DictionaryServices.framework"),
            found, [("DCSCopyTextDefinition", b"@@@{_NSRange=QQ}")])
        return lambda w: found["DCSCopyTextDefinition"](None, w, (0, len(w)))
    except Exception:
        return lambda w: None


_POS = r"(?:noun|verb|adjective|adverb|preposition|conjunction|pronoun|determiner|abbreviation|exclamation)"
_FIELD = r"(?:Statistics|Mathematics|technical)"
# labels the dictionary prints in front of a meaning; they are not part of it
_LABEL = (r"(?:Anatomy|Architecture|Astronomy|Biochemistry|Biology|Botany|Chemistry|Computing|Ecology|Economics|"
          r"Electronics|Finance|Genetics|Geology|Geometry|Grammar|Law|Linguistics|Logic|Medicine|Music|Philosophy|"
          r"Phonetics|Physics|Physiology|Psychoanalysis|Psychology|Theology|Zoology|"
          r"(?:chiefly )?(?:British|North American|US) English(?: historical| informal)?)")


def _short(text):
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    text = re.split(r"\s•\s|:\s|\s\d\s|;\s|\bDERIVATIVES\b|\bORIGIN\b|\bPHRASES\b|\s\|", text)[0]
    text = re.sub(rf"^\s*(?:{_POS}\b|{_FIELD}\b|{_LABEL}\b|plural [\w·]+|\s)*", "", text)
    text = re.sub(r"\s+", " ", text).replace(" ,", ",").strip(" .,|")
    if len(text) > 130:
        text = text[:130].rsplit(" ", 1)[0] + "…"
    return text


@lru_cache(maxsize=20000)
def define(word):
    """{base, parts, everyday, field, special}, or None when the dictionary has nothing.

    The base word is what gets remembered: "consolidates" and "consolidated"
    are one struggle, not two. A Statistics or Mathematics sense is kept beside
    the everyday one rather than instead of it: it is right for "regression" and
    wrong for "analysis", and only the reader can tell which is meant."""
    w = clean(word)
    if len(w) < 3 or not re.fullmatch(r"[^\W\d_]+(?:['-][^\W\d_]+)*", w):
        return None
    raw = _dictionary()(w)
    if not raw:
        return None
    raw = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", raw))
    raw = re.sub(rf"(·\w+?)({_POS})\b", r"\1 \2", raw, count=1)      # "es·ti·mateverb"
    head = re.sub(rf"{_POS}.*$", "", raw.partition("|")[0]).strip()
    dotted = next((t for t in head.split() if "·" in t), "")
    base = re.sub(r"\d+$", "", (head.split(dotted)[0] if dotted else head.split(" ")[0]).strip()).strip().lower()
    if not base or base[:3] != w[:3]:
        base = w
    entry = re.search(rf"\b{_POS}\b(.*)", raw)
    text = entry.group(1) if entry else raw.rpartition("|")[2]
    text = re.sub(r"^\s*(?:\[[^\]]*\]\s*)*\|[^|]*\|", " ", text)      # pronunciation after "verb"
    one = re.search(r"(?:^|\s)1\s", text[:70])
    everyday = _short(text[one.end():] if one else text)
    m = re.search(r"\b(Statistics|Mathematics)\s+((?:an?|the)\s[^•|]+)", raw)
    special = _short(m.group(2)) if m else ""
    if len(everyday) < 4 and not special:
        return None
    return {"base": base, "parts": dotted.strip("·"), "everyday": everyday,
            "field": {"Statistics": "statistics", "Mathematics": "maths"}[m.group(1)] if m else "",
            "special": special if special != everyday else "",
            # one meaning only: safe to show without being asked. With several, the
            # first is often the wrong one ("experimental" -> "untested ideas")
            "sure": not re.search(r"\s2\s|•", re.split(r"DERIVATIVES|ORIGIN|PHRASES", text)[0]) and len(everyday) > 3}


# --------------------------------------------------------------------- memory
def base_of(word, fallback=None):
    return (define(word) or {}).get("base") or fallback or word


def save_read(conn, session_id, pairs):
    """Words the reader has just read past: [(word, base), ...]."""
    conn.executemany("""INSERT INTO word_log(session_id, word, base, seen, helped) VALUES (?, ?, ?, 1, 0)
                        ON CONFLICT(session_id, word) DO UPDATE SET seen = seen + 1""",
                     [(session_id, w, base_of(w, b)) for w, b in pairs])
    conn.commit()


def save_help(conn, session_id, user_id, item):
    """One thing the reader did on a word card, or one word tapped after a test."""
    kind, word, base = item.get("kind"), clean(item.get("word", "")), base_of(clean(item.get("word", "")), item.get("base"))
    if not word:
        return
    if kind in ("help", "tap", "untap"):
        conn.execute("""INSERT INTO word_log(session_id, word, base, seen, helped, helped_at)
                        VALUES (?, ?, ?, 0, 0, NULL) ON CONFLICT DO NOTHING""", (session_id, word, base))
        conn.execute("UPDATE word_log SET helped = ?, helped_at = ? WHERE session_id = ? AND word = ?"
                     if kind == "untap" else
                     "UPDATE word_log SET helped = helped + ?, helped_at = ? WHERE session_id = ? AND word = ?",
                     (0, None, session_id, word) if kind == "untap" else (1, db.now(), session_id, word))
    elif kind in ("known", "meaning"):
        conn.execute("INSERT INTO word_memory(user_id, base) VALUES (?, ?) ON CONFLICT DO NOTHING", (user_id, base))
        col, val = ("known_at", db.now()) if kind == "known" else ("meaning", (item.get("text") or "").strip()[:200] or None)
        conn.execute(f"UPDATE word_memory SET {col} = ? WHERE user_id = ? AND base = ?", (val, user_id, base))
    conn.commit()


def memory(conn, user_id):
    """{base: {...}} for every word this reader ever needed help with.

    active: still being helped. A word goes quiet when the reader says they know
    it, or after CALM sessions of reading past it without a tap. Tapping it again brings
    it straight back."""
    out = {}
    for base, word, helped, last_sid, last_at in conn.execute("""
            SELECT base, word, SUM(helped), MAX(CASE WHEN helped > 0 THEN l.session_id END), MAX(helped_at)
            FROM word_log l JOIN sessions s USING(session_id) WHERE s.user_id = ?
            GROUP BY base HAVING SUM(helped) > 0""", (user_id,)).fetchall():
        calm = conn.execute("""SELECT COUNT(DISTINCT l.session_id) FROM word_log l JOIN sessions s USING(session_id)
                               WHERE s.user_id = ? AND base = ? AND seen > 0 AND l.session_id > ?""",
                            (user_id, base, last_sid)).fetchone()[0]
        own, known_at = conn.execute("SELECT meaning, known_at FROM word_memory WHERE user_id = ? AND base = ?",
                                     (user_id, base)).fetchone() or (None, None)
        known = bool(known_at and known_at >= (last_at or ""))
        out[base] = {"word": word, "helped": helped, "calm": calm, "meaning": own, "known": known,
                     "last": last_at, "active": not known and calm < CALM}
    return out


def lost_parts(conn, user_id):
    """Opening words of every part whose LATEST say-it-back was not "got it"."""
    latest = {}
    for prompt, correct, answer in conn.execute("""
            SELECT prompt, correct, answer FROM checks c JOIN sessions s USING(session_id)
            WHERE s.user_id = ? AND c.kind = 'recall' ORDER BY check_id""", (user_id,)):
        latest[prompt.partition(": ")[2]] = (correct, answer)
    return [k for k, (c, a) in latest.items() if k and (c == 0 or a == "said aloud: partly")]


def drifted_parts(conn, user_id):
    """Opening words of every part where, the last time the voice read it, the eyes
    were moving to something else (see follow.py)."""
    latest = {}
    for value, in conn.execute("""SELECT value FROM events e JOIN sessions s USING(session_id)
            WHERE s.user_id = ? AND e.kind = 'part' ORDER BY e.session_id, e.t_ms""", (user_id,)):
        part = json.loads(value)
        latest[part["opening"]] = part["away"]
    return [k for k, away in latest.items() if k and away]


def skipped_parts(conn, user_id):
    """Opening words of every paragraph that was passed over and not read since, unless on purpose."""
    latest = {}
    for value, in conn.execute("""SELECT value FROM events e JOIN sessions s USING(session_id)
            WHERE s.user_id = ? AND e.kind = 'skip' ORDER BY e.session_id, e.t_ms, e.rowid""", (user_id,)):
        part = json.loads(value)
        latest[part["opening"]] = part["did"]
    return [k for k, did in latest.items() if k and did == "passed"]


def for_page(conn, user_id):
    mem = memory(conn, user_id)
    own = dict(conn.execute("SELECT base, meaning FROM word_memory WHERE user_id = ? AND meaning IS NOT NULL",
                            (user_id,)).fetchall())
    known = {b for b, in conn.execute("SELECT base FROM word_memory WHERE user_id = ? AND known_at IS NOT NULL",
                                      (user_id,))} - {b for b, m in mem.items() if m["active"]}
    return {"active": {b for b, m in mem.items() if m["active"]}, "known": known, "own": own,
            "lost": lost_parts(conn, user_id), "drift": drifted_parts(conn, user_id), "skipped": skipped_parts(conn, user_id)}


# -------------------------------------------------------------------- pattern
def logistic(X, y, steps=4000):
    """Plain logistic regression by gradient descent, in the units adapt.py uses."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z, w, b = (X - mu) / sd, np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g = 1 / (1 + np.exp(-(Z @ w + b))) - y
        w -= 0.5 * (Z.T @ g / len(y) + 0.002 * w)
        b -= 0.5 * g.mean()
    return {"word_len": float(w[0] / sd[0] * adapt.SCALE["word_len"]),
            "logfreq": float(w[1] / sd[1] * adapt.SCALE["logfreq"])}


def taps(conn, user_id):
    """[(word, 1 if it needed help else 0)], one row per word and session."""
    return conn.execute("""SELECT word, helped > 0 FROM word_log l JOIN sessions s USING(session_id)
                           WHERE s.user_id = ? AND LENGTH(word) > 2 AND (seen > 0 OR helped > 0)""",
                        (user_id,)).fetchall()


def fit(rows, start):
    """Blend the pattern in the taps with what we believed before (`start`).
    Returns (coefficients, number of taps, share given to the taps)."""
    n = sum(y for _, y in rows)
    if n < MIN_TAPS or n == len(rows):
        return start, n, 0.0
    X = np.array([[len(w), adapt.word_logfreq(w)] for w, _ in rows], float)
    own = logistic(X, np.array([y for _, y in rows], float))
    share = n / (n + TAP_STRENGTH)
    return {k: share * own[k] + (1 - share) * start[k] for k in start}, n, share


if __name__ == "__main__":
    import sys
    for w in sys.argv[1:]:
        print(w, "->", json.dumps(define(w), ensure_ascii=False))
