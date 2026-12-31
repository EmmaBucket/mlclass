"""
Which parts were hard work? Learned from the reader's own answers.

A part is about 300 words. For each one the page and the camera write down a few numbers,
and, if the reader has switched the questions on, their answer to "How was that part?"
(easy / okay / hard). The answer is the label. The numbers are what we try to predict it from.

Why the camera has to EARN its place here
    There is no face that means "struggling". A frown can be effort, bright light or an
    itch (Barrett et al. 2019). Models trained on many people's faces do only a little
    better than chance on new people (Bosch & D'Mello 2019: F1 .48 in the lab, .41 in class;
    Buehler et al. 2024: .35 outside the lab). So:
      1. every face number is compared with the same reader earlier in the same session;
      2. the model is tested on whole sessions it has never seen;
      3. the face is used only if it beats text + taps there, and beats shuffled answers.
    Until then the face is recorded and changes nothing.
"""
import json
from collections import Counter

import numpy as np

PLAIN = ("hard", "taps", "back", "away")                       # the text, and what the reader did
FACE = ("frown", "brow", "blinks", "lean", "head", "open")     # what the camera saw
MIN_ANSWERS, MIN_HARD, MIN_SESSIONS = 40, 10, 4                # below this a test says nothing
STRETCH = (250, 50, 600)                                       # words in a part: first time, added per goal, most


class Window:
    """Face numbers since the last part ended. Numbers only: no image is ever kept."""

    def __init__(self):
        self.rows = []

    def add(self, f):
        self.rows.append([np.nan if f.get(k) is None else f[k]
                          for k in ("frown", "ear", "eye_span", "norm_x", "norm_y")] + [f["t"]])

    def take(self):
        r, self.rows = np.array(self.rows, float), []
        if len(r) < 200:                                       # a few seconds is not a part
            return None
        frown, ear, span, x, y, t = r.T
        shut = ear < .7 * np.nanmedian(ear)                    # an eye much more closed than usual
        minutes = max((t[-1] - t[0]) / 6e4, 1e-6)
        out = {"frown": np.nanmean(frown), "brow": np.nanstd(frown),
               "blinks": np.sum(shut[1:] & ~shut[:-1]) / minutes, "lean": np.nanmean(span),
               "head": np.nanstd(span) / np.nanmean(span), "open": np.nanmedian(ear)}
        return {k: round(float(v), 5) for k, v in out.items()} if np.all(np.isfinite(list(out.values()))) else None


def relative(face, earlier):
    """This part against the same reader earlier today: 0 = the same, + = more. None if too early to say."""
    earlier = [e for e in earlier if e]
    if not face or len(earlier) < 2:
        return None
    return [float(np.clip(np.log((face[k] + 1e-3) / (np.mean([e[k] for e in earlier]) + 1e-3)), -1.5, 1.5)) for k in FACE]


def parts(conn, user_id):
    """Every part this reader finished, with their answer where they gave one."""
    out, now, faces = {}, None, []
    for sid, kind, value in conn.execute(
            """SELECT e.session_id, e.kind, e.value FROM events e JOIN sessions s USING(session_id)
               WHERE s.user_id = ? AND e.kind IN ('stretch', 'felt') ORDER BY e.session_id, e.t_ms, e.rowid""", (user_id,)):
        v = json.loads(value)
        key = (sid, v["page"], v["n"])
        if sid != now:
            now, faces = sid, []
        if kind == "stretch":
            out[key] = {**v, "sid": sid, "rel": relative(v.get("face"), faces), "felt": None}
            faces.append(v.get("face"))
        elif key in out:
            out[key]["felt"] = v["felt"]                       # a changed answer replaces the old one
    return list(out.values())


def plain(p):
    return [float(p.get("hard") or 0), np.log1p(p.get("taps") or 0), float(bool(p.get("back"))), float(bool(p.get("away")))]


def _model(X, y):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=.3, class_weight="balanced", max_iter=500).fit((X - mu) / sd, y)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(), "bias": float(m.intercept_[0])}


def _score(m, X):
    return 1 / (1 + np.exp(-(((np.atleast_2d(X) - m["mu"]) / m["sd"]) @ np.array(m["coef"]) + m["bias"])))


def unseen_auc(X, y, sid):
    """Leave one session out: how often does a hard part score above an easier one, in readings
    the model never saw? .5 is guessing, 1 is perfect. Compared WITHIN a session, so a model
    cannot look good just by knowing which days were bad days."""
    won = pairs = 0
    for s in np.unique(sid):
        te = sid == s
        if y[te].min() == y[te].max() or y[~te].min() == y[~te].max():
            continue
        p = _score(_model(X[~te], y[~te]), X[te])
        gap = p[y[te] == 1][:, None] - p[y[te] == 0][None, :]
        won += (gap > 0).sum() + .5 * (gap == 0).sum()
        pairs += gap.size
    return won / pairs if pairs else None


def check(conn, user_id, shuffles=200):
    """Is there enough to learn from, and has the face earned its place? Saves the model only if so."""
    from recorder import db
    rated = [p for p in parts(conn, user_id) if p["felt"]]
    ps = [p for p in rated if p["rel"]]              # the first two of a reading have nothing to be compared with
    y = np.array([p["felt"] == "hard" for p in ps], int)
    sid = np.array([p["sid"] for p in ps])
    out = {"rated": len(rated), "answers": len(ps), "hard": int(y.sum()), "sessions": len(set(sid)), "ready": False, "plain": None, "face": None}
    key = f"struggle_user_{user_id}"
    if len(ps) >= MIN_ANSWERS and MIN_HARD <= y.sum() <= len(y) - MIN_HARD and out["sessions"] >= MIN_SESSIONS:
        A = np.array([plain(p) for p in ps])
        B = np.hstack([A, np.array([p["rel"] for p in ps])])
        out["plain"], out["face"] = unseen_auc(A, y, sid), unseen_auc(B, y, sid)
        if out["face"] is not None and out["face"] >= max(.65, out["plain"] + .03):
            # the same face numbers handed to the wrong parts of the same session: how often do they do as well?
            rng, luck = np.random.default_rng(0), 0
            for _ in range(shuffles):
                C = B.copy()
                for s in set(sid):
                    k = np.flatnonzero(sid == s)
                    C[k, len(PLAIN):] = B[rng.permutation(k), len(PLAIN):]
                luck += unseen_auc(C, y, sid) >= out["face"]
            out["chance"] = (luck + 1) / (shuffles + 1)
            out["ready"] = out["chance"] < .05
    db.set_setting(conn, key, json.dumps(_model(B, y)) if out["ready"] else "")
    return out


def load(conn, user_id):
    from recorder import db
    raw = db.get_setting(conn, f"struggle_user_{user_id}")
    return json.loads(raw) if raw else None


def looks_hard(model, part, earlier):
    rel = relative(part.get("face"), earlier)
    return bool(model and rel and _score(model, plain(part) + rel)[0] > .6)


def stretch_words(conn, user_id):
    """How long a part is. Short at first, a little longer after every goal reached: stretching
    the step slowly taught a habit faster than rewarding at random, and it held as well
    once the rewards stopped (De Meyer et al. 2019, children with and without ADHD)."""
    first, step, most = STRETCH
    goals = conn.execute("""SELECT COUNT(DISTINCT e.session_id) FROM events e JOIN sessions s USING(session_id)
                            WHERE s.user_id = ? AND e.kind = 'reward' AND e.value LIKE '%"goal": true%'""", (user_id,)).fetchone()[0]
    return min(most, first + step * goals)


def with_space(conn, user_id):
    """Did more space help? Parts called hard, by the layout they were read in (Comfort only)."""
    tally = Counter()
    for p in parts(conn, user_id):
        if p["felt"] and p.get("mode") == "comfort":
            tally[(round(p["room"]["lead"], 2), p["felt"] == "hard")] += 1
    return [(lead, tally[(lead, True)], tally[(lead, True)] + tally[(lead, False)]) for lead in sorted({k[0] for k in tally})]
