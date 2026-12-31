"""
Are the reader's eyes with the text? Answered WITHOUT the nine dots.

The dots try to answer a harder question than the page needs: "which pixel is
being looked at?" One missed dot, a turned head or a camera off to the side, and
every answer is wrong for the whole session. On 31 December 2026 the dots were
off by 265 px and the session was thrown away -- yet the iris signal itself was
one of the steadiest on record.

While the voice reads we know where on the page the reader should be looking, so
ask instead: do the eyes MOVE the way the voice moves? Both sweep left to right
and jump back at every line. That is a correlation, and a correlation does not
care where the camera is, how far away the reader sits, or how bright the room is,
as long as the iris can still be seen.

Measured on that session (one reader, one sitting): over 20 s, real eyes against
the real voice were told apart from the same eyes against another moment's voice
99% of the time (AUC).

The same pairs (iris here, voice there) are also hundreds of free calibration
dots, collected in the light and the seat the reader is really in. `Follow.gaze`
uses them once they have PROVED better than the nine dots: every word is
predicted first and learned from afterwards, so the error is on unseen words.
"""
import json
from collections import deque

import numpy as np

LEAD_MS, LOOK_MS = 250, 400     # the eyes run a little ahead of the voice
WINDOW_MS = 20_000
IN_STEP, LOST = 0.35, 0.15      # above: following. below: somewhere else. between: no opinion
MIN_WORDS = 15                  # for a verdict over a window; fewer is noise
LEARN_FROM = 80                 # spoken words before the voice's calibration may be used


def agreement(x_voice, x_iris):
    """1 = the eyes sweep exactly as the voice does, 0 = no relation.
    Negative correlation is the right way round: looking to your right moves the
    iris to the LEFT in a camera picture that is not mirrored."""
    x, e = np.asarray(x_voice, float), np.asarray(x_iris, float)
    if len(x) < 2 or x.std() < 30 or e.std() == 0:
        return None
    return float(-np.corrcoef(x, e)[0, 1])


class Follow:
    def __init__(self):
        self.eyes = deque(maxlen=90)       # (t, nx, ny, where the dots say that is), about 3 s
        self.ears = deque(maxlen=900)      # what "open" looks like for this reader today
        self.waiting = deque()             # spoken words whose eye frames are still arriving
        self.pairs = []                    # (t, x, y, nx, ny, par)
        self.miss = {"dots": [], "voice": []}
        self.map = None
        self.better = {"across": False, "down": False}

    def eye(self, t, nx, ny, ear, seen=None):
        """One frame. `seen` = where on the screen the dots say it is. False = a blink, not a look."""
        self.ears.append(ear)
        if ear <= 0.7 * np.median(self.ears):
            return False
        self.eyes.append((t, nx, ny, seen))
        return True

    def voice(self, t, x, y, par):
        self.waiting.append((t, x, y, par))

    def step(self, now, dots=None):
        """Match spoken words with where the iris was. `dots` maps iris -> screen."""
        while self.waiting and now >= self.waiting[0][0] - LEAD_MS + LOOK_MS:
            t, x, y, par = self.waiting.popleft()
            near = [e[1:] for e in self.eyes if t - LEAD_MS <= e[0] < t - LEAD_MS + LOOK_MS]
            if len(near) < 4:
                continue
            nx, ny = np.median([e[:2] for e in near], axis=0)
            seen = [e[2] for e in near if e[2] is not None]
            by_dots = dots(nx, ny) if dots is not None else np.median(seen, axis=0) if seen else None
            if by_dots is not None:
                self.miss["dots"].append(np.subtract(by_dots, (x, y)))
            if self.map is not None:
                self.miss["voice"].append(np.subtract(self._voice_gaze(nx, ny), (x, y)))
            elif by_dots is not None:
                self.miss["dots"].pop()            # compare the two on the same words only
            self.pairs.append((t, x, y, nx, ny, par))
            if len(self.pairs) >= LEARN_FROM and len(self.pairs) % 25 == 5:
                self._learn()

    def _learn(self):
        P = np.array(self.pairs[-600:], float)
        N, S = P[:, 3:5], P[:, 1:3]
        mu, sd = N.mean(0), N.std(0) + 1e-9
        A = np.column_stack([np.ones(len(N)), (N - mu) / sd])
        C = np.linalg.solve(A.T @ A + np.diag([0, 1, 1]), A.T @ S)
        # up/down can only be learned if the voice has been at different heights
        self.map = (mu, sd, C, S[:, 1].std() > 60)
        if len(self.miss["voice"]) >= 50:
            e = self.errors()
            self.better = {k: e[k]["voice"] < e[k]["dots"] and (k == "across" or self.map[3]) for k in e}

    def _voice_gaze(self, nx, ny):
        mu, sd, C, _ = self.map
        return np.r_[1, (np.array([nx, ny]) - mu) / sd] @ C

    def gaze(self, nx, ny, from_dots):
        """The better of the two calibrations, chosen per direction on unseen words.
        None if the dots did not work and the voice has not taught enough yet."""
        if from_dots is None:
            return [float(v) for v in self._voice_gaze(nx, ny)] if all(self.better.values()) else None
        out = list(from_dots)
        if any(self.better.values()):
            v = self._voice_gaze(nx, ny)
            for k, name in enumerate(("across", "down")):
                if self.better[name]:
                    out[k] = float(v[k])
        return out

    def errors(self):
        """Typical miss in px on words not yet learned from, for both calibrations."""
        med = lambda rows, k: float(np.median(np.abs(np.array(rows[-300:])[:, k]))) if rows else float("inf")  # noqa: E731
        return {name: {who: med(self.miss[who], k) for who in ("dots", "voice")}
                for k, name in enumerate(("across", "down"))}

    def in_step(self, now):
        last = [p for p in self.pairs[-120:] if p[0] > now - WINDOW_MS]
        return agreement([p[1] for p in last], [p[3] for p in last]) if len(last) >= MIN_WORDS else None

    def paragraphs(self, page_pairs=None):
        """{paragraph: agreement} for every paragraph long enough to judge."""
        by = {}
        for p in (self.pairs if page_pairs is None else page_pairs):
            by.setdefault(int(p[5]), []).append(p)
        out = {}
        for par, ps in by.items():
            a = agreement([p[1] for p in ps], [p[3] for p in ps]) if len(ps) >= MIN_WORDS else None
            if a is not None:
                out[par] = round(a, 2)
        return out

    def share(self):
        """Share of the voice reading spent in step, judged every 5 s. None = cannot tell."""
        if len(self.pairs) < 2 * MIN_WORDS:
            return None
        ts = np.arange(self.pairs[0][0] + WINDOW_MS, self.pairs[-1][0] + 1, 5000)
        got = []
        for t in ts:
            w = [p for p in self.pairs if t - WINDOW_MS < p[0] <= t]
            a = agreement([p[1] for p in w], [p[3] for p in w]) if len(w) >= MIN_WORDS else None
            if a is not None:
                got.append(a >= IN_STEP)
        return round(float(np.mean(got)), 3) if got else None


def replay(conn, sid, off_y=0.0, dots=None):
    """Run a stored session through Follow, exactly as it would have run live."""
    f = Follow()
    ev = [(t, 1, json.loads(v)) for t, v in conn.execute(
        "SELECT t_ms, value FROM events WHERE session_id = ? AND kind = 'spoken'", (sid,))]
    ev += [(r[0], 0, r[1:]) for r in conn.execute(
        """SELECT t_ms, norm_x, norm_y, ear, scroll_y FROM samples WHERE session_id = ?
           AND norm_x IS NOT NULL AND ear IS NOT NULL""", (sid,))]
    scroll = 0.0
    for t, kind, v in sorted(ev, key=lambda e: (e[0], e[1])):
        if kind:
            f.voice(t, v["x"], v["y"] - scroll + off_y, v["par"])
        else:
            scroll = v[3] or 0.0
            f.eye(t, *v[:3])
        f.step(t, dots)
    return f


def backfill(conn, user_id):
    """Sessions the voice read before this file existed: work out their verdict once."""
    for sid, in conn.execute("""SELECT DISTINCT s.session_id FROM sessions s JOIN events e USING(session_id)
            WHERE s.user_id = ? AND e.kind = 'spoken' AND s.ended_at IS NOT NULL AND NOT EXISTS
              (SELECT 1 FROM events x WHERE x.session_id = s.session_id AND x.kind = 'followed')""", (user_id,)).fetchall():
        save(conn, sid, replay(conn, sid), 0)


def save(conn, sid, f, t_ms):
    from recorder import db
    share = f.share()
    db.add_event(conn, sid, t_ms, "followed", json.dumps(
        {"share": share, "words": len(f.pairs),
         "error_px": {k: {w: (None if np.isinf(e) else round(e)) for w, e in v.items()} for k, v in f.errors().items()}}))
    return share
