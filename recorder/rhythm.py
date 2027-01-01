"""
Are the eyes going through the lines? Answered without the dots and without the voice.

Reading has a rhythm a webcam can see: the eyes move slowly to the right along a
line, then jump back to the start of the next. Only the sideways movement of the
iris is needed, so a setup check that went badly or a camera off to the side does
not matter: the SHAPE of the movement is the signal, not the place.

How we know it is reading and not chance: play the same recording backwards. The
eyes, the light and the blinks are the same, but nobody reads backwards, so
whatever still looks like lines is chance. On the recordings this was built on (one
reader) 82-94% of reading time was spent in lines, and 3-8% of the same time
played backwards.

What it can and cannot say:
  yes  the eyes stopped going through lines, and for how long
  yes  about where, give or take a few lines
  no   why. A daydream, a hard sentence and a look at the keyboard look the same
  no   a mind that wanders while the eyes keep moving along the lines

Evidence is added up second by second (a CUSUM, Page 1954): a second outside a
line adds to it, a second inside one takes away. One odd second means nothing,
about ten in a row do. Both steps are log-likelihood ratios: how much more often
that kind of second happens when somebody is not reading.
"""
import json
import re
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

HZ = 25                         # the eye signal is put on even steps first
BACK_MS = 90_000                # how far back every look goes
SHORTEST, LONGEST = 0.7, 9.0    # seconds one line can take
WAIT_MS = 6_000                 # no jump back for this long: no longer "halfway through a line"
UP, DOWN = 1.95, 1.1            # evidence per second outside and inside a line
STOPPED = 20.0                  # evidence at which the reading has stopped
TRUST, CHANCE = 0.6, 0.22       # the rhythm must be there today, and not when played backwards
GIVE_UP_MS = 60_000             # a stop longer than this is something else: cannot tell


def _running_median(x, k):
    return np.median(windows(np.pad(x, k // 2, mode="edge"), k), axis=-1)


def even(t, x, seen):
    """The sideways signal on even time steps, blinks bridged. Up = to the right."""
    t, x = t[seen], -x[seen]
    g = np.arange(t[0], t[-1], 1000 / HZ)
    j = np.searchsorted(t, g).clip(1, len(t) - 1)
    far = np.minimum(np.abs(t[j] - g), np.abs(g - t[j - 1])) > 400      # nothing was seen near this moment
    return g, _running_median(np.interp(g, t, x), 5), far


def jumps(g, x, far, least):
    """Quick moves back to the left, at least .9 s apart: times and sizes."""
    k, n, w = int(.32 * HZ), len(x), int(.9 * HZ)
    if n < 4 * k:
        return np.empty(0), np.empty(0)
    m, d = np.median(windows(x, k), axis=1), np.zeros(n)
    d[k:n - k] = m[:n - 2 * k] - m[k:n - k]                             # before minus after
    d[far] = 0
    top = np.flatnonzero((d > least) & (d >= windows(np.pad(d, w), 2 * w + 1).max(axis=1)))
    return g[top], d[top]


def lines(g, x, far, at, size):
    """[(from, to)] of every stretch between two jumps in which the eyes moved steadily right."""
    out = []
    for a, b in zip(at[:-1], at[1:]):
        if not SHORTEST <= (b - a) / 1000 <= LONGEST:
            continue
        i, j = np.searchsorted(g, [a + 120, b - 120])
        s = x[i:j]
        if len(s) < 12 or far[i:j].mean() > .3 or s.std() == 0:
            continue
        k = max(3, len(s) // 5)
        if np.median(s[-k:]) - np.median(s[:k]) > .45 * size and np.corrcoef(np.arange(len(s)), s)[0, 1] > .6:
            out.append((a, b))
    return np.array(out).reshape(-1, 2)


def _inside(ticks, spans):
    if not len(spans):
        return np.zeros(len(ticks), bool)
    k = np.searchsorted(spans[:, 0], ticks, side="right") - 1
    return (k >= 0) & (ticks < spans[np.maximum(k, 0), 1])


class Rhythm:
    def __init__(self):
        self.raw = deque()                  # (t, norm_x, eyes open)
        self.ears = deque(maxlen=150)       # what "open" looks like, the last 5 s
        self.sizes = deque(maxlen=150)      # how far the eyes jump back, the last minutes
        self.back = np.empty(0), np.empty(0)     # the jumps in view right now
        self.sized = 0.0                    # jumps up to here are in `sizes`
        self.start = 0.0                    # evidence counts from here
        self.trusted = False                # has the rhythm been seen today?
        self.state = None                   # None: cannot tell. True: going through lines. False: stopped
        self.since = None                   # when the lines stopped, or started again
        self.stops = []                     # [from, to] in ms
        self.lines = []                     # every line seen, [from, to] in ms
        self.judged = []                    # [from, to] in ms: when there was something to judge
        self.looked, self.voiced = 0, 0     # seconds judged, and how many of them the voice was on
        self.checks = []                    # (forwards, backwards) twice a minute

    def eye(self, t, x, ear):
        self.ears.append(ear)
        self.raw.append((t, x, ear > .75 * float(np.median(self.ears))))

    def rest(self, now):
        """Looked away, code on the screen, a card open: no judgement, and start counting again after."""
        if self.state is False:
            self.stops[-1][1] = now
        self.state = self.since = None
        self.start = now

    @staticmethod
    def control(g, x, far, size, found, a, b):
        """(share of a..b spent in lines, the same with the recording played backwards), or None if that is under 30 s."""
        ticks = np.arange(max(a, g[0]) + 250, b, 500)
        if len(ticks) < 60:
            return None
        back = jumps(g, x[::-1], far[::-1], .4 * size)[0]
        return _inside(ticks, found).mean(), _inside(g[-1] + g[0] - ticks, lines(g, x[::-1], far[::-1], back, size)).mean()

    def step(self, now, judge=True, silent=True):
        """Call about once a second. judge: is there running text to follow, and nothing else going on?
        silent: with the voice on there is a better question (follow.py), so no stops then."""
        while self.raw and self.raw[0][0] < now - BACK_MS:
            self.raw.popleft()
        if not judge:
            self.rest(now)
            return None
        if self.judged and now - self.judged[-1][1] < 2_500:
            self.judged[-1][1] = now
        else:
            self.judged.append([now, now])
        self.looked, self.voiced = self.looked + 1, self.voiced + (not silent)
        if len(self.raw) < 250:
            return self.state
        t, x, seen = (np.array(v) for v in zip(*self.raw))
        if seen.sum() < 100:
            return self.state
        g, x, far = even(t, x, seen)
        at, how = jumps(g, x, far, .02)
        new = (at > self.sized) & (at < now - 1_500)        # the last moment can still change
        self.sizes.extend(how[new])
        if new.any():
            self.sized = float(at[new][-1])
        if len(self.sizes) < 10:
            return self.state
        size = float(np.percentile(self.sizes, 70))         # a jump over a whole line
        big = how > .4 * size
        at, how = self.back = at[big], how[big]
        found = lines(g, x, far, at, size)
        for a, b in found:
            if b < now - 1_500 and a >= (self.lines[-1][1] - 60 if self.lines else 0):
                self.lines.append([float(a), float(b)])
        last = at[-1] if len(at) else g[0]
        until = now if now - last > WAIT_MS else last       # a line that may still be going on says nothing yet
        if self.looked % 30 == 0 and (c := self.control(g, x, far, size, found, max(self.judged[-1][0], now - 60_000), until)):
            self.checks.append(c)
        if not self.trusted:
            lately = max(self.judged[-1][0], g[0], now - 45_000)
            c = self.control(g, x, far, size, found, lately, until) if until - lately > 38_000 else None
            if c and c[0] >= TRUST and c[1] <= CHANCE:
                self.trusted, self.start = True, now
            return self.state
        if not silent:
            self.rest(now)
            return None
        ticks = np.arange(max(self.start, g[0]) + 250, until, 500)
        inside = _inside(ticks, found)

        if self.state is False:
            after = found[found[:, 0] >= self.since] if len(found) else found
            # two lines right after each other: reading again
            if len(after) > 1 and after[-1][0] - after[-2][1] < 1_500 and last - after[-1][1] < 1_500:
                self.stops[-1][1] = float(after[-2][0])
                self.state, self.since, self.start = True, float(after[-2][0]), float(after[-2][0])
            elif now - self.since > GIVE_UP_MS:
                self.stops[-1][1] = now
                self.trusted, self.state, self.since, self.start = False, None, None, now
            return self.state

        evidence, began = 0.0, None
        for when, line in zip(ticks, inside):
            if evidence <= 0 and not line:
                began = float(when) - 250
            evidence = min(STOPPED, max(0.0, evidence + (-DOWN if line else UP) / 2))
        if evidence >= STOPPED:
            # two stops with a few seconds of reading between them are one
            if self.stops and began - self.stops[-1][1] < 12_000:
                self.stops[-1][1], began = now, self.stops[-1][0]
            else:
                # was there a clean rhythm just before? If it also shows when played backwards, or was
                # hardly there, then its end says nothing (two of ten recordings were like that)
                c = self.control(g, x, far, size, found, max(self.judged[-1][0], began - 75_000), began)
                if c and (c[0] < TRUST - .1 or c[1] > CHANCE):
                    self.trusted, self.state, self.since, self.start = False, None, None, now
                    return None
                self.stops.append([began, now])
            self.state, self.since = False, began
        else:
            self.state = True
        return self.state

    def quiet(self, now):
        """Seconds since the last finished line. None if the rhythm was not there to begin with."""
        return round((now - self.lines[-1][1]) / 1000, 1) if self.trusted and self.lines else None

    def left(self, said):
        """The voice read on and the eyes did not. On which line did they leave?
        said: (t, x, y, ...) for every spoken word. Every new line of the voice should come with a
        jump back of the eyes; the first of a row of missing ones gives it away.
        Returns the place in `said` where that line starts."""
        at, _ = self.back
        new = [k for k in range(1, len(said)) if said[k][2] - said[k - 1][2] > 15 and said[k - 1][1] - said[k][1] > 150]
        evidence, line, place = 0.0, 0, 0
        for k in new:
            came = bool(len(at)) and bool(np.any((at > said[k][0] - 900) & (at < said[k][0] + 600)))
            if evidence <= 0 and not came:
                place = line                               # it did not follow to k, so it left on the line before
            evidence = max(0.0, evidence + (-1.0 if came else 3.1))
            line = k
        return place if evidence > 0 else 0

    def halves(self, end, size=30_000):
        """How much of every half minute was spent going through lines. None: nothing to judge there."""
        out = []
        for a in np.arange(0, max(end, 1), size):
            parts = [(max(a, p), min(a + size, q)) for p, q in self.judged if q > a and p < a + size]
            could = sum(q - p for p, q in parts)
            did = sum(max(0.0, min(q, d) - max(p, c)) for p, q in parts for c, d in self.lines)
            out.append(None if could < 12_000 else round(min(1.0, did / could), 2))
        return out

    def verdict(self, end):
        """What is kept of a reading. voice: for this share of it stops were not looked for."""
        clear = len(self.checks) > 1 and np.median([f for f, _ in self.checks]) >= .5 and np.median([b for _, b in self.checks]) <= CHANCE
        return json.dumps({"seen": bool(clear), "halves": self.halves(end),
                           "voice": round(self.voiced / max(1, self.looked), 2)})


# ------------------------------------------------------------------ after the reading
def save(conn, sid, r, end):
    """One line per reading for the profile page. Nothing if the rhythm never showed."""
    from recorder import db
    if r.lines and any(b - a > 20_000 for a, b in r.judged):
        db.add_event(conn, sid, end, "rhythm", r.verdict(end))


def _pages(conn, sid):
    """Every chapter as it was last laid out: (top, bottom, width, first word) of its lines, and all
    its words. Lines of code get no width, so that they never count as text to follow."""
    chapters = [([], [])]
    for word, left, top, right, bottom in conn.execute(
            "SELECT word, left, top, right, bottom FROM words WHERE session_id = ? ORDER BY word_index", (sid,)):
        found, text = chapters[-1]
        if found and top < found[-1][0] - 600:             # back at the top: the next chapter
            found, text = [], []
            chapters.append((found, text))
        if found and abs(top - found[-1][0]) < 14 and left >= found[-1][4] - 3:
            found[-1][1], found[-1][4] = max(bottom, found[-1][1]), right
        else:
            found.append([top, bottom, left, len(text), right])
        text.append(word)
    out = []
    for found, text in chapters:
        ends = [q[3] for q in found[1:]] + [len(text)]
        out.append((np.array([(t, b, r - l if _prose(text[k:e]) else 0, k) for (t, b, l, k, r), e in zip(found, ends)],
                             float).reshape(-1, 4), text))
    return out


def _prose(words):
    """Does this line read like a sentence? Code and tables do not, and the eyes move differently there."""
    return sum(bool(re.fullmatch(r"[(\"'\u201c\u2018]*[A-Za-z][A-Za-z\u2019'-]*[.,;:!?)\"'\u201d\u2019]*", w)) for w in words) > .6 * len(words)


def _sentence(text, k, first, most=16):
    """The sentence around word k, or its first words. `first`: where its paragraph starts."""
    while k > first and not re.search(r"[.!?:][\"\u201d')\]]*$", text[k - 1]):
        k -= 1
    out = []
    for w in text[k:k + most]:
        out.append(w)
        if re.search(r"[.!?][\"\u201d')\]]*$", w) and len(out) > 3:
            return " ".join(out)
    return " ".join(out) + " \u2026"


def replay(conn, sid):
    """Run a stored reading through Rhythm, as it would have run live. -> (Rhythm, places of its stops, end)
    Old readings never saved what was on the screen, so it is worked out from the layout:
    a screen with few full lines on it (code, a picture, a table) is not judged."""
    rows = conn.execute("""SELECT t_ms, norm_x, ear, scroll_y, gaze_y FROM samples WHERE session_id = ?
                           AND norm_x IS NOT NULL AND ear IS NOT NULL ORDER BY t_ms""", (sid,)).fetchall()
    if len(rows) < 900:
        return None, [], 0
    height = (conn.execute("SELECT screen_h FROM sessions WHERE session_id = ?", (sid,)).fetchone()[0] or 900) - 140
    chapters = _pages(conn, sid)
    turned = [t for t, in conn.execute("SELECT t_ms FROM events WHERE session_id = ? AND kind = 'page' ORDER BY t_ms", (sid,))]
    known = len(chapters) == len(turned) + 1 and len(chapters[0][0])

    def on_screen(t, scroll):
        """(lines of this chapter that fill most of the column, in view or not; how far apart; words)"""
        found, text = chapters[sum(t >= q for q in turned)]
        wide = found[:, 2] > .6 * np.percentile(found[:, 2], 95)
        steps = np.diff(found[:, 0])
        view = wide & (found[:, 1] > scroll) & (found[:, 0] < scroll + height)
        return found[view], np.median(steps[steps > 5]) if (steps > 5).any() else 40, text

    def running(t, scroll):
        if not known:
            return True
        view, pitch, _ = on_screen(t, scroll)
        return len(view) * pitch > .3 * height

    def about(t):
        near = [(r[3] or 0, r[4]) for r in rows if t - 6_000 < r[0] <= t]
        if not known or not near:
            return ""
        scroll, looks = near[-1][0], [g for _, g in near if g is not None]
        y = scroll + (np.clip(np.median(looks) - 140, 60, height - 60) if looks else height * .42)
        view, pitch, text = on_screen(t, scroll)
        if not len(view):
            return ""
        line = view[np.argmin(np.abs(view[:, :2].mean(axis=1) - y))]
        found = chapters[sum(t >= q for q in turned)][0]
        k = int(np.flatnonzero(found[:, 3] == line[3])[0])
        first = k
        while first and 0 < found[first, 0] - found[first - 1, 0] < 1.25 * pitch:      # a bigger step: another paragraph
            first -= 1
        return _sentence(text, int(line[3]), int(found[first, 3]))

    voice = [(t, '"on":true' in v.replace(" ", "")) for t, v in conn.execute(
        "SELECT t_ms, COALESCE(value, '') FROM events WHERE session_id = ? AND kind = 'tts' ORDER BY t_ms", (sid,))]
    r, upcoming = Rhythm(), rows[0][0]
    for t, x, ear, scroll, _ in rows:
        r.eye(t, x, ear)
        if t >= upcoming:
            upcoming = t + 1_000
            r.step(t, running(t, scroll or 0), not ([on for at, on in voice if at <= t] or [False])[-1])
    return r, [(a, b, about(a)) for a, b in r.stops], rows[-1][0]


def backfill(conn, user_id, most=8):
    """The latest readings from before this file existed: work out their rhythm once."""
    for sid, in conn.execute("""SELECT session_id FROM (SELECT s.session_id FROM sessions s JOIN session_summary m USING(session_id)
            WHERE s.user_id = ? AND s.ended_at IS NOT NULL AND m.duration_s > 60 AND m.face_rate > .5
            ORDER BY s.session_id DESC LIMIT ?) AS latest WHERE NOT EXISTS
              (SELECT 1 FROM events e WHERE e.session_id = latest.session_id AND e.kind = 'rhythm')""", (user_id, most)).fetchall():
        r, stops, end = replay(conn, sid)
        rows = [(sid, a, "stop", json.dumps({"s": round((b - a) / 1000, 1), "say": say, "later": True})) for a, b, say in stops]
        rows.append((sid, end, "rhythm", r.verdict(end) if r else json.dumps({"seen": False, "halves": []})))
        # the app may be doing the same in the background: whoever is second writes nothing
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute("SELECT 1 FROM events WHERE session_id = ? AND kind = 'rhythm'", (sid,)).fetchone():
            conn.executemany("INSERT INTO events VALUES (?,?,?,?)", rows)
        conn.commit()
