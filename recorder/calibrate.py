"""
Calibration: the missing step between 'where the iris sits in the eye' (norm_x/y)
and 'which pixel on the screen' (gaze_x/y).

The old recorder assumed screen_x = norm_x * SCREEN_W -- as if an iris at the far
left corner of the eye means looking at the far left of the monitor. It doesn't:
eyes rotate only a few degrees to cross a screen, heads sit off-centre, and every
face is shaped differently. That assumption is why 95% of your recorded frames
landed off-screen.

Instead: show the reader where to look, record what their eyes do, and fit a small
mapping FOR THIS READER, THIS SITTING. The first version used nine still dots
(`fit`, kept for the sessions that have them). Since v32 a dot moves along
lines and is followed (`fit_follow`). The mapping is stored with the session.
"""
import numpy as np


def design_matrix(nx, ny):
    """Quadratic terms: enough to bend the mapping, few enough to fit from 9 dots."""
    nx, ny = np.asarray(nx, float), np.asarray(ny, float)
    return np.column_stack([np.ones_like(nx), nx, ny, nx * ny, nx**2, ny**2])


def _steady_matrix(norm, mu, sd):
    z = (np.atleast_2d(np.asarray(norm, float)) - mu) / sd
    return np.column_stack([np.ones(len(z)), z, z[:, 0] * z[:, 1], z**2 - 1])


def fit(norm_xy, screen_xy):
    """The mapping, fitted so that one missed dot cannot ruin it.

    Plain least squares gives nine dots six free coefficients, so a single glance
    away bends the whole screen. Two changes: the bending terms have to earn their
    size (ridge), and a dot far from where the others say it should be counts for
    less each round. In a simulation with this reader's measured noise, one missed
    dot cost 149 px before and 79 px now; two cost 239 and 114.

    Returns (mapping, error). The error is over the dots that were kept, and still
    measured on the dots it was fitted to, so it is optimistic. The raw dots are
    kept in the mapping: with them the honest version -- leave one dot out, predict
    it, repeat -- can be worked out for any stored session."""
    N, S = np.asarray(norm_xy, float), np.asarray(screen_xy, float)
    mu, sd = N.mean(0), N.std(0) + 1e-9
    A, ridge, w = _steady_matrix(N, mu, sd), np.diag([0, .05, .05, 1, 1, 1]), np.ones(len(N))
    for _ in range(6):
        C = np.linalg.solve(A.T @ (A * w[:, None]) + ridge, A.T @ (S * w[:, None]))
        e = np.linalg.norm(A @ C - S, axis=1)
        w = np.minimum(1, 1.5 * (np.median(e) + 1e-9) / np.maximum(e, 1e-9))
    kept = w > 0.5
    err = float(e[kept].mean() if (~kept).sum() <= 2 else e.mean())     # more than two gone: it failed
    return {"kind": "steady", "mu": mu.tolist(), "sd": sd.tolist(), "coef": C.tolist(),
            "missed": int((~kept).sum()), "dots": np.column_stack([N, S]).tolist()}, err


def fit_plain(norm_xy, screen_xy):
    """Least squares from observed iris positions to known dot positions.

    Returns (mapping_dict, mean_pixel_error). The error is your honesty number:
    if it is 120 px, word-level gaze is fiction and you should trust line-level only.
    """
    A = design_matrix(*np.asarray(norm_xy, float).T)
    S = np.asarray(screen_xy, float)
    coef, *_ = np.linalg.lstsq(A, S, rcond=None)
    err = float(np.linalg.norm(A @ coef - S, axis=1).mean())
    return {"kind": "poly2", "coef": coef.tolist()}, err


# ------------------------------------------------- follow the dot (since v32)
# Nine dots gave nine measurements, and one glance away spoiled a ninth of them. A dot
# that MOVES gives hundreds, and shows by itself whether it was followed: eyes that
# follow move the way it moves (pursuit calibration, Pfeuffer et al. 2013). It travels
# along lines, because that is what the eyes will do next.
#
# Four numbers are read from the eyes: where the iris sits between the corners (side, drop),
# how far the lids are open (the upper one sinks with the gaze), and how far the head is turned.
# Until v33 several sets were tried and the one that did best on lines left out was taken.
# With a handful of lines that choice is a coin toss: on both real calibrations so far it
# passed over this full set, which was best on the dots it had not seen (31 December 2026:
# up and down 47 px off instead of 89, and 119 instead of 173). In 17 minutes of real reading
# the turn put the eyes inside the text column 85% of the time, without it 58%.
#
# How far the head NODS is recorded but may not be used. While following the dot the head
# sinks a little with every line, so the nod looks like the best clue of all; while reading
# it does not. On the first real reading it made up and down 226 px off instead of 89.
EYES = ("iris_side", "iris_drop", "lid_gap", "head_turn")
HEIGHT = ("iris_drop", "lid_gap")       # up and down: only what has a reason to know it. The head turns a little
#   while the dot goes down, a different way every time, and that taught the height nonsense: on the three
#   real calibrations so far, a line kept out of the learning was 194, 103 and 80 px off with all four
#   numbers, and 149, 52 and 72 px with these two.
AXES = {"across": EYES, "down": HEIGHT}
USED = sorted({*EYES, "head_nod", "norm_x", "norm_y"})       # what is kept, to test better methods on later
FOLLOWED = 0.8                       # how alike eye and dot must move for a line to count
ACROSS_MS, DOWN_MS = 250, 900        # reading jumps across often, but stays on a line for seconds


def _columns(F, names):
    """The numbers of one set as a matrix. F: {name: array}."""
    return np.column_stack([np.asarray(F[n], float) for n in names])


def _bend(Z):
    return np.column_stack([np.ones(len(Z)), Z, Z[:, 0] ** 2 - 1, Z[:, 0] * Z[:, 1]])


def _learn(X, y):
    """Ridge regression in which far-off frames (a blink, a glance away) count for less."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A, w = _bend((X - mu) / sd), np.ones(len(X))
    ridge = np.diag([0] + [.01] * X.shape[1] + [.05, .05]) * len(X)
    for _ in range(6):
        c = np.linalg.solve(A.T @ (A * w[:, None]) + ridge, A.T @ (y * w))
        e = np.abs(A @ c - y)
        w = np.minimum(1, 1.5 * (np.median(e) + 1e-9) / np.maximum(e, 1e-9))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": c.tolist()}


def _predict(m, X):
    return _bend((np.atleast_2d(X) - m["mu"]) / m["sd"]) @ np.array(m["coef"])


def followed(side, x):
    """1 = the eyes moved exactly as the dot did. (The camera picture is not mirrored, so
    looking right moves the iris left: the raw correlation is negative.)"""
    return 0.0 if len(x) < 20 or np.std(side) == 0 else float(-np.corrcoef(side, x)[0, 1])


def _late(t, F, x, line):
    """How many ms the eye picture runs behind the dot (eye, camera and screen together). The
    dot goes to and fro: with the wrong lag the way there and the way back lie apart, so the
    lines are judged together, each two neighbours as a pair."""
    side, ks = np.asarray(F["iris_side"]), np.unique(line)

    def match(lag):
        was = {k: np.interp(t[line == k] - lag, t[line == k], x[line == k]) for k in ks}
        return np.mean([followed(np.concatenate([side[line == k] for k in p]), np.concatenate([was[k] for k in p]))
                        for p in (list(zip(ks, ks[1:])) or [ks])])
    return int(max(range(0, 401, 25), key=match))


def fit_follow(t, F, x, y, line, check):
    """t: ms, F: {name: values}, x/y: where the dot was, line: which line it was on.
    check: [(x, y, F)] still dots elsewhere. In the end they teach as well. The error is measured
    with each of them in turn kept out: learned from the lines and the other dots, tried on the
    one it has never seen. So it is honest, and it is about the mapping that reading really gets."""
    t, x, y, line = (np.asarray(v, float) for v in (t, x, y, line))
    F = {k: np.asarray(F[k], float) for k in USED}
    seen = np.all([np.isfinite(v) for v in F.values()], axis=0)      # a frame with an eye missing teaches nothing
    t, x, y, line, F = t[seen], x[seen], y[seen], line[seen], {k: v[seen] for k, v in F.items()}
    late = _late(t, F, x, line)
    x = np.concatenate([np.interp(t[line == k] - late, t[line == k], x[line == k]) for k in np.unique(line)]) \
        if np.all(np.diff(line) >= 0) else x
    out = {"kind": "follow", "late": late}
    for axis, target in (("across", x), ("down", y)):
        out[axis] = {"use": list(AXES[axis]), **_learn(_columns(F, AXES[axis]), target)}

    def taught(dots, a, target, k):
        """Learned from the lines and these dots."""
        return _learn(np.vstack([_columns(F, AXES[a])] + [_columns(C, AXES[a]) for _, _, C in dots]),
                      np.concatenate([target] + [np.full(len(c[2]["iris_side"]), float(c[k])) for c in dots]))
    out["px"] = None
    if check:
        off = {}
        for a, target, k in (("across", x, 0), ("down", y, 1)):
            off[a] = [abs(np.median(_predict(taught(check[:i] + check[i + 1:], a, target, k), _columns(c[2], AXES[a]))) - c[k])
                      for i, c in enumerate(check)]
            out[a].update(taught(check, a, target, k))
        out["px"] = {a: round(float(np.mean(v))) for a, v in off.items()}
    return out, (float(np.hypot(*out["px"].values())) if check else None)


def shift(mapping, check):
    """An earlier calibration in today's seat: move it by what the check dots say.
    The error is measured leaving each dot out of the shift it is judged with."""
    off = np.array([[v - np.median(_predict(mapping[a], _columns(C, mapping[a]["use"]))) for a, v in (("across", cx), ("down", cy))]
                    for cx, cy, C in check])
    left = np.array([np.abs(off[i] - np.median(np.delete(off, i, 0), 0)) for i in range(len(off))]).mean(0)
    new = {**mapping, "px": {"across": round(float(left[0])), "down": round(float(left[1]))}}
    for a, o in zip(("across", "down"), np.median(off, 0)):
        new[a] = {**mapping[a], "coef": [mapping[a]["coef"][0] + float(o)] + mapping[a]["coef"][1:]}
    return new, float(np.hypot(*left))


def look(mapping, f):
    """One frame of features -> (x, y) on the screen, or None if the eyes could not be read."""
    if mapping.get("kind") != "follow":
        return apply(mapping, f["norm_x"], f["norm_y"])[0]
    if any(f.get(k) is None for a in ("across", "down") for k in mapping[a]["use"]):
        return None
    return np.array([_predict(mapping[a], [f[k] for k in mapping[a]["use"]])[0] for a in ("across", "down")])


class Steady:
    """One frame of a webcam is shaky; half a second is not. The median of the last moments,
    short across (the eyes jump along a line) and longer down (they stay on it)."""

    def __init__(self):
        self.last = []

    def __call__(self, t, xy):
        self.last = [r for r in self.last if t - r[0] < DOWN_MS] + [(t, *xy)]
        r = np.array(self.last)
        return float(np.median(r[r[:, 0] > t - ACROSS_MS, 1])), float(np.median(r[:, 2]))


def apply(mapping, nx, ny):
    """norm -> screen pixels using a fitted mapping."""
    coef = np.asarray(mapping["coef"], float)
    if mapping.get("kind") == "steady":
        return _steady_matrix([nx, ny], np.array(mapping["mu"]), np.array(mapping["sd"])) @ coef
    return design_matrix([nx], [ny]) @ coef


def grid_points(screen_w, screen_h, margin=0.12):
    """The 9 dot positions: a 3x3 grid inset from the edges."""
    xs = [margin, 0.5, 1 - margin]
    return [(int(x * screen_w), int(y * screen_h)) for y in xs for x in xs]
