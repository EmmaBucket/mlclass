"""
Calibration: the missing step between 'where the iris sits in the eye' (norm_x/y)
and 'which pixel on the screen' (gaze_x/y).

The old recorder assumed screen_x = norm_x * SCREEN_W -- as if an iris at the far
left corner of the eye means looking at the far left of the monitor. It doesn't:
eyes rotate only a few degrees to cross a screen, heads sit off-centre, and every
face is shaped differently. That assumption is why 95% of your recorded frames
landed off-screen.

Instead: show 9 dots, one at a time. The user looks at each, we record norm_x/y,
and we fit a small polynomial mapping norm -> pixels FOR THIS USER, THIS SITTING.
The mapping is stored with the session, because it is only valid for that sitting.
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
