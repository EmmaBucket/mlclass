"""
Where on the page is she reading?

The old answer was a point-in-box test: take this frame's gaze, find the word
whose rectangle contains it. That throws away two things we actually have.

    1. The frames around it. One frame of webcam gaze carries about 2-3 lines of
       vertical noise -- measured on this reader's own sessions, the iris centre
       wobbles 0.009-0.015 of an eye width between frames while she holds still,
       and one line of text is only 0.005 of an eye width of iris travel. A line
       of text is *smaller than the measurement noise*. No single frame can name
       a line, however clever the model downstream.

    2. The shape of reading. Eyes do not wander over a page at random: they step
       rightward along a line in short hops, occasionally jump back a word or
       two, and then sweep far left and down exactly one line. That pattern is
       strong information about *when a line changed*, and it lives in the
       horizontal signal, which is not where the noise hurts most.

So this module stops asking "which word is under this pixel" and starts asking
"which path through the lines of this page best explains the whole sequence".
It pools frames into fixations (cutting the per-frame noise by about sqrt(n)),
then runs Viterbi over the lines of the page with reading-shaped transitions.

Nothing here is trained. It needs no data: the word boxes are already known,
and the dynamics are a property of reading, not of this reader.

Honesty about what this can and cannot be checked against: with no ground truth
for where she was really looking, these functions can be shown to be
self-consistent and physically plausible, not correct. `offset` in particular is
a free parameter, so it will always find *some* alignment. The read-along's
spoken word index is the ground truth that settles it -- see log_spoken_word in
adapt.py, which records it from now on.
"""
import numpy as np


# --------------------------------------------------------------- page geometry
def lines_from_words(word_map):
    """Group a page's word boxes into lines, top to bottom.

    Words on a line share a `top` to within a pixel or two, so cluster on it
    rather than assuming a fixed line height -- headings, code blocks and the
    reading-mode type scale all break a fixed height.
    """
    if not word_map:
        return []
    order = sorted(range(len(word_map)), key=lambda i: (word_map[i]["top"], word_map[i]["left"]))
    heights = [w["bottom"] - w["top"] for w in word_map if w["bottom"] > w["top"]]
    tol = max(np.median(heights) * 0.5, 3.0) if heights else 6.0

    lines, cur = [], [order[0]]
    for i in order[1:]:
        if abs(word_map[i]["top"] - word_map[cur[-1]]["top"]) <= tol:
            cur.append(i)
        else:
            lines.append(cur)
            cur = [i]
    lines.append(cur)

    out = []
    for members in lines:
        boxes = [word_map[i] for i in members]
        out.append({
            "words": sorted(members, key=lambda i: word_map[i]["left"]),
            "center_y": float(np.median([(b["top"] + b["bottom"]) / 2 for b in boxes])),
            "left": float(min(b["left"] for b in boxes)),
            "right": float(max(b["right"] for b in boxes)),
            "height": float(np.median([b["bottom"] - b["top"] for b in boxes])),
        })
    return out


# ------------------------------------------------------------------- fixations
def fixations(t_ms, gx, gy, min_ms=80.0, max_gap_ms=200.0):
    """Pool frames into fixations, splitting where the eye actually moved.

    The threshold is a multiple of *this run's own* median frame-to-frame step,
    never a constant. An absolute pixel threshold has gone wrong twice in this
    project (blink detection, attention), for the same reason both times: what
    counts as "a lot of movement" depends on the person, the camera and the
    seating, so it has to be learned from the signal in front of us.
    """
    t_ms, gx, gy = np.asarray(t_ms, float), np.asarray(gx, float), np.asarray(gy, float)
    if len(t_ms) < 3:
        return []

    step = np.hypot(np.diff(gx), np.diff(gy))
    quiet = np.median(step)                     # typical hop while holding still
    cut = max(quiet * 2.5, 1e-6)                # a saccade is several hops' worth

    out, start = [], 0
    for i in range(1, len(t_ms)):
        broke = step[i - 1] > cut or (t_ms[i] - t_ms[i - 1]) > max_gap_ms
        last = i == len(t_ms) - 1
        if broke or last:
            end = i if last else i
            n = end - start
            dur = t_ms[end - 1] - t_ms[start] if n > 1 else 0.0
            if n >= 2 and dur >= min_ms:
                out.append({
                    "t0": float(t_ms[start]), "t1": float(t_ms[end - 1]),
                    "x": float(np.median(gx[start:end])),
                    "y": float(np.median(gy[start:end])),
                    "n": int(n),
                    "i0": start, "i1": end,
                })
            start = i
    return out


def pooled_sigma(sigma_frame, n, rho=0.37):
    """Noise left after averaging n frames of a fixation.

    Not sigma/sqrt(n): consecutive frames are correlated (measured lag-1 ~0.37
    on this reader's sessions), so the effective sample size is smaller than the
    frame count. Pretending otherwise would make the decoder overconfident --
    it would trust a long fixation far more than it has earned.
    """
    eff = n / (1.0 + 2.0 * rho)
    return sigma_frame / np.sqrt(max(eff, 1.0))


# ------------------------------------------------------------------ the decoder
def decode_lines(fixs, lines, sigma_frame, offsets=None, stay_bonus=0.0):
    """Viterbi over the page's lines. Returns a line index per fixation.

    Emission: how far this fixation's y sits from a line's centre, in units of
    the noise left after pooling that fixation's frames.

    Transition: the shape of reading. Staying on a line is ordinary; moving down
    one is ordinary; sweeping back to the far left while moving down one is the
    *most* ordinary thing of all, and it is the move that tells us a line ended.
    Jumping several lines is possible but unlikely; jumping backwards up the page
    happens, but less often.
    """
    if not fixs or not lines:
        return [], None, float("-inf")

    centers = np.array([l["center_y"] for l in lines])
    pitch = np.median(np.diff(centers)) if len(centers) > 1 else (lines[0]["height"] or 20.0)
    pitch = float(abs(pitch)) or 20.0
    width = max(np.median([l["right"] - l["left"] for l in lines]), 1.0)

    if offsets is None:                       # search a constant vertical offset
        span = 3 * pitch                      # calibration drift of a few lines
        offsets = np.arange(-span, span + 1, max(pitch / 4, 2.0))

    best = (None, None, float("-inf"))
    for off in offsets:
        ys = np.array([f["y"] - off for f in fixs])
        sig = np.array([max(pooled_sigma(sigma_frame, f["n"]), pitch * 0.15) for f in fixs])

        # emission log-likelihood, fixations x lines
        z = (ys[:, None] - centers[None, :]) / sig[:, None]
        emit = -0.5 * z ** 2 - np.log(sig[:, None])

        # How wide is each line? A page of prose is ragged: last lines of
        # paragraphs are short, headings are short, code lines vary. That
        # raggedness is the only thing that breaks the aliasing -- a grid of
        # equally spaced lines read through noise bigger than the spacing fixes
        # the path's *shape* but leaves its *offset* ambiguous by whole lines.
        # A fixation far to the right cannot belong to a line that ends early,
        # so horizontal extent anchors what vertical position cannot.
        xs = np.array([f["x"] for f in fixs])
        lefts = np.array([l["left"] for l in lines])
        rights = np.array([l["right"] for l in lines])
        sig_x = np.array([max(pooled_sigma(sigma_frame, f["n"]), 8.0) for f in fixs])[:, None]
        outside = np.maximum.reduce([lefts[None, :] - xs[:, None],
                                     xs[:, None] - rights[None, :],
                                     np.zeros((len(fixs), len(lines)))])
        emit = emit - 0.5 * (outside / sig_x) ** 2

        T = len(fixs)
        score = emit[0].copy()
        back = np.zeros((T, len(lines)), dtype=int)
        for k in range(1, T):
            dx = fixs[k]["x"] - fixs[k - 1]["x"]
            swept = dx < -0.25 * width            # a big jump leftward
            advanced = dx > 0                     # moved on along a line

            step = np.arange(len(lines))[None, :] - np.arange(len(lines))[:, None]
            logp = np.full(step.shape, -9.0)                   # anything else: rare
            logp[step == 0] = -0.5 + (stay_bonus if advanced else 0.0)
            logp[step == 1] = -0.9 + (2.2 if swept else -0.4)  # the return sweep
            logp[step == 2] = -3.5
            logp[(step < 0) & (step >= -2)] = -3.0             # looking back up
            if swept:
                logp[step == 0] -= 1.5          # a sweep that stays put is odd

            cand = score[:, None] + logp
            back[k] = np.argmax(cand, axis=0)
            score = emit[k] + cand[back[k], np.arange(len(lines))]

        end = int(np.argmax(score))
        total = float(score[end])
        if total > best[2]:
            path = [end]
            for k in range(T - 1, 0, -1):
                path.append(int(back[k][path[-1]]))
            best = (path[::-1], float(off), total)
    return best


def word_at(line, x, word_map):
    """Nearest word along a decoded line. The line is the hard part; once it is
    settled, horizontal position is the easy direction -- it carries less noise
    relative to a word's width than vertical does relative to a line's height."""
    if not line["words"]:
        return None
    centers = np.array([(word_map[i]["left"] + word_map[i]["right"]) / 2 for i in line["words"]])
    return int(line["words"][int(np.argmin(np.abs(centers - x)))])


def locate(t_ms, gx, gy, word_map, sigma_frame):
    """The whole pipeline: frames in, (fixation, line, word) out."""
    lines = lines_from_words(word_map)
    fixs = fixations(t_ms, gx, gy)
    path, offset, _ = decode_lines(fixs, lines, sigma_frame)
    out = []
    for f, li in zip(fixs, path or []):
        out.append({**f, "line": li, "word": word_at(lines[li], f["x"], word_map)})
    return out, lines, offset
