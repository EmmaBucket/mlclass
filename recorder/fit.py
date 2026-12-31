"""
Find my fit: which spacing does THIS reader read best with?

People differ. In two studies the best and worst font for the same person were far apart in
speed with no loss of understanding, and no single setting won for everyone (Wallace et al.
2022; Day et al. 2024). What people say is easiest is often not what they read fastest
(Dyson & Kipping 1998), so both are asked, and the reader decides.

Six short passages, three layouts, two passages each. The three layouts go from tight to
airy, the same idea as the Compact / Open / Relaxed themes of Cai et al. (2023). Over three
rounds every passage is read once in every layout, so an easy passage cannot make a layout win.

One round is a hint, not an answer: in simulation it picks the true best about half the time
(guessing gets a third). So the result is pulled towards "no difference" until the numbers are
strong, and the page says "too close to call" whenever it is.
"""
import random
from datetime import datetime, timezone

import numpy as np

LAYOUTS = {
    "compact": {"name": "Compact", "size": 20, "lead": 1.55, "wsp": .06, "lsp": 0, "measure": 66},
    "open": {"name": "Open", "size": 22, "lead": 1.9, "wsp": .16, "lsp": 0, "measure": 62},
    "relaxed": {"name": "Relaxed", "size": 24, "lead": 2.05, "wsp": .26, "lsp": .03, "measure": 50}}
NAMES = list(LAYOUTS)
REAL, NOISE = .06, .12        # how much layouts, and single readings, vary within a person (log speed)
SURE = .8

# text, question, answers (the first is right; the page shuffles them)
PASSAGES = [
    ("A honeybee that finds good flowers flies home and dances. She walks in a straight line while shaking her "
     "body, then circles back and starts again. The direction of the line tells the other bees which way to fly, "
     "measured from the sun. The length of the shaking tells them how far to go. The hive is dark, so the others "
     "cannot see the dance. They follow it by touch, crowding close with their antennae.",
     "What does the length of the shaking tell the other bees?", ["How far to fly", "How many flowers there are", "What time to leave"]),
    ("The sea rises and falls because of the moon. The moon pulls on the water, and the water nearest to it "
     "bulges a little towards it. A second bulge forms on the far side of the Earth. As the Earth turns, each "
     "coast passes through both bulges, so most beaches see two high tides a day. When the sun and the moon pull "
     "along the same line, the tides grow larger. This happens at every new moon and every full moon.",
     "When are the tides largest?", ["At new moon and full moon", "In the middle of summer", "Whenever it is windy"]),
    ("Bread rises because of something alive. Yeast is a tiny fungus, too small to see one by one. Mixed into warm, "
     "wet dough, it feeds on sugar and gives off gas. The gas cannot escape, because kneading has turned the flour "
     "into a stretchy net that holds it in. Slowly the dough swells. In the oven the bubbles grow larger, and then "
     "the heat stops the yeast and sets the bread around the holes it left.",
     "What keeps the gas inside the dough?", ["A stretchy net made by kneading", "The crust on the outside", "The salt in the mix"]),
    ("Before clocks were common at sea, sailors struggled to know how far east or west they were. The sun could tell "
     "them the local time, but they also needed the time back home. The difference between the two gave their "
     "position. Ordinary clocks failed, because a rolling ship and changing weather upset them. In the eighteenth "
     "century a carpenter named John Harrison spent decades building a clock that kept good time on a long voyage.",
     "Why did ordinary clocks fail at sea?", ["The rolling ship and the weather upset them", "They were too heavy to carry", "Salt water covered the numbers"]),
    ("In autumn many leaves turn yellow, and the yellow was there all along. In summer a leaf is full of a green "
     "substance that catches sunlight and helps to make food. It is so strong that it hides every other colour. When "
     "the days grow short, the tree stops making it, and the green fades away. The yellow underneath can finally be "
     "seen. Reds are different. Many trees make them fresh in the last weeks before the leaves fall.",
     "Why can we see the yellow in autumn?", ["The green that hid it fades", "Cold air paints the leaf", "The leaf fills with water"]),
    ("An octopus has three hearts. Two of them push blood through the gills, where it picks up oxygen. The third sends "
     "it around the rest of the body. The blood is blue, because it carries oxygen with copper and not with iron. "
     "When an octopus swims, the third heart stops beating, so swimming tires it quickly. That may be why it would "
     "rather crawl across the sea floor, feeling its way with arms that can taste what they touch.",
     "Why does swimming tire an octopus?", ["One of its hearts stops beating", "Its arms are too short", "It has to hold its breath"]),
]
SCHEMA = """CREATE TABLE IF NOT EXISTS fit_trials (
    user_id INTEGER NOT NULL REFERENCES users(user_id), round INTEGER NOT NULL, passage INTEGER NOT NULL,
    layout TEXT NOT NULL, words INTEGER, seconds REAL, correct INTEGER, done_at TEXT,
    PRIMARY KEY (user_id, round, passage));"""


def words(i):
    return len(PASSAGES[i][0].split())


def plan(conn, user_id, rng=random):
    """The next round: which passage in which layout, in a fresh order. Each half has all three layouts."""
    conn.executescript(SCHEMA)
    n = conn.execute("SELECT COALESCE(MAX(round), 0) FROM fit_trials WHERE user_id = ?", (user_id,)).fetchone()[0] + 1
    trials = [{"passage": i, "layout": NAMES[(i + n + user_id) % 3]} for i in range(6)]
    halves = [trials[:3], trials[3:]]
    for h in halves + [halves]:
        rng.shuffle(h)
    return {"round": n, "layouts": LAYOUTS,
            "trials": [{**t, "text": PASSAGES[t["passage"]][0], "question": PASSAGES[t["passage"]][1],
                        "answers": rng.sample(PASSAGES[t["passage"]][2], 3)} for h in halves for t in h]}


def save(conn, user_id, rnd, trials):
    """A round counts only when all six are in: half a round would favour some layouts."""
    conn.executescript(SCHEMA)
    if sorted(int(t["passage"]) for t in trials) != list(range(6)) or any(t["layout"] not in LAYOUTS for t in trials):
        raise ValueError("a round has six passages")
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.executemany("INSERT OR REPLACE INTO fit_trials VALUES (?,?,?,?,?,?,?,?)",
                     [(user_id, int(rnd), int(t["passage"]), t["layout"], words(int(t["passage"])), float(t["seconds"]),
                       int(t["answer"] == PASSAGES[int(t["passage"])][2][0]), at) for t in trials])
    conn.commit()


def result(conn, user_id):
    """Speed per layout against this reader's own average, and how sure we can be about the fastest."""
    conn.executescript(SCHEMA)
    rows = [(r, k, np.log(w / s * 60)) for r, k, w, s, ok in conn.execute(
                "SELECT round, layout, words, seconds, correct FROM fit_trials WHERE user_id = ?", (user_id,))
            if s and ok and 60 <= w / s * 60 <= 700]           # a wrong answer or an impossible speed is not reading
    if len(rows) < 4 or len({k for _, k, _ in rows}) < 3:
        return None
    day = {r: np.mean([v for q, _, v in rows if q == r]) for r, _, _ in rows}      # good and bad days cancel out
    got = {k: [v - day[r] for r, q, v in rows if q == k] for k in NAMES}
    mean, var = {}, {}
    for k, v in got.items():
        noise = NOISE ** 2 / len(v)
        keep = REAL ** 2 / (REAL ** 2 + noise)                 # few readings -> pulled towards "no difference"
        mean[k], var[k] = keep * np.mean(v), keep * noise
    draws = np.random.default_rng(0).normal([mean[k] for k in NAMES], [var[k] ** .5 for k in NAMES], (20000, 3))
    share = np.bincount(draws.argmax(1), minlength=3) / 20000
    best = NAMES[int(share.argmax())]
    return {"rounds": len(day), "best": best, "sure": round(float(share.max()), 2), "clear": bool(share.max() >= SURE),
            "right": len(rows), "wpm": {k: round(float(np.exp(np.mean([v for _, q, v in rows if q == k])))) for k in NAMES}}
