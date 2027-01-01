"""
Where your focus went: the part of the profile page about leaving the text.

Three things, and they are not the same:
  the strip      how much of every half minute the eyes went line by line (rhythm.py).
                 It shows THAT the eyes left the lines and about where, never why
  the daydreams  caught by the reader with the D key. Only here is it KNOWN that it was a
                 daydream, and only here is the word known that set it off
  the skips      parts that were passed over and have not been read since

The catches are also what a model could learn from one day: the minute before each of
them is an example of drifting, labelled by the only person who can know it.
"""
import datetime
import html
import json
import re
from collections import Counter
from urllib.parse import urlparse

from recorder import rhythm, words
from recorder.theme import ICONS

LONG_S = 5              # a shorter stop is a glance, not worth a line
PATTERN = 8             # with fewer catches than this, "how often was it a word" is a coin toss
COLUMNS = 48            # more than this and the columns get too thin to point at
WAS = {"wandered": "you said your mind wandered", "thinking": "you said you were thinking about it", "unsure": "you weren’t sure"}


def name(source):
    """A readable name from an address or a file name."""
    tail = re.sub(r"[?#].*$", "", source or "").rstrip("/").rsplit("/", 1)[-1]
    tail = re.sub(r"\.(html?|md|txt|pdf|adaptive)+$", "", tail)
    return re.sub(r"[-_]+", " ", tail).strip().capitalize() or urlparse(source or "").netloc or "A text"


def day(when):
    d = datetime.datetime.fromisoformat(when).astimezone()
    return f"{d:%b} {d.day}"


def clock(ms):
    return f"{int(ms // 60_000)}:{int(ms // 1000 % 60):02d}"


def _events(conn, uid, kind):
    """[(session, when in the reading, what, date, text)] of one kind, oldest first."""
    out = []
    for sid, t, value, when, text in conn.execute("""SELECT e.session_id, e.t_ms, e.value, s.started_at, s.text_source
            FROM events e JOIN sessions s USING(session_id) WHERE s.user_id = ? AND e.kind = ?
            ORDER BY e.session_id, e.t_ms, e.rowid""", (uid, kind)):
        try:
            out.append((sid, t, json.loads(value), when, text))
        except (TypeError, ValueError):
            continue
    return out


def readings(conn, uid, most=5):
    """The latest readings in which the line rhythm could be seen, newest first."""
    out = []
    for sid, _, v, when, text in _events(conn, uid, "rhythm")[::-1]:
        known = [h for h in v.get("halves", []) if h is not None]
        if v.get("seen") and len(known) >= 2:
            out.append({"sid": sid, "day": day(when), "name": name(text), "halves": v["halves"],
                        "share": sum(known) / len(known), "places": [], "voice": v.get("voice", 0)})
        if len(out) == most:
            break
    by = {r["sid"]: r for r in out}
    said = {(sid, v.get("say")): v.get("was") for sid, _, v, *_ in _events(conn, uid, "stopwas")}
    for sid, t, v, *_ in _events(conn, uid, "stop"):
        if sid in by and v["s"] >= LONG_S:
            by[sid]["places"].append({"t": t, "s": v["s"], "say": v.get("say") or "", "was": said.get((sid, v.get("say")))})
    for r in out:                                       # the longest ones, in the order they happened
        r["more"] = max(0, len(r["places"]) - 4)
        r["places"] = sorted(sorted(r["places"], key=lambda p: -p["s"])[:4], key=lambda p: p["t"])
    for sid, t, v, *_ in _events(conn, uid, "wander"):
        if sid in by:
            by[sid]["places"].append({"t": t, "caught": True, "say": v.get("say") or "", "word": v.get("word"), "set_off": v.get("set_off")})
    with_voice = {sid: v.get("share") for sid, _, v, *_ in _events(conn, uid, "followed")}
    for r in out:
        r["places"].sort(key=lambda p: p["t"])
        r["followed"] = with_voice.get(r["sid"])
    return out


def _wrap(halves, k):
    """k half minutes in one column, if the reading was very long."""
    out = []
    for i in range(0, len(halves), k):
        got = [h for h in halves[i:i + k] if h is not None]
        out.append(sum(got) / len(got) if got else None)
    return out


def strip(r, slots, k, opened):
    """One reading: a column per half minute, and a number under it where the eyes left the lines."""
    step, cols, marks, rows, n = 30 * k, "", "", "", 0
    for i, h in enumerate(_wrap(r["halves"], k)):
        when = f"{clock(i * step * 1000)} to {clock((i + 1) * step * 1000)}"
        cols += (f"<span data-tip='{when}: {h:.0%} line by line'><i style='height:{max(3, round(h * 100))}%'></i></span>" if h is not None
                 else f"<span data-tip='{when}: nothing to judge'></span>")
    last = -9.0
    for p in r["places"]:
        at = max(last + 2.7, 100 * p["t"] / (slots * step * 1000))      # numbers never on top of each other
        last = at
        said = p["say"].rstrip(" …")
        say = f"around <q>{html.escape(said)}{'' if said[-1:] in '.!?' else ' …'}</q>" if said else ""
        if p.get("caught"):
            tag = ICONS["cloud"]
            about = (f"at <b>{html.escape(p['word'])}</b>" if p["word"] else "")
            tail = {True: ", which set it off", False: ", something else set it off"}.get(p["set_off"], "")
            text = f"<b>{clock(p['t'])}</b> You caught a daydream {about}{tail}"
        else:
            n += 1
            tag, text = str(n), f"<b>{clock(p['t'])}</b> for {p['s']:.0f} seconds, {say or 'place unknown'}" + (f" <em>{WAS[p['was']]}</em>" if p.get("was") in WAS else "")
        marks += f"<span class='at' style='left:{min(at, 98):.1f}%'>{tag}</span>"
        rows += f"<li><span class='at'>{tag}</span><div>{text}</div></li>"
    if r["more"]:
        rows += f"<li><span></span><div class='txt'>and {r['more']} shorter</div></li>"
    found = f"{n + r['more']} place{'s' if n + r['more'] != 1 else ''} where your eyes left the lines" if n else "Your eyes never left the lines for long"
    if not n and r["voice"] > .5:                        # with the voice on, another question is asked (follow.py)
        found = "Read with the voice" + (f": your eyes were with it {r['followed']:.0%} of the time" if r["followed"] is not None else "")
    places = (f"<details class='more'{' open' if opened else ''}><summary>{found}</summary><ul class='places'>{rows}</ul></details>" if rows
              else f"<p class='txt'>{found}.</p>")
    label = f"{r['name']}, {r['day']}: line by line {r['share']:.0%} of the time"
    return (f"<div class='reading'><div class='who'><b>{html.escape(r['name'])}</b><span>{r['day']} · {r['share']:.0%} line by line</span></div>"
            f"<div class='strip' role='img' aria-label='{html.escape(label, quote=True)}'><div class='cols' style='--n:{slots}'>{cols}</div>"
            f"{_axis(slots, k)}<div class='marks'>{marks}</div></div>{places}</div>")


def _axis(slots, k):
    """Minutes under the columns: the same scale for every reading, so that they can be compared."""
    total = slots * k / 2
    every = next(m for m in (1, 2, 5, 10, 20, 30, 60) if total / m <= 7 or m == 60)
    return "<div class='axis' aria-hidden='true'>" + "".join(
        f"<span style='left:{100 * m / total:.2f}%'>{m}{' min' if m else ''}</span>" for m in range(0, int(total) + 1, every)) + "</div>"


def _strips(rs):
    longest = max(len(r["halves"]) for r in rs)
    k = -(-longest // COLUMNS)
    slots = -(-longest // k)
    now = rs[0]
    numbers = "".join(f"<tr><td>{html.escape(r['name'])}, {r['day']}</td><td>"
                      + " · ".join("–" if h is None else f"{h:.0%}" for h in r["halves"]) + "</td></tr>" for r in rs)
    return (f"<p>In your last reading your eyes went line by line <b>{now['share']:.0%}</b> of the time.</p>"
            f"<p class='caveat'>Each column is {'half a minute' if k == 1 else f'{k / 2:g} minutes'}. Full height: line by line the whole time. "
            "No column: a picture, code, a note, or you had looked away.</p>"
            + "".join(strip(r, slots, k, i == 0) for i, r in enumerate(rs))
            + "<p class='caveat'>This shows <i>that</i> your eyes left the lines, not why. A daydream, a hard sentence and a look at the keyboard "
              "look the same to a camera. And a mind that wanders while the eyes keep moving doesn’t show at all. Only you know, "
              "and that is what the <b>Daydream</b> button is for.</p>"
            + f"<details class='more'><summary>The numbers in a table</summary><div class='wide'><table><tr><th>reading</th><th>per half minute</th></tr>{numbers}</table></div></details>")


def _caught(conn, uid):
    """The daydreams the reader caught: with the word, and how often a word did it."""
    got = _events(conn, uid, "wander")
    out = "<h3>Daydreams you caught</h3>"
    if not got:
        return out + ("<p class='caveat'>None yet. When you notice your mind was somewhere else, press <b>D</b> or tap Daydream, and tap the last "
                      "word you remember. It brings you back to that sentence, and the words that set your mind off collect here.</p>")
    knows = [v for _, _, v, *_ in got if v.get("set_off") is not None]
    yes = [v for v in knows if v["set_off"]]
    out += f"<p>You caught yourself <b>{len(got)}</b> time{'s' if len(got) != 1 else ''}. "
    if len(knows) >= PATTERN:
        out += f"A word in the text set it off <b>{len(yes)} of {len(knows)}</b> times."
        often = [(w, n) for w, n in Counter(words.clean(v["word"]) for v in yes if v.get("word")).most_common(5) if n > 1 and w]
        if often:
            out += " More than once: " + ", ".join(f"<b>{html.escape(w)}</b> ({n})" for w, n in often) + "."
    else:
        left = PATTERN - len(knows)
        out += f"After {left} more with a yes or no, this page can say how often a word in the text does it."
    out += "</p><table>" + "".join(
        f"<tr><td class='txt'>{day(when)}</td><td><b>{html.escape(v.get('word') or '–')}</b></td><td>"
        + {True: "set it off", False: "something else did"}.get(v.get("set_off"), "") + f"</td><td class='txt'>{html.escape(v.get('say') or '')}</td></tr>"
        for _, _, v, when, _ in got[::-1][:8]) + "</table>"
    kept = [(v["thought"], when) for _, _, v, when, _ in got[::-1] if v.get("thought")]
    if kept:
        out += "<h3>Parked thoughts</h3>" + "".join(f"<div class='note'><b>{html.escape(t)}</b><em>{day(when)}</em></div>" for t, when in kept[:6])
    return out


def _skipped(conn, uid):
    """Parts that were passed over and not read since, newest first."""
    latest = {}
    for _, _, v, when, text in _events(conn, uid, "skip"):
        if v.get("opening"):
            latest.pop(v["opening"], None)
            latest[v["opening"]] = (v["did"], when, text)
    open_ = [(o, when, text) for o, (did, when, text) in latest.items() if did == "passed"][::-1]
    if not open_:
        return ""
    return ("<h3>Skipped, and not read since</h3>" + "".join(
        f"<div class='note'><b>{html.escape(o)} …</b><em>{html.escape(name(text))}, {day(when)}</em></div>" for o, when, text in open_[:5])
        + (f"<p class='caveat'>And {len(open_) - 5} more.</p>" if len(open_) > 5 else ""))


def section(conn, uid, look_back=8):
    """Everything under “Where your focus went”. look_back: how many older readings may be worked out now."""
    if look_back:
        rhythm.backfill(conn, uid, look_back)
    rs = readings(conn, uid)
    return ((_strips(rs) if rs else "<p class='caveat'>Nothing yet. This needs a reading of a few minutes with the camera on.</p>")
            + _caught(conn, uid) + _skipped(conn, uid))


CSS = """
.reading { margin:22px 0 4px; } .reading .who { display:flex; justify-content:space-between; gap:16px; margin-bottom:8px; } .reading .who b { font-weight:500; }
.reading .who span { color:var(--ink-muted); white-space:nowrap; font-variant-numeric:tabular-nums; }
.cols { display:flex; gap:2px; height:64px; border-bottom:1px solid var(--line-strong); }
.cols > span { position:relative; flex:0 0 calc((100% - (var(--n) - 1) * 2px) / var(--n)); display:flex; align-items:flex-end; }
.cols i { display:block; width:100%; background:var(--accent); border-radius:3px 3px 0 0; } .cols > span:hover { background:var(--sunken); }
.cols > span:hover::after { content:attr(data-tip); position:absolute; left:50%; bottom:calc(100% + 6px); transform:translateX(-50%); z-index:2; padding:5px 10px; border-radius:8px;
   background:var(--nudge-bg); color:var(--nudge-ink); font-size:14px; white-space:nowrap; pointer-events:none; }
.cols > span:nth-child(-n+4):hover::after { left:0; transform:none; }
.marks { position:relative; } .marks:not(:empty) { height:30px; } .marks .at { position:absolute; top:2px; transform:translateX(-50%); }
.at { display:inline-grid; place-items:center; width:22px; height:22px; border-radius:50%; border:1.5px solid var(--skip-edge); color:var(--skip-ink); font-size:13px; font-weight:600; flex:none; }
.at svg { width:15px; height:15px; } .axis { position:relative; height:24px; padding-top:2px; color:var(--ink-muted); font-size:13px; } .axis span { position:absolute; } .axis span:not(:first-child) { transform:translateX(-50%); }
.reading > details.more summary { padding:4px 0; } .reading > details.more { margin:0; } .reading > .txt { margin:0; }
.places { list-style:none; margin:6px 0 0; padding:0; } .places li { display:flex; gap:12px; padding:7px 0; } .places q { quotes:"\\201c" "\\201d"; } .places em { color:var(--ink-muted); font-style:normal; display:block; }
"""
