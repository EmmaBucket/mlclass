"""
Your reading account: what the sessions add up to.

Answers the questions Emma asked for -- do tired days read faster or slower?
is there more skipping? which reading mode holds attention longest? -- and is
honest about which numbers are trustworthy (gaze needs good calibration; blink,
lean and frown do not).

    python3 recorder/progress.py            # writes + opens recorder/progress.html
"""
import html as _html
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from recorder import _env  # noqa: E402,F401  -- re-launches in the mlclass env if needed
import os
import json
import statistics
import sys
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recorder import db as _db          # noqa: E402  (its connect() migrates the schema)
from recorder.theme import ICONS, TOKENS  # noqa: E402
from recorder import adapt                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "reading.db")
OUT = os.path.join(HERE, "progress.html")

GOOD_CALIB = 150          # px: above this, gaze-derived numbers are not comparable


def sessions(conn, user_id):
    rows = conn.execute("""
        SELECT s.session_id, s.started_at, s.self_report, s.device_label, s.glasses,
               s.calib_error, s.text_source, sm.duration_s, sm.face_rate,
               sm.words_visited, sm.median_dwell_ms, sm.mean_eye_span, sm.mean_frown
        FROM sessions s LEFT JOIN session_summary sm USING(session_id)
        WHERE s.user_id = ? AND sm.n_samples > 0
        ORDER BY s.started_at""", (user_id,)).fetchall()
    out = []
    for r in rows:
        sid = r[0]
        # per-session behaviour that does NOT depend on calibration
        blink = conn.execute("""
            SELECT AVG(CASE WHEN ear < 0.7 * (SELECT AVG(ear) FROM samples
                            WHERE session_id = ? AND ear IS NOT NULL)
                       THEN 1.0 ELSE 0 END)
            FROM samples WHERE session_id = ? AND ear IS NOT NULL""", (sid, sid)).fetchone()[0]
        skipped = conn.execute("""
            SELECT AVG(CASE WHEN word_index IS NULL THEN 1.0 ELSE 0 END)
            FROM samples WHERE session_id = ? AND face_detected = 1""", (sid,)).fetchone()[0]
        notes = conn.execute("SELECT COUNT(*) FROM notes WHERE session_id = ?", (sid,)).fetchone()[0]
        wpm = (r[9] / (r[7] / 60.0)) if (r[7] and r[9]) else None
        out.append(dict(sid=sid, when=r[1][:16].replace("T", " "), feel=(r[2] or "?"),
                        device=r[3], glasses=r[4], calib=r[5], text=(r[6] or "")[:40],
                        dur=r[7], face=r[8], words=r[9], dwell=r[10], span=r[11],
                        frown=r[12], blink=blink, offtext=skipped, notes=notes, wpm=wpm))
    return out


def profile_time(conn, user_id):
    """Seconds spent in each reading mode -- 'which model keeps attention longest'."""
    rows = conn.execute("""
        SELECT e.session_id, e.t_ms, e.value, sm.duration_s
        FROM events e JOIN sessions s USING(session_id)
        LEFT JOIN session_summary sm ON sm.session_id = e.session_id
        WHERE s.user_id = ? AND e.kind = 'profile'
        ORDER BY e.session_id, e.t_ms""", (user_id,)).fetchall()
    totals = {}
    for i, (sid, t_ms, prof, dur) in enumerate(rows):
        nxt = rows[i + 1][1] if i + 1 < len(rows) and rows[i + 1][0] == sid else (dur or 0) * 1000
        if prof:
            totals[prof] = totals.get(prof, 0) + max(0, (nxt - t_ms) / 1000.0)
    return totals


def bar(value, vmax, unit=""):
    w = 0 if not vmax else max(1, round(100 * value / vmax))
    return (f"<div class='bar'><div><i style='width:{w}%'></i></div>"
            f"<span>{value:.0f}{unit}</span></div>")


def build(user_id=1):
    conn = _db.connect(DB)             # creates/migrates missing tables (e.g. notes)
    name = conn.execute("SELECT display_name FROM users WHERE user_id=?", (user_id,)).fetchone()[0]
    ss = sessions(conn, user_id)
    if not ss:
        print("no sessions with samples yet"); return None

    by_feel = {}
    for s in ss:
        by_feel.setdefault(s["feel"].lower(), []).append(s)

    def avg(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return statistics.mean(vals) if vals else None

    max_wpm = max((s["wpm"] or 0) for s in ss) or 1
    rows_html = "".join(
        f"<tr><td>{s['sid']}</td><td>{s['when']}</td><td>{s['feel']}</td>"
        f"<td>{s['device']}</td><td class='{'ok' if (s['calib'] or 999) < GOOD_CALIB else 'bad'}'>"
        f"{(s['calib'] or 0):.0f}px</td>"
        f"<td>{(s['dur'] or 0)/60:.1f} min</td>"
        f"<td>{bar(s['wpm'] or 0, max_wpm)}</td>"
        f"<td>{(s['blink'] or 0):.0%}</td><td>{(s['offtext'] or 0):.0%}</td>"
        f"<td>{s['notes'] or ''}</td><td class='txt'>{s['text']}</td></tr>"
        for s in ss)

    feel_html = ""
    for feel, rows in sorted(by_feel.items()):
        w, b, o = avg(rows, "wpm"), avg(rows, "blink"), avg(rows, "offtext")
        feel_html += (f"<tr><td><b>{feel}</b></td><td>{len(rows)}</td>"
                      f"<td>{w:.0f} wpm</td>" if w else
                      f"<tr><td><b>{feel}</b></td><td>{len(rows)}</td><td>-</td>")
        feel_html += (f"<td>{b:.0%}</td>" if b is not None else "<td>-</td>")
        feel_html += (f"<td>{o:.0%}</td></tr>" if o is not None else "<td>-</td></tr>")

    pt = profile_time(conn, user_id)
    if pt:
        mx = max(pt.values())
        prof_html = "".join(f"<tr><td><b>{k}</b></td><td>{bar(v/60, mx/60, ' min')}</td></tr>"
                            for k, v in sorted(pt.items(), key=lambda kv: -kv[1]))
    else:
        prof_html = ("<tr><td colspan=2><i>No reading-mode switches recorded yet. "
                     "Read an adaptive page and try Comfort / Focus / Skim.</i></td></tr>")

    att = conn.execute("""
        SELECT COUNT(*) FROM events e JOIN sessions s USING(session_id)
        WHERE s.user_id = ? AND e.kind = 'attention' AND e.value LIKE 'low%'""",
        (user_id,)).fetchone()[0]
    rec = conn.execute("""
        SELECT c.answer, c.session_id, c.prompt FROM checks c JOIN sessions s USING(session_id)
        WHERE s.user_id = ? AND c.kind = 'recall' ORDER BY c.check_id DESC LIMIT 8""",
        (user_id,)).fetchall()
    focus_html = f"<p>Your attention dipped <b>{att}</b> time(s) across your sessions.</p>"
    asked = conn.execute("""
        SELECT substr(e.kind, 5), e.value, COUNT(*) FROM events e JOIN sessions s USING(session_id)
        WHERE s.user_id = ? AND e.kind IN ('ask_voice', 'ask_drift') GROUP BY 1, 2 ORDER BY 1, 3 DESC""",
        (user_id,)).fetchall()
    if asked:
        did = {"voice": "offered to read along", "drift": "asked what the part was about"}
        focus_html += "<p>When it did, the page " + "; ".join(
            f"{did[k]} &rarr; <b>{a}</b> &times;{n}" for k, a, n in asked) + ".</p>"
    if rec:
        focus_html += "<p>What you said back at section breaks (your own rating):</p>" + "".join(
            f"<div class='note'><b>{_html.escape(a or '')}</b><em>{_html.escape(p or '')} &middot; session {sid}</em></div>"
            for a, sid, p in rec)
    else:
        focus_html += ("<p class='caveat'>No say-it-back answers yet. At each section break, "
                       "say in one sentence what the part was about, out loud, and tap how it "
                       "went. It is the only signal here about what you <i>remember</i> "
                       "&mdash; the eye data cannot show that.</p>")

    perf = _db.profile_performance(conn, user_id)
    if perf:
        rows_p = ""
        for prof, d in sorted(perf.items(), key=lambda kv: -kv[1]["seconds"]):
            wpm = f"{d['wpm']:.0f}" if d["wpm"] else "-"
            ot = f"{d['on_text_pct']:.0%}" if d["on_text_pct"] is not None else "-"
            lows = f"{d['lows_per_10min']:.1f}" if d["lows_per_10min"] is not None else "-"
            rows_p += (f"<tr><td><b>{prof}</b></td><td>{d['seconds']/60:.0f} min</td>"
                       f"<td>{wpm} words/min</td><td>{ot} on text</td>"
                       f"<td>{lows} attention dips / 10 min</td></tr>")
        perf_html = ("<table><tr><th>mode</th><th>time</th><th>coverage</th>"
                     "<th>gaze on text</th><th>drift</th></tr>" + rows_p + "</table>"
                     "<p class='caveat'>Careful with this one: you choose the mode, so the "
                     "comparison is not an experiment. If you switch to focus for the hard "
                     "passages, focus will look slower even if it helps. To settle it, read "
                     "one chapter in one mode and the next chapter in the other on the same "
                     "day, and compare those pairs.</p>")
    else:
        perf_html = ("<p class='caveat'>No mode switches recorded yet.</p>")

    notes = conn.execute("""
        SELECT n.session_id, n.quote, n.note FROM notes n JOIN sessions s USING(session_id)
        WHERE s.user_id = ? ORDER BY n.note_id DESC LIMIT 25""", (user_id,)).fetchall()
    cards = [f"<div class='note'><b>&ldquo;{_html.escape(q or '')}&rdquo;</b>"
                         f"<span>{_html.escape(nt or '')}</span>"
                         f"<em>session {sid}</em></div>" for sid, q, nt in notes]
    notes_html = "".join(cards[:4]) or ("<p class='caveat'>Nothing marked yet. Select any sentence "
                                        "while you read to highlight it.</p>")
    if len(cards) > 4:
        notes_html += (f"<details class='more'><summary>Show {len(cards) - 4} more</summary>"
                       + "".join(cards[4:]) + "</details>")

    from recorder import follow, personalize, words
    follow.backfill(conn, user_id)
    got = [json.loads(v) for v, in conn.execute("""SELECT value FROM events e JOIN sessions s USING(session_id)
           WHERE s.user_id = ? AND e.kind = 'followed' ORDER BY e.session_id DESC LIMIT 5""", (user_id,))]
    got = [g["share"] for g in got if g["share"] is not None]
    follow_html = (f"<p>With the voice on, your eyes were with it <b>{got[0]:.0%}</b> of the time last session"
                   + (f" ({statistics.mean(got):.0%} over the last {len(got)})" if len(got) > 1 else "") + ".</p>") if got else ""
    from recorder import fit, struggle
    s, f = struggle.check(conn, user_id), fit.result(conn, user_id)
    if not s["rated"]:
        hard_html = ("<p>Nothing yet. Turn on \u201cAsk me how it\u2019s going\u201d on the first page and rate a few parts: "
                     "your answers are what the app learns from.</p>")
    else:
        need = [f"{n} more {what}" for n, what in ((struggle.MIN_ANSWERS - s["answers"], "answers"), (struggle.MIN_HARD - s["hard"], "parts called hard"),
                                                   (struggle.MIN_SESSIONS - s["sessions"], "readings")) if n > 0]
        hard_html = (f"<p>You rated <b>{s['rated']}</b> part{'s' if s['rated'] > 1 else ''}. {s['answers']} can be used to test your face as a clue "
                     "(the camera on, and at least two parts read before it). ")
        hard_html += ("Your face now helps to spot a hard part: tested on readings it had never seen, it told hard from easier "
                      f"{s['face']:.0%} of the time (guessing is 50%, the text and your taps alone {s['plain']:.0%}).</p>" if s["ready"]
                      else f"Before that test it needs {', '.join(need)}.</p>" if need
                      else "Your face was tested as a clue and didn\u2019t beat the text and your taps, so it isn\u2019t used.</p>")
    space = struggle.with_space(conn, user_id)
    if len(space) > 1:
        hard_html += "<p>Comfort by line spacing: " + ", ".join(f"{lead:g}\u00d7 had {h} hard of {n}" for lead, h, n in space) + ".</p>"
    if f:
        hard_html += (f"<p>Find my fit: {fit.LAYOUTS[f['best']]['name']} " + ("reads fastest for you" if f["clear"] else "is slightly ahead, but it\u2019s too close to call")
                      + f" ({f['rounds']} round{'s' if f['rounds'] > 1 else ''}).</p>")
    mem = words.memory(conn, user_id)
    own = dict(conn.execute("SELECT base, meaning FROM word_memory WHERE user_id = ?", (user_id,)).fetchall())

    def meaning(b):
        g = words.define(mem[b]["word"]) or {}
        return own.get(b) or (g.get("special") if g.get("field") == "statistics" else "") or g.get("everyday") or g.get("special") or ""

    no_meaning = "<span class='caveat'>Not in the dictionary. Tap it while reading to add your own meaning.</span>"
    now = sorted((b for b in mem if mem[b]["active"]), key=lambda b: (-mem[b]["helped"], b))
    settled = sorted(b for b in mem if not mem[b]["active"])
    if now:
        words_html = "<table>" + "".join(
            f"<tr><td><b>{_html.escape(b)}</b></td><td>{_html.escape(meaning(b)) or no_meaning}</td>"
            f"<td class='txt'>{'once' if mem[b]['helped'] == 1 else str(mem[b]['helped']) + ' times'}</td></tr>"
            for b in now[:12]) + "</table>"
        if len(now) > 12:
            words_html += f"<p class='caveat'>And {len(now) - 12} more.</p>"
    else:
        words_html = ("<p class='caveat'>Tap any word while you read to see what it means. The ones you tap "
                      "collect here, and get a dotted line under them in every chapter until they settle in.</p>")
    if settled:
        words_html += f"<p><b>Settled in:</b> {_html.escape(', '.join(settled[:30]))}</p>"
    rows = words.taps(conn, user_id)
    hard = [w for w, y in rows if y]
    if len(hard) >= words.MIN_TAPS:
        easy = [w for w, y in rows if not y]
        rare = lambda ws: sum(adapt.word_logfreq(w) < 2 for w in ws) / max(1, len(ws))  # noqa: E731
        words_html += (f"<p><b>Your pattern:</b> the words you ask about average {statistics.mean(map(len, hard)):.0f} letters, "
                       f"against {statistics.mean(map(len, easy)):.0f} for the words you read straight past, and "
                       f"{rare(hard):.0%} of them are rare words, against {rare(easy):.0%}.</p>")
    pm = personalize.load(conn, user_id)
    if pm and not pm.get("own_coef"):
        pstate_html = (f"<table><tr><td>learned from you</td><td>{bar(pm['weight_you']*100, 100, '%')}</td></tr>"
                       f"<tr><td>words you tapped</td><td>{pm.get('taps', 0)}</td></tr></table>")
    elif pm:
        pstate_html = (
            f"<table><tr><td>learned from you</td><td>{bar(pm['weight_you']*100, 100, '%')}</td></tr>"
            f"<tr><td>your words used</td><td>{pm['n_words']:,} from {pm['sessions']} well-calibrated sessions</td></tr>"
            f"<tr><td>words you tapped</td><td>{pm.get('taps', 0)}</td></tr>"
            f"<tr><td>your own effect of word length</td><td>{pm['own_coef']['word_len']:+.3f}</td></tr>"
            f"<tr><td>general model's word length</td><td>+0.557</td></tr></table>"
            "<p class='caveat'>Every session you record re-fits this. The blend shifts "
            "toward you as your own reading accumulates &mdash; half yours at about 3,000 "
            "well-tracked words. Only sessions calibrated under 150px are used, because "
            "word-level gaze from a badly calibrated session is noise, and training on "
            "noise would make the page worse rather than better.</p>")
    else:
        pstate_html = ("<p class='caveat'>Not personalised yet &mdash; pages use the "
                       "general reading model. It needs at least 150 words from sessions "
                       "calibrated under 150px.</p>")

    prefs = _db.get_prefs(conn, user_id)
    typo = prefs.get("typo") or {}
    rows_t = ""
    for mode in ("comfort", "focus", "skim"):
        t = typo.get(mode) or {}
        if t:
            parts = ["short lines" if k == "short" else f"{k} {v}" for k, v in t.items()]
            rows_t += f"<tr><td><b>{mode}</b></td><td>{', '.join(parts)}</td></tr>"
    n_layout = conn.execute("""SELECT COUNT(*) FROM events e JOIN sessions s USING(session_id)
                               WHERE s.user_id=? AND e.kind='layout'""", (user_id,)).fetchone()[0]
    adapt_html = (
        "<table><tr><th>what</th><th>how it adapts</th></tr>"
        f"<tr><td>what counts as hard</td><td>your own dwell data, refit after every "
        f"well-calibrated session ({pm['weight_you']:.0%} you)</td></tr>" if pm else
        "<table><tr><th>what</th><th>how it adapts</th></tr>"
        "<tr><td>what counts as hard</td><td>general model until you have enough tracked reading</td></tr>")
    adapt_html += (
        f"<tr><td>how many words count as hard</td><td>follows your mode usage &mdash; more time in "
        f"Focus means a calmer Comfort</td></tr>"
        f"<tr><td>read-along speed</td><td>your measured pace, then whatever you set "
        f"({prefs.get('wpm') or 'measured'} wpm)</td></tr>"
        f"<tr><td>default mode, voice, theme</td><td>remembered: {prefs.get('profile') or 'most used'}, "
        f"{prefs.get('voice') or 'best available'}, {prefs.get('theme') or 'auto'}</td></tr>"
        f"<tr><td>type size, spacing, line length</td><td>{'your own settings per mode (below)' if rows_t else 'the mode defaults &mdash; press T while reading to change them'}</td></tr>"
        "</table>")
    if rows_t:
        adapt_html += "<table>" + rows_t + "</table>"
    adapt_html += (
        "<p class='caveat'><b>What this deliberately does not do:</b> it does not run experiments on "
        "your typography behind your back. We looked hard at doing that, and the honest conclusion "
        "was that a webcam cannot measure the thing a font change moves (word-level gaze error here "
        "is 90&ndash;140 px against 18&ndash;42 px lines), so any automatic 'this layout is better' "
        "verdict would be noise wearing a confidence interval. What it does instead is keep every "
        "setting you choose, log every change, and show you here what you actually keep. "
        f"Layout changes re-measured so far: {n_layout}.</p>")

    good = [s for s in ss if (s["calib"] or 999) < GOOD_CALIB]
    minutes = sum((s["dur"] or 0) for s in ss) / 60
    who = _html.escape(name)
    theme = prefs.get("theme")
    attr = f' data-theme="{theme}"' if theme in ("light", "dark") else ""
    html = f"""<!doctype html><html lang="en"{attr}><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{who}: my reading</title><link rel="icon" href="data:,"><style>
{TOKENS}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 var(--ui); }}
main {{ max-width:860px; margin:0 auto; padding:16px 28px 80px; }}
.home {{ display:inline-flex; align-items:center; gap:6px; min-height:40px; padding:0 14px 0 8px; margin-left:-8px;
         border-radius:10px; color:inherit; text-decoration:none; font-weight:500; }}
.home:hover {{ background:var(--sunken); }}
h1 {{ font-size:38px; line-height:1.15; font-weight:600; letter-spacing:-.015em; margin:22px 0 6px; }}
.sub {{ color:var(--ink-muted); font-size:18px; margin:0 0 8px; }}
h2 {{ font-size:22px; font-weight:600; margin:46px 0 12px; }} h3 {{ font-size:17px; font-weight:600; margin:28px 0 8px; }}
table {{ border-collapse:collapse; width:100%; font-size:15px; font-variant-numeric:tabular-nums; }}
.wide {{ overflow-x:auto; }} .wide td, .wide th {{ white-space:nowrap; }}
th, td {{ text-align:left; padding:10px 14px 10px 0; border-bottom:1px solid var(--line); vertical-align:middle; }}
th {{ color:var(--ink-muted); font-weight:500; }}
.bar {{ display:flex; align-items:center; gap:12px; min-width:150px; }}
.bar div {{ flex:1; background:var(--sunken); border-radius:99px; height:10px; overflow:hidden; }}
.bar i {{ display:block; height:100%; border-radius:99px; background:var(--accent); }}
.bar span {{ min-width:52px; }}
.ok {{ color:var(--ok); }} .bad {{ color:var(--danger); }} .txt {{ color:var(--ink-muted); font-size:14px; }}
.note {{ padding:14px 0; border-bottom:1px solid var(--line); }}
.note b {{ display:block; font-weight:500; }} .note span {{ display:block; color:var(--ink-muted); }}
.note em {{ font-style:normal; color:var(--ink-muted); font-size:14px; }}
.caveat {{ color:var(--ink-muted); font-size:15px; max-width:68ch; }}
details {{ border-top:1px solid var(--line); }} details:last-of-type {{ border-bottom:1px solid var(--line); }}
summary {{ cursor:pointer; font-size:18px; font-weight:500; padding:16px 0; }}
details.more, details.more:last-of-type {{ border:0; }} details.more summary {{ font-size:16px; color:var(--accent); }}
details > :last-child {{ margin-bottom:24px; }}
:focus-visible {{ outline:3px solid var(--accent); outline-offset:2px; }}
</style></head><body><main>
<a class="home" href="__HOME__">{ICONS['back']} Home</a>
<h1>{who}, here\u2019s your reading</h1>
<p class="sub">{minutes:.0f} minutes over {len(ss)} sessions</p>

<h2>Words you\u2019re working on</h2>
{words_html}

<h2>What you marked</h2>
{notes_html}

<h2>What stuck</h2>
{focus_html}

<h2>Where you spend your time</h2>
<table>{prof_html}</table>

<h2>Behind the scenes</h2>
<details><summary>How the pages adapt to you</summary>
<div class="wide">{adapt_html.replace("<p class='caveat'>", "</div><p class='caveat'>", 1)}
<h3>What the page expects to be hard</h3>{follow_html}
{pstate_html}
<h3>Which parts are hard work</h3>{hard_html}</details>

<details><summary>How you read in each layout</summary>
<div class="wide">{perf_html.replace("<p class='caveat'>", "</div><p class='caveat'>", 1)}</details>

<details><summary>Tired days and rested days</summary>
<table><tr><th>felt</th><th>sessions</th><th>reading speed</th><th>blink rate</th>
<th>eyes off the text</th></tr>{feel_html}</table>
<p class="caveat">Read this as a hint, not a result: with a handful of sessions the
differences are still well inside noise. It becomes real once each mood has
several sessions on the same screen. Blink rate and off-text time do not depend on
calibration, so they are comparable across all sessions; words/min needs good
calibration to mean anything.</p></details>

<details><summary>Every session ({len(good)} of {len(ss)} tracked well enough to learn from)</summary>
<div class="wide"><table><tr><th>#</th><th>when</th><th>felt</th><th>screen</th><th>error</th><th>length</th>
<th>words/min</th><th>blinks</th><th>off text</th><th>notes</th><th>text</th></tr>
{rows_html}</table></div></details>
</main>
<script>// opened as a plain file there is no home page to go back to
if (location.protocol === "file:") document.querySelector(".home").remove();
</script></body></html>"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    return OUT


if __name__ == "__main__":
    path = build()
    if path:
        print("wrote", path)
        webbrowser.open("file://" + path)
