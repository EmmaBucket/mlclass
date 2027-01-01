"""
Build an adaptive reading page from a plain text / markdown file.

The page has three ingredients, mapped to the project's findings:
  PREDICTIVE  hard words get extra letter-spacing and weight, scored by the
              text-difficulty model trained on GECO (word length up, frequency
              down -- the two effects that also replicated in Emma's own
              sessions). Computed here in Python; the page just wears classes.
  AGENCY      a visible profile switcher: Comfort / Focus / Skim. The choice is
              written to window.__profile so the recorder logs every switch --
              user preference becomes data, not anecdote.
  RELIEF      continuous read-along via the browser's built-in speech
              synthesis: switched on ONCE at the top (no per-paragraph clicking
              fatigue), karaoke-highlights the word being spoken, and defaults
              to the reader's own measured pace from their recorded sessions.
              A +/- control tunes it; every change is logged as an event.

Every word sits in its own <span data-w=INDEX>, so the recorder's word map and
gaze attribution keep working across all profiles.
"""
import csv
import html
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recorder.theme import ICONS, TOKENS   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# --- the exported GECO model: P(long dwell | text). Provenance: trained on all
# 19 readers, target = top-10% dwell within reader; see export in git history.
MEAN = {"word_len": 5.334, "logfreq": 6.049}
SCALE = {"word_len": 2.684, "logfreq": 2.276}
COEF = {"word_len": 0.557, "logfreq": -0.287}
INTERCEPT = -0.246

_MODEL = None          # per-reader coefficients, set by build_page()

_freq = None
def word_logfreq(word):
    global _freq
    if _freq is None:
        with open(os.path.join(HERE, "geco_word_freq.csv")) as fh:
            _freq = {row["WORD"]: math.log1p(int(row["count"]))
                     for row in csv.DictReader(fh)}
    return _freq.get(word.lower().strip('.,;:!?"()—’\''), 0.0)


def hardness(word, model=None):
    """0..1: probability this word gets a long dwell.

    Uses the reader's personalised coefficients when they have enough of their
    own reading recorded, otherwise the GECO population model."""
    coef = (model or _MODEL or {}).get("coef", COEF)
    intercept = (model or _MODEL or {}).get("intercept", INTERCEPT)
    z_len = (len(word) - MEAN["word_len"]) / SCALE["word_len"]
    z_frq = (word_logfreq(word) - MEAN["logfreq"]) / SCALE["logfreq"]
    logit = intercept + coef["word_len"] * z_len + coef["logfreq"] * z_frq
    return 1 / (1 + math.exp(-logit))


FIG_MAX = 760            # px: about as wide as pictures get in an article


def picture_size(path):
    """(width, height) of a picture file in px, or None."""
    try:
        if path.lower().endswith(".svg"):
            with open(path, encoding="utf-8", errors="replace") as fh:
                tag = re.search(r"<svg\b[^>]*>", fh.read(20000), re.S).group(0)
            m = [re.search(rf'\b{k}="([\d.]+)(?:px)?"', tag) for k in ("width", "height")]
            if all(m):
                return tuple(max(1, round(float(v.group(1)))) for v in m)
            box = re.search(r'viewBox="[\d.\s,-]*?([\d.]+)[\s,]+([\d.]+)"', tag)
            return tuple(max(1, round(float(v))) for v in box.groups()) if box else None
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:                    # missing, broken, or a kind this computer cannot read
        return None


def see_through(path):
    """Would the page show through this picture? Drawings (svg) usually have no background."""
    try:
        if path.lower().endswith(".svg"):
            return True
        from PIL import Image
        with Image.open(path) as im:
            return "transparency" in im.info or ("A" in im.getbands() and im.getchannel("A").getextrema()[0] < 250)
    except Exception:
        return False


def _tokenize(par):
    """Split a paragraph into (word, style) pairs, where style comes from the
    ORIGINAL document: **bold**, *italic*, `code`. Word-level granularity keeps
    every word individually gaze-trackable while still looking like the source."""
    out = []
    for chunk in re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)", par):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**"):
            style, text = "b", chunk[2:-2]
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            style, text = "i", chunk[1:-1]
        elif chunk.startswith("`") and chunk.endswith("`"):
            style, text = "codeword", chunk[1:-1]
        else:
            style, text = "", chunk
        out += [(w, style) for w in text.split()]
    return out


# ---------------------------------------------------------------------------
# MATH.  The extracted text keeps the author's raw LaTeX -- \(\theta\) and
# \[E(SSRT) = \beta_0 + \beta_1 * Age\].  Shown as-is that reads as
# "backslash theta", and the read-along voice says it out loud letter by
# letter.  We render it to real symbols at BUILD time, so it works offline
# and prints into the PDF study sheets.
#
# Subscripts use <sub>, not Unicode subscript characters, because Unicode
# simply has no subscript for most letters -- there is no subscript 'g', so
# "SSRT_{negative}" cannot be spelled in Unicode at all.
# ---------------------------------------------------------------------------
_TEX_SYM = {
    "alpha": ("α", "alpha"), "beta": ("β", "beta"),
    "gamma": ("γ", "gamma"), "delta": ("δ", "delta"),
    "epsilon": ("ε", "epsilon"), "varepsilon": ("ε", "epsilon"),
    "zeta": ("ζ", "zeta"), "eta": ("η", "eta"),
    "theta": ("θ", "theta"), "iota": ("ι", "iota"),
    "kappa": ("κ", "kappa"), "lambda": ("λ", "lambda"),
    "mu": ("μ", "mu"), "nu": ("ν", "nu"), "xi": ("ξ", "xi"),
    "pi": ("π", "pi"), "rho": ("ρ", "rho"), "sigma": ("σ", "sigma"),
    "tau": ("τ", "tau"), "upsilon": ("υ", "upsilon"),
    "phi": ("φ", "phi"), "varphi": ("φ", "phi"), "chi": ("χ", "chi"),
    "psi": ("ψ", "psi"), "omega": ("ω", "omega"),
    "Gamma": ("Γ", "capital gamma"), "Delta": ("Δ", "delta"),
    "Theta": ("Θ", "capital theta"), "Lambda": ("Λ", "capital lambda"),
    "Xi": ("Ξ", "capital xi"), "Pi": ("Π", "the product of"),
    "Sigma": ("Σ", "the sum of"), "Phi": ("Φ", "capital phi"),
    "Psi": ("Ψ", "capital psi"), "Omega": ("Ω", "omega"),
    "times": ("×", "times"), "cdot": ("·", "times"),
    "div": ("÷", "divided by"), "pm": ("±", "plus or minus"),
    "mp": ("∓", "minus or plus"),
    "leq": ("≤", "is less than or equal to"),
    "le": ("≤", "is less than or equal to"),
    "geq": ("≥", "is greater than or equal to"),
    "ge": ("≥", "is greater than or equal to"),
    "neq": ("≠", "is not equal to"), "ne": ("≠", "is not equal to"),
    "approx": ("≈", "is about"), "sim": ("~", "is distributed as"),
    "propto": ("∝", "is proportional to"),
    "equiv": ("≡", "is equivalent to"), "infty": ("∞", "infinity"),
    "partial": ("∂", "partial"), "sum": ("∑", "the sum of"),
    "prod": ("∏", "the product of"), "int": ("∫", "the integral of"),
    "to": ("→", "goes to"), "rightarrow": ("→", "goes to"),
    "leftarrow": ("←", "comes from"), "ldots": ("…", "and so on"),
    "dots": ("…", "and so on"), "cdots": ("⋯", "and so on"),
    "in": ("∈", "is in"), "notin": ("∉", "is not in"),
    "forall": ("∀", "for all"), "exists": ("∃", "there exists"),
    "ell": ("ℓ", "ell"), "%": ("%", "percent"), "&": ("&", "and"),
    "$": ("$", "dollar"), "#": ("#", "hash"), "_": ("_", "underscore"),
    "{": ("{", ""), "}": ("}", ""),
    "quad": (" ", " "), "qquad": ("  ", " "), ",": (" ", " "), ";": (" ", " "),
    ":": (" ", " "), "!": ("", ""), " ": (" ", " "),
    "left": ("", ""), "right": ("", ""), "displaystyle": ("", ""),
    "limits": ("", ""), "nonumber": ("", ""), "notag": ("", ""),
}
_TEX_ACCENT = {"hat": "̂", "widehat": "̂", "bar": "̄",
               "overline": "̄", "tilde": "̃", "widetilde": "̃",
               "vec": "⃗", "dot": "̇", "ddot": "̈",
               "check": "̌", "acute": "́", "grave": "̀"}
_ACCENT_SAY = {"hat": "{} hat", "widehat": "{} hat", "bar": "{} bar",
               "overline": "{} bar", "tilde": "{} tilde", "widetilde": "{} tilde",
               "vec": "vector {}", "dot": "{} dot", "ddot": "{} double dot",
               "check": "{} check", "acute": "{} acute", "grave": "{} grave"}
_TEX_FONT = {"text", "textrm", "textbf", "textit", "mathrm", "mathbf", "mathit",
             "mathsf", "mathcal", "mathbb", "mathfrak", "operatorname",
             "boldsymbol", "bm", "rm", "bf", "it"}
_OP_SAY = {"=": "equals", "+": "plus", "-": "minus", "*": "times", "/": "over",
           "<": "is less than", ">": "is greater than", "|": "given"}
_DIGIT = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
          "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
# Scripts are <sub>/<sup> tags, NOT the Unicode subscript block. Two reasons,
# both checked on a rendered page: Unicode has no subscript for most letters
# (there is no subscript "g", so "SSRT_{negative}" cannot be spelled at all),
# and the serif faces a maths run is set in carry no U+2080 glyphs -- Chrome
# falls back to a full-size character, so "\beta_0" came out looking like the
# word "beta-oh". A real <sub> renders correctly in every face.


def _say_script(src, spoken, kind):
    """How a sub/superscript is read aloud: beta_1 is 'beta one', not 'beta
    underscore one'; sigma^2 is 'sigma squared', not 'sigma hat two'."""
    src = src.strip()
    if kind == "sup":
        if src == "2":
            return " squared "
        if src == "3":
            return " cubed "
        if src in ("T", "⊤"):
            return " transpose "
        if src == "-1":
            return " inverse "
        return " to the power " + spoken + " "
    if len(src) == 1 and src in _DIGIT:
        return " " + _DIGIT[src] + " "
    return " " + spoken + " "


def render_math(tex):
    """One TeX fragment -> (html, spoken).

    html  keeps every glyph inside the caller's single span[data-w], so gaze
          attribution is unchanged: one visual token, one tracked span.
    spoken is what the read-along voice says, so a Greek letter is a WORD.
    """
    i, n = 0, len(tex)
    out, say = [], []

    def arg(j):
        """Read one TeX argument at j: a {group}, a \\macro, or a single char."""
        while j < n and tex[j] == " ":
            j += 1
        if j >= n:
            return "", j
        if tex[j] == "{":
            depth, k = 1, j + 1
            while k < n and depth:
                if tex[k] == "{":
                    depth += 1
                elif tex[k] == "}":
                    depth -= 1
                k += 1
            return tex[j + 1:k - 1], k
        if tex[j] == "\\":
            k = j + 1
            while k < n and tex[k].isalpha():
                k += 1
            k = max(k, j + 2)
            return tex[j:k], k
        return tex[j], j + 1

    while i < n:
        c = tex[i]
        if c == "\\":
            k = i + 1
            while k < n and tex[k].isalpha():
                k += 1
            name = tex[i + 1:k] if k > i + 1 else tex[i + 1:i + 2]
            if not name:
                i += 1
                continue
            if k == i + 1:
                k = i + 2
            if name in ("frac", "dfrac", "tfrac"):
                a, k = arg(k)
                b, k = arg(k)
                ah, asay = render_math(a)
                bh, bsay = render_math(b)
                wrap = lambda s, h: h if len(s.strip()) <= 1 else "(" + h + ")"
                out.append(wrap(a, ah) + "⁄" + wrap(b, bh))
                say.append(" " + asay + " over " + bsay + " ")
            elif name == "sqrt":
                a, k = arg(k)
                ah, asay = render_math(a)
                out.append("√(" + ah + ")")
                say.append(" the square root of " + asay + " ")
            elif name in _TEX_ACCENT:
                a, k = arg(k)
                ah, asay = render_math(a)
                out.append(ah + _TEX_ACCENT[name])
                say.append(" " + _ACCENT_SAY[name].format(asay.strip()) + " ")
            elif name in _TEX_FONT:
                a, k = arg(k)
                ah, asay = render_math(a)
                out.append(ah)
                say.append(asay)
            elif name in _TEX_SYM:
                glyph, word = _TEX_SYM[name]
                out.append(html.escape(glyph))
                if word.strip():
                    say.append(" " + word + " ")
            else:
                # unknown macro: show and say its NAME. Never a backslash.
                out.append(html.escape(name))
                say.append(" " + name + " ")
            i = k
            continue
        if c in "_^":
            a, i2 = arg(i + 1)
            ah, asay = render_math(a)
            kind = "sub" if c == "_" else "sup"
            out.append(f"<{kind}>{ah}</{kind}>")
            say.append(_say_script(a, asay, kind))
            i = i2
            continue
        if c in "{}":
            i += 1
            continue
        if c == " ":
            out.append(" ")
            i += 1
            continue
        out.append(html.escape(c))
        if c in _OP_SAY:
            say.append(" " + _OP_SAY[c] + " ")
        elif c == "(":
            # E(SSRT) reads as "E of SSRT"; a bare bracket is just a breath
            prev = "".join(say).strip()
            say.append(" of " if prev and prev[-1].isalnum()
                       and len(prev.split()[-1]) <= 6 else ", ")
        elif c == ")":
            say.append(" ")
        else:
            say.append(c)
        i += 1

    frag = "".join(out).strip()
    spoken = re.sub(r"\s+", " ", "".join(say)).strip()
    spoken = re.sub(r"\s+([,.])", r"\1", spoken)
    return frag, spoken


# \(inline\) and \[display\] math, pulled out BEFORE the paragraph is split on
# whitespace. This is the other half of the bug: "\[E(SSRT) = \beta_0\]" has
# spaces in it, so word-splitting tore one equation into four junk "words".
_MATH_RE = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)
# An R name that lost its backticks still deserves the code look; a URL, a bare
# "=" and a brace in ordinary prose do not.
_CODEISH = re.compile(r"\w_\w|\w=|=\w|\$\w|\w\(")
_NOT_CODE = re.compile(r"^[(\[‘“\"]*https?://|[{}]")
_SENT = "\x01"                    # placeholder: no whitespace, no markdown chars
_SENT_RE = re.compile(r"^(\W*)\x01(\d+)\x01(\W*)$")


def _protect_math(par):
    """Replace each math region with a placeholder that survives .split().
    Returns (paragraph, [(tex, is_display), ...])."""
    store = []

    def grab(m):
        display = m.group(1) is not None
        store.append(((m.group(1) if display else m.group(2)).strip(), display))
        return f"{_SENT}{len(store) - 1}{_SENT}"

    return _MATH_RE.sub(grab, par), store


_RULE = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?$")


def read_table(par):
    """A markdown table -> (caption, heading cells, [rows]), or None if this is not one."""
    lines = [l.strip() for l in par.strip().split("\n")]
    at = next((i for i, l in enumerate(lines) if i and "|" in lines[i - 1] and _RULE.match(l)), None)
    if at is None or not all("|" in l for l in lines[at + 1:]):
        return None
    cells = lambda l: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", re.sub(r"^\||(?<!\\)\|$", "", l))]  # noqa: E731
    head, rows = cells(lines[at - 1]), [cells(l) for l in lines[at + 1:]]
    return " ".join(lines[:at - 1]), head, [(r + [""] * len(head))[:len(head)] for r in rows]


def _from_you(model, prefs, wpm, tapped, earlier, spaces, moved, swapped):
    """What this page took from the reader, and what each thing changed HERE. The word model is
    compared with an average reader's on the same text, so that "learned" never sounds like
    more than it did."""
    typo = (prefs or {}).get("typo") or {}
    own = [m.capitalize() for m in ("comfort", "focus", "skim") if typo.get(m)]
    many = lambda n, one, more: f"{n} {one if n == 1 else more}"  # noqa: E731
    rows = [("Your layout", f"{' and '.join(own)} {'uses' if len(own) == 1 else 'use'} the size and spacing you set." if own else
             "The standard size and spacing, until you change them under Aa."),
            ("Your pace", f"{int(wpm)} words a minute. It sets the voice, the minutes left, and when a part counts as read."),
            ("Words you tapped", f"{many(tapped, 'comes', 'come')} back in this text: listed before it, and underlined." if tapped else
             "None of them comes back in this text.")]
    if earlier:
        rows.append(("Last time", f"{many(earlier, 'part that slipped away has', 'parts that slipped away have')} a note above it." if earlier == 1 else
                     f"{earlier} parts that slipped away have a note above them."))
    if not model:
        rows.append(("Hard words", "Expected as for an average reader, until you have tapped 15 words for help."))
    else:
        did = [f"moved {many(moved, 'breathing space', 'breathing spaces')}"] if moved else []
        did += [f"changed {many(swapped, 'word', 'words')} in the list"] if swapped else []
        rows.append(("Hard words", f"{model['weight_you']:.0%} learned from the {many(model['taps'], 'word', 'words')} you tapped. In this text that "
                     + (" and ".join(did) + "." if did else "changed nothing yet, compared with an average reader.")))
    rows.append(("Breathing spaces", f"{many(spaces, 'extra space', 'extra spaces')} in long, heavy paragraphs. Only Comfort shows them." if spaces else
                 "None needed: no paragraph here is long and heavy enough."))
    return ("<h5>What this page took from your reading</h5><dl class='you'>"
            + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in rows) + "</dl>")


CSS = TOKENS + """
/* ===== TYPOGRAPHY IS DATA. Each mode sets defaults; the reader's own
   adjustments override them (set as inline custom properties by JS and stored
   in the database). Measure is in ch -- CHARACTERS -- because "34rem" against a
   16px root silently gave comfort mode 38 characters per line for weeks.
   Defaults were MEASURED on rendered lines (Georgia's ch runs narrow):
   comfort 62ch = 62 chars/line, focus 58ch = ~72, skim 56ch = ~67. ===== */
body.comfort { --size:22px; --lead:1.9; --measure:62ch; --wsp:.16em; --lsp:0em;
               --font:"Atkinson Hyperlegible",Verdana,sans-serif; --pgap:1.4em; }
body.focus   { --size:19px; --lead:1.65; --measure:58ch; --wsp:0em; --lsp:0em;
               --font:Georgia,serif; --pgap:1.1em; }
body.skim    { --size:19px; --lead:1.75; --measure:56ch; --wsp:0em; --lsp:0em;
               --font:var(--ui); --pgap:1.3em; }

* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       transition:background .18s linear, color .18s linear; }
::selection { background:var(--select); color:var(--ink); }

/* ---- toolbar: how it looks | the voice | tools. Borders only where something is
   chosen or being used, so the page stays the loudest thing on screen ---- */
#bar { position:sticky; top:0; z-index:9; display:flex; align-items:center; justify-content:space-between;
       gap:12px; padding:9px 18px; background:var(--bg); border-bottom:1px solid var(--line);
       font:500 15px/1 var(--ui); }
#bar > div { display:flex; align-items:center; gap:4px; }
#bar button, .ctl { font:500 15px/1 var(--ui); min-height:38px; padding:0 12px; border:0; border-radius:10px;
       background:none; color:var(--ink); cursor:pointer; display:inline-flex; align-items:center; gap:7px;
       white-space:nowrap; }
#bar button:hover, .ctl:hover { background:var(--sunken); }
#bar button:focus-visible, .ctl:focus-visible { outline:3px solid var(--accent); outline-offset:1px; }
#bar .ic { flex:none; }
#modes button { color:var(--ink-muted); }
#modes button.on { background:var(--accent-soft); color:var(--on-accent-soft); }
#bar #play { background:var(--accent); color:var(--on-accent); padding:0 16px; }
#bar #play:hover { filter:brightness(1.08); }
#bar #play.on { background:var(--speak); color:var(--on-speak); }
#wpm { min-width:66px; text-align:center; font:14px var(--ui); color:var(--ink-muted); }
#pace button { width:36px; padding:0; justify-content:center; font-size:19px; color:var(--ink-muted); }
#pace { display:flex; align-items:center; }
#bar button.on:not(#play) { background:var(--accent-soft); color:var(--on-accent-soft); }
#nextbar { margin-left:8px; }
@media (max-width:1140px) { #bar .word { display:none; } }
@media (max-width:900px) { #pace, #modes button:not(.on) { display:none; } }
@media (max-width:620px) { #bar { padding:9px 8px; gap:4px; } #focusbtn, #helpbtn { display:none !important; } }
/* the test passage: the same plain page for every reader, so results compare */
:root[data-test] #bar, :root[data-test] .speak, :root[data-test] #text p.here::before { display:none; }
#end { text-align:center; margin:56px 0 90px; }
#end button { font:600 18px var(--ui); min-height:54px; padding:0 30px; border:1.5px solid var(--accent); border-radius:14px;
              background:none; color:var(--accent); cursor:pointer; letter-spacing:0; word-spacing:0; }
#end button:hover, :root[data-test] #end button { background:var(--accent); color:var(--on-accent); }
#saving { position:fixed; inset:0; z-index:60; display:grid; place-items:center; background:var(--bg); color:var(--ink);
          font:600 26px var(--ui); }
/* its own element, not a .nudge: nudge() reuses and then removes any .nudge on
   the page, which would have wiped a question while it was being read */
.ask { position:fixed; left:50%; transform:translateX(-50%); bottom:26px; z-index:41;
       background:var(--nudge-bg); color:var(--nudge-ink); padding:12px 18px; border-radius:20px;
       font:15px var(--ui); box-shadow:0 4px 16px rgba(0,0,0,.25); }
.ask button { margin-left:6px; border:1px solid var(--nudge-ink); border-radius:10px;
              background:transparent; color:var(--nudge-ink); font:14px var(--ui);
              padding:4px 11px; cursor:pointer; }
.ask button:hover { background:var(--nudge-ink); color:var(--nudge-bg); }
#nextbar { margin-left:8px; }

/* ---- help: on request, never above the text ---- */
#help { border:0; border-radius:18px; padding:26px 30px; width:min(520px,92vw); background:var(--surface); color:var(--ink);
        font:16px/1.5 var(--ui); box-shadow:0 12px 40px rgba(0,0,0,.28); }
#help::backdrop { background:rgba(28,27,25,.45); }
#help h4 { margin:0 0 14px; font-size:20px; font-weight:600; }
#help dl { display:grid; grid-template-columns:max-content 1fr; gap:10px 18px; margin:0; }
#help dt { font-weight:600; } #help dd { margin:0; }
#help kbd { font:600 14px var(--ui); background:var(--sunken); border-radius:6px; padding:3px 9px; }
#help h5 { margin:26px 0 12px; font-size:17px; font-weight:600; }
#help .you { margin-bottom:20px; gap:8px 18px; font-size:15px; line-height:1.45; } #help .you dt { font-weight:500; color:var(--ink-muted); }

/* ---- the reading surface ---- */
#text { margin:44px auto; padding:0 24px; max-width:var(--measure);
        font:var(--size)/var(--lead) var(--font);
        /* Wider letters need wider word gaps too: letter spacing raised on its
           own SLOWED reading in Galliussi et al. 2020 (64 children with dyslexia,
           64 without), because the words start to run together. The factor of 2
           is our choice, not a number from the paper. */
        word-spacing:calc(var(--wsp) + 2 * var(--lsp)); letter-spacing:var(--lsp);
        text-align:left; hyphens:none; }
#text p { margin:0 0 var(--pgap); }
p { position:relative; }
.speak { position:absolute; left:-58px; top:.1em; width:34px; height:34px; border:none; border-radius:9px; background:none;
         cursor:pointer; opacity:0; color:var(--ink-muted); display:grid; place-items:center; letter-spacing:0;
         transition:opacity .15s; }
p:hover > .speak, p.here > .speak, .speak:focus-visible { opacity:.75; }
.speak:hover { opacity:1; background:var(--sunken); }
@media (hover:none) { .speak { opacity:.6; } }
#text h2 { font-size:1.45em; margin:1.7em 0 .5em; line-height:1.25; text-wrap:balance; }
#text h2:first-child { font-size:1.75em; margin-top:0; }
#text h3 { font-size:1.16em; margin:1.5em 0 .4em; line-height:1.35; text-wrap:balance; }
#text h2 span[data-w], #text h3 span[data-w] { letter-spacing:normal; }

/* the document's OWN emphasis, in every mode */
.b { font-weight:700; }
.i { font-style:italic; }
.codeword { font-family:"SF Mono",Menlo,monospace; font-size:.92em; background:var(--code-bg);
            color:var(--code-ink); padding:0 3px; border-radius:3px; letter-spacing:normal !important; }

/* code blocks: never restyled, never re-spaced, never read aloud */
pre.code { background:var(--code-bg); color:var(--code-ink); border:1px solid var(--line);
           border-left:3px solid var(--accent); border-radius:6px; padding:10px 14px;
           overflow-x:auto; margin:14px 0; }
pre.code code { font:14px/1.55 "SF Mono",Menlo,Consolas,monospace; white-space:pre;
                letter-spacing:normal !important; word-spacing:normal !important; }
pre.code .cl { display:block; min-height:1.55em; }
body.skim pre.code .cl, body.comfort pre.code .cl, body.focus pre.code .cl { opacity:1; }

/* rendered maths: lining figures so a subscript 0 is not mistaken for an o */
.math, .mathdisp { font-family:Cambria,"Times New Roman",Times,serif;
        font-style:italic; font-variant-numeric:lining-nums;
        font-feature-settings:"lnum" 1;
        letter-spacing:normal !important; word-spacing:normal !important; }
.math { white-space:nowrap; }
.math sub, .math sup, .mathdisp sub, .mathdisp sup {
        font-style:normal; font-size:.66em; line-height:0;
        font-variant-numeric:lining-nums; font-feature-settings:"lnum" 1; }
.mathdisp { display:block; text-align:center; margin:16px 0; font-size:1.15em; }
body.skim #text p span.math, body.skim #text p span.mathdisp { opacity:1; }

/* Pictures belong to the author. They keep the width they had on the original page, in every
   mode and at every text size: --w comes from the picture, never from the text column. Only a
   see-through one gets a light plate, or its dark lines would vanish on a dark page. */
#text figure.fig { width:min(calc(100vw - var(--side,0px) - 48px), max(100%, var(--w,760px) + 20px)); margin:26px 0 26px 50%;
                   transform:translateX(-50%); text-align:center; }
figure.fig img { width:var(--w,auto); max-width:100%; height:auto; border-radius:4px; }
figure.fig img.plate { background:var(--fig-plate); padding:8px; border-radius:8px; }
figure.fig figcaption { font:15px/1.5 var(--ui); letter-spacing:0; word-spacing:0; color:var(--ink-muted); margin:8px auto 0; max-width:var(--w,760px); }
body.notes-open, body.text-open { --side:336px; }
@media (max-width:820px) { body.notes-open, body.text-open { --side:0px; } }

/* Tables, like pictures, look the same in every mode. Only for really large text do they grow
   along, because they have to be read. One that is too wide scrolls by itself. */
#text .tbl { width:calc(100vw - var(--side,0px) - 48px); margin:26px 0 30px 50%; transform:translateX(-50%); overflow-x:auto; }
.tbl table { margin:0 auto; max-width:760px; border-collapse:collapse; text-align:left; color:var(--ink);
             font:max(18px, calc(var(--size) * .75))/1.5 var(--ui); letter-spacing:0; word-spacing:0; font-variant-numeric:tabular-nums; }
.tbl caption { caption-side:top; text-align:left; padding:0 14px 10px; font-size:16px; color:var(--ink-muted); }
.tbl th, .tbl td { padding:9px 14px; vertical-align:top; border-bottom:1px solid var(--line); }
.tbl th { font-weight:600; } .tbl thead th { border-bottom:2px solid var(--line-strong); vertical-align:bottom; }
.tbl td span[data-w]:not(.math):not(.codeword), .tbl th span[data-w]:not(.math):not(.codeword) { cursor:help; }

/* next chapter */
#next { display:block; margin:40px auto 80px; max-width:var(--measure); padding:16px 20px;
        background:var(--accent); color:var(--on-accent); border-radius:12px; text-decoration:none;
        font:600 17px var(--ui); text-align:center; }
#next small { display:block; font-weight:400; opacity:.85; margin-top:3px; font-size:13px; }
#next:hover { filter:brightness(1.08); }

/* focus spotlight, progress, presence */
body.focusing #text p, body.focusing #text pre { opacity:.28; transition:opacity .5s; }
body.focusing #text p.here, body.focusing #text pre.here { opacity:1; }
/* words asked about before: findable, not shouting. The text itself is never changed */
#text .tricky { text-decoration:underline dotted var(--ink-muted) 1.5px; text-underline-offset:.22em; }
#text p span[data-w]:not(.math):not(.codeword) { cursor:help; }
:root[data-test]:not(.tapping) #text p span[data-w] { cursor:auto; }
#text .asked { background:var(--accent-soft); border-radius:4px; }
#text .tapped { background:var(--speak); color:var(--on-speak); border-radius:4px; }
.wordcard { position:absolute; z-index:20; width:330px; padding:16px 18px 14px; border-radius:16px; background:var(--surface);
            color:var(--ink); border:1px solid var(--line); box-shadow:0 8px 30px rgba(0,0,0,.2); font:16px/1.5 var(--ui); }
.wordcard .top { display:flex; align-items:center; justify-content:space-between; }
.wordcard b { font-size:20px; font-weight:600; } .wordcard p { margin:6px 0 0; }
.wordcard i { font-style:normal; color:var(--ink-muted); } .wordcard .own { font-weight:600; }
.wordcard textarea { width:100%; height:60px; margin-top:10px; padding:8px 10px; border:1.5px solid var(--line-strong);
            border-radius:10px; background:var(--bg); color:var(--ink); font:16px/1.4 var(--ui); }
.wordcard .row { display:flex; gap:6px; margin:12px -8px 0; }
.wordcard button { border:0; border-radius:9px; background:none; color:var(--accent); font:600 15px var(--ui); min-height:38px; padding:0 10px; cursor:pointer; }
.wordcard button:hover { background:var(--sunken); }
#text .know { margin:0 0 1.6em; padding:4px 20px; border-radius:14px; background:var(--sunken); font:16px/1.5 var(--ui); letter-spacing:0; word-spacing:0; }
.know summary { cursor:pointer; font-weight:600; font-size:17px; padding:10px 0; }
.know h5 { margin:8px 0 2px; font-size:14px; font-weight:500; color:var(--ink-muted); }
.know div { display:grid; grid-template-columns:minmax(110px,170px) 1fr; gap:16px; padding:7px 0; }
.know div:last-child { margin-bottom:10px; } .know b { font-weight:600; overflow-wrap:anywhere; }
#text .again { margin:0 0 .8em; font:500 15px/1.5 var(--ui); letter-spacing:0; word-spacing:0; color:var(--on-accent-soft); background:var(--accent-soft);
               border-radius:10px; padding:9px 14px; }
#tapbar { position:fixed; left:50%; bottom:22px; transform:translateX(-50%); z-index:30; display:flex; align-items:center; gap:22px;
          width:min(720px,92vw); padding:16px 18px 16px 22px; border-radius:18px; background:var(--nudge-bg); color:var(--nudge-ink);
          font:17px/1.45 var(--ui); box-shadow:0 8px 30px rgba(0,0,0,.28); }
#tapbar span { flex:1; } #tapbar button { border:0; border-radius:12px; min-height:46px; padding:0 22px; font:600 17px var(--ui);
          background:var(--nudge-ink); color:var(--nudge-bg); cursor:pointer; }
.tapping #left { display:none; }
/* beside the text, never touching the first letters */
#text p.here::before { content:""; position:absolute; left:-20px; top:.35em; bottom:.35em; width:3px;
                       border-radius:3px; background:var(--accent); opacity:.55; }
.resume { animation:resumeflash 2.4s ease-out 1; }
@keyframes resumeflash { 0% { background:var(--speak); } 100% { background:transparent; } }
#rail { position:fixed; left:0; top:0; height:3px; background:var(--rail);
        width:0; z-index:30; transition:width .3s; }
#left { position:fixed; right:14px; bottom:12px; font:12px var(--ui);
        color:var(--ink-muted); background:var(--surface); padding:5px 10px; border-radius:12px;
        border:1px solid var(--line); z-index:12; }
/* With short lines the text column gets very narrow. Code and the say-it-back
   card keep a usable width and stay centred on the column. */
#text pre.code, #text .recall {
  width:max(100%, min(600px, calc(100vw - 48px))); margin-left:50%; transform:translateX(-50%); }
.recall { margin:26px auto; background:var(--surface);
          border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:10px;
          padding:14px 16px; font:15px/1.5 var(--ui); color:var(--ink); }
.recall b { display:block; margin-bottom:6px; }
.recall textarea { width:100%; height:52px; border:1px solid var(--line-strong); border-radius:6px;
                   padding:6px; font:14px var(--ui); background:var(--surface);
                   color:var(--ink); }
.recall .done { color:var(--ok); font-size:14px; margin-top:8px; }
.recall .choices { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.recall button { font:15px var(--ui); padding:8px 16px; border-radius:8px; cursor:pointer;
                 border:1px solid var(--line-strong); background:var(--surface); color:var(--ink); }
.recall button:hover { background:var(--sunken); }
.recall button.quiet { border-color:transparent; color:var(--ink-muted); font-size:13px; padding:8px; }
.recall.waiting { border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft); }
.nudge { position:fixed; left:50%; transform:translateX(-50%); bottom:26px; z-index:40;
         background:var(--nudge-bg); color:var(--nudge-ink); padding:10px 16px; border-radius:20px;
         font:14px var(--ui); box-shadow:0 4px 16px rgba(0,0,0,.25); }

/* karaoke */
/* One soft mark that glides from word to word. Before, every word switched to dark on
   bright yellow and back, three times a second: that is a flicker, not a guide. */
#voicemark { position:absolute; left:0; top:0; z-index:-1; pointer-events:none; opacity:0; border-radius:6px 6px 2px 2px;
             background:color-mix(in srgb, var(--speak) 32%, transparent); border-bottom:3px solid var(--speak);
             transition:transform .15s ease-out, width .15s ease-out, opacity .2s; will-change:transform; }
#voicemark.on { opacity:1; }
#voicemark.jump { transition:none; }
body.skim .speaking { opacity:1 !important; }

/* highlights -- scoped under #text so they win the cascade (see git history:
   a bare .marked lost to .codeword / .b / .h3 and punched holes in every band) */
#text .marked { background:var(--hl); box-shadow:0 1px 0 var(--hl-edge); border-radius:2px; }
#text .marked.hasnote { background:var(--hl-note); box-shadow:0 1px 0 var(--hl-note-edge); }
#text .marked.tag-question { background:var(--hl-question); box-shadow:0 1px 0 var(--hl-question-edge); }
#text .marked.tag-definition { background:var(--hl-definition); box-shadow:0 1px 0 var(--hl-definition-edge); }
#text .marked.tag-important { background:var(--hl-important); box-shadow:0 1px 0 var(--hl-important-edge); }
#text .marked.tag-todo { background:var(--hl-todo); box-shadow:0 1px 0 var(--hl-todo-edge); }
#text .marked.speaking, #text .codeword.speaking { background:transparent; }

/* ---- side panels (notes, text settings) ---- */
#notes, #textpanel { position:fixed; right:0; top:52px; bottom:0; width:300px; background:var(--surface);
         color:var(--ink); border-left:1px solid var(--line); padding:14px 14px 40px; overflow:auto;
         display:none; font:14px/1.5 var(--ui); z-index:8; box-shadow:var(--shadow); }
#notes.open, #textpanel.open { display:block; }
body.notes-open #text, body.text-open #text { margin-right:336px; }
@media (max-width:820px) { body.notes-open #text, body.text-open #text { margin-right:0; } }
#notes h4, #textpanel h4 { margin:0 0 10px; font-size:15px; padding-right:26px; }
#noteclose, #textclose { position:absolute; right:10px; top:10px; border:none; background:none;
             font-size:20px; cursor:pointer; opacity:.5; line-height:1; color:inherit; }
#noteclose:hover, #textclose:hover { opacity:1; }
#notes .note { border-bottom:1px solid var(--line); padding:8px 24px 8px 0; position:relative; }
#notes .note b { display:block; color:var(--ink-muted); font-weight:600; cursor:pointer; }
#notes .del { position:absolute; right:0; top:8px; border:none; background:none;
              font-size:17px; color:var(--danger); cursor:pointer; opacity:.55; line-height:1; }
#notes .del:hover { opacity:1; }
#clearmarks { margin-top:10px; font:12px var(--ui); padding:5px 10px;
              border:1px solid var(--line-strong); border-radius:8px; background:var(--surface);
              cursor:pointer; color:var(--danger); }
#notes .tags { margin:6px 0 4px; display:flex; gap:4px; flex-wrap:wrap; }
#notes .tags button { border:1px solid var(--line-strong); background:var(--surface); color:var(--ink);
                      border-radius:12px; font-size:11px; padding:3px 8px; cursor:pointer; }
#notes .tags button.on { background:var(--accent); color:var(--on-accent); border-color:var(--accent); }
#notes .filter { margin-bottom:10px; font-size:12px; color:var(--ink-muted); }
#notes .filter select, #notes textarea {
     font:13px var(--ui); border:1px solid var(--line-strong); border-radius:6px;
     background:var(--surface); color:var(--ink); }
#notes .filter select { font-size:12px; padding:3px; }
#notes textarea { width:100%; height:54px; padding:6px; }

/* text settings panel */
#textpanel label { display:block; margin:12px 0 4px; color:var(--ink-muted); font-size:12.5px; }
#textpanel label b { color:var(--ink); float:right; font-weight:500; }
#textpanel input[type=range] { width:100%; accent-color:var(--accent); }
#textpanel .row { display:flex; gap:6px; margin-top:14px; }
#textpanel .row button { flex:1; font:12.5px var(--ui); padding:7px 8px;
     border:1px solid var(--line-strong); border-radius:8px; background:var(--surface);
     color:var(--ink); cursor:pointer; }
#textpanel .row button:hover { background:var(--sunken); }
#textpanel .row button.on { background:var(--accent); color:var(--on-accent); }
#textpanel .meta { margin-top:14px; font-size:12px; color:var(--ink-muted); line-height:1.45; }

/* ===== MODE TREATMENTS (typography itself lives in the custom properties) ===== */
/* COMFORT TREATS EVERY WORD THE SAME. It used to make the words the model expected
   to be hard bold and tinted. The reader's own verdict was that everything else then
   looked skippable, and that is what highlighting does: emphasis on some of the
   text cuts re-reading of the rest (Yeari et al. 2017). The model still helps, but by
   giving hard PASSAGES more air (.step) -- help that lands on every word in them. */
.step { display:none; }
body.comfort .step { display:block; height:.7em; }
/* say-it-back cards exist only for readers who asked for questions */
:root:not([data-test]) body:not(.asks) #text .recall { display:none; }
#beads { display:none; position:fixed; left:14px; bottom:14px; z-index:12; max-width:min(300px,30vw); flex-wrap:wrap; gap:6px; align-items:center;
         padding:8px 11px; border-radius:14px; border:1px solid var(--line); background:var(--surface); }
body.rewards #beads:not(:empty) { display:flex; }
#beads i { width:11px; height:11px; border-radius:50%; border:1.5px solid var(--line-strong); transition:background .5s, transform .5s; }
#beads i.on { background:var(--accent); border-color:var(--accent); }
#beads i.goal { width:16px; height:16px; }
#beads i.goal.on { background:var(--speak); border-color:var(--accent); }
#partbar { max-width:min(680px,calc(100vw - 40px)); }
#goal { position:fixed; left:50%; bottom:26px; transform:translateX(-50%); z-index:42; width:min(420px,calc(100vw - 40px)); padding:20px 22px;
        border-radius:16px; border:2px solid var(--accent); background:var(--surface); color:var(--ink); font:17px/1.5 var(--ui); box-shadow:var(--shadow); }
#goal b { display:block; font-size:21px; } #goal > div:last-child { display:flex; gap:10px; margin-top:14px; }
#goal button { flex:1; min-height:46px; border-radius:12px; border:1.5px solid var(--accent); background:none; color:var(--ink); font:600 16px var(--ui); cursor:pointer; }
#goal button:first-child { background:var(--accent); color:var(--on-accent); }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } .resume { background:var(--accent-soft); } }
/* Parts passed over, or read while the eyes were elsewhere: one calm block behind the whole part.
   Nothing moves and no word changes. Peach, because warm backgrounds did best of ten colours with 341
   readers (Rello & Bigham 2017), and because no highlight of the reader's own uses it. */
.skipband { position:absolute; left:-13px; right:-13px; top:-10px; z-index:-1; pointer-events:none; border-radius:14px; opacity:0;
            background:var(--skip); border:1.5px dashed color-mix(in srgb, var(--skip-edge) 60%, transparent); transition:opacity .8s ease-out, height .3s; }
.skipband.on { opacity:1; }
.skiptag { position:absolute; right:0; top:-23px; height:26px; padding:0 11px; border:1.5px solid var(--skip-edge); border-radius:13px; background:var(--bg); color:var(--skip-ink);
           font:600 13px/1 var(--ui); letter-spacing:0; word-spacing:0; white-space:pre; cursor:pointer; user-select:none; -webkit-user-select:none; }
.skiptag::before { content:""; position:absolute; inset:-10px -8px; }            /* easier to hit than it looks */
.skiptag span { font-weight:500; text-decoration:underline; text-underline-offset:2px; } .skiptag:hover { background:var(--skip); }
@media (max-width:700px) { .skiptag { top:-17px; height:20px; } }                /* a long heading reaches the edge there */
.skiptag:focus-visible, #way button:focus-visible, #wander button:focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
.wordcard.why { width:min(440px, calc(100vw - 24px)); } .wordcard.why .says { padding-left:12px; border-left:3px solid var(--skip-edge); }
.wordcard.why .small { font-size:14px; color:var(--ink-muted); } .wordcard.why .row { flex-wrap:wrap; }
/* there and back: under the bar, over text that has been read already */
#way { position:fixed; top:66px; transform:translateX(-50%); z-index:12; display:flex; align-items:center; border-radius:22px; background:var(--surface); color:var(--ink);
       border:1.5px solid var(--skip-edge); box-shadow:0 4px 18px rgba(0,0,0,.18); animation:wayin .35s ease-out; }
#way button { border:0; background:none; color:inherit; cursor:pointer; min-height:42px; border-radius:22px; } #way .go { padding:0 8px 0 18px; font:600 15px var(--ui); } #way .go:hover { text-decoration:underline; text-underline-offset:3px; }
#way .also { padding:0 10px; font:500 14px var(--ui); color:var(--ink-muted); } #way .also:hover { color:var(--ink); text-decoration:underline; text-underline-offset:3px; }
#way .x, #wander .x { width:40px; font:400 20px/1 var(--ui); color:var(--ink-muted); }
@keyframes wayin { from { opacity:0; } }
::highlight(here) { background-color:color-mix(in srgb, var(--speak) 34%, transparent); }
/* the daydream bar: at the bottom, so the text it asks about stays in view */
#wander { position:fixed; left:50%; bottom:22px; transform:translateX(-50%); z-index:43; width:min(600px, calc(100vw - 32px)); padding:16px 20px 18px; border-radius:18px;
          background:var(--surface); color:var(--ink); border:1.5px solid var(--accent); box-shadow:0 10px 36px rgba(0,0,0,.28); font:17px/1.45 var(--ui); }
#wander .top { display:flex; align-items:center; justify-content:space-between; } #wander b { font-size:19px; font-weight:600; }
#wander button { border:0; background:none; color:inherit; cursor:pointer; border-radius:12px; min-height:42px; font:600 16px var(--ui); }
#wander .ask2 { display:flex; align-items:center; flex-wrap:wrap; gap:8px; min-height:44px; } #wander .ask2 button { padding:0 18px; border:1.5px solid var(--line-strong); }
#wander .ask2 button.on { background:var(--accent-soft); color:var(--on-accent-soft); border-color:var(--accent); }
#wander textarea { width:100%; margin-top:8px; padding:10px 12px; border:1.5px solid var(--line-strong); border-radius:12px; background:var(--bg); color:var(--ink); font:16px/1.45 var(--ui); resize:none; }
#wander textarea::placeholder { color:var(--ink-muted); opacity:1; }
#wander .row { margin-top:12px; } #wander .go { width:100%; min-height:48px; background:var(--accent); color:var(--on-accent); } #wander .go:hover { filter:brightness(1.08); }
body.wandering #text span[data-w] { cursor:pointer !important; } body.wandering #text span[data-w]:hover { background:var(--accent-soft); border-radius:4px; }
#text .lastword { background:var(--accent-soft); box-shadow:0 0 0 2px var(--accent); border-radius:4px; }
body.wandering .nudge, body.wandering #way, body.wandering #partbar, body.wandering #ask { display:none; }
#gaps { margin:44px 0 0; padding:20px 22px; border-radius:14px; background:var(--sunken); font:17px/1.5 var(--ui); letter-spacing:0; word-spacing:0; }
#gaps > b { display:block; font-weight:600; font-size:19px; }
#gaps .gap { margin-top:14px; padding:16px 18px; border-radius:12px; border:1px solid var(--line); background:var(--surface); }
#gaps .gap b { font-weight:600; } #gaps .why { color:var(--ink-muted); font-size:16px; margin-top:2px; }
#gaps .says { margin-top:10px; padding-left:14px; border-left:3px solid var(--accent); } #gaps .word { margin-top:8px; font-size:16px; color:var(--ink-muted); } #gaps .word b { color:var(--ink); }
#gaps .do { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
#gaps button { padding:9px 16px; min-height:44px; border:1px solid var(--line-strong); border-radius:10px; background:none; color:var(--ink); font:600 16px/1.4 var(--ui); cursor:pointer; }
#gaps button:hover { border-color:var(--accent); } #gaps button.quiet { margin-top:12px; border-color:transparent; color:var(--ink-muted); font-weight:500; }
body.skim #text p span[data-w] { color:var(--ink-dim); }
body.skim #text p span.lead { color:var(--ink); font-weight:500; }
body.skim #text p span.b { color:var(--ink); }
body.skim #text h2 span, body.skim #text h3 span { color:var(--ink); }
body.skim #text pre.code span { opacity:.85; }
body.skim #text p span[data-w].marked, body.skim #text pre.code span[data-w].marked { color:var(--ink); }
"""

JS = """
const PROFILES = ["comfort","focus","skim"];
function pref(key, fallback){
  // PREFS comes from the database (survives the browser); localStorage is just
  // this window's copy. Chrome is launched with a throwaway profile every
  // session, so localStorage alone forgets everything between readings.
  const v = localStorage.getItem(key);
  if (v !== null && v !== "") return v;
  return (PREFS && PREFS[key] !== null && PREFS[key] !== undefined) ? PREFS[key] : fallback;
}
// Yes/no settings. Always read through this, never localStorage directly: the
// browser forgets localStorage every session, so a direct read silently undoes
// a choice the reader already made and saved.
function prefOn(key){ const v = pref(key, 0); return v === 1 || v === "1" || v === true; }
function publishPrefs(){
  window.__prefs = JSON.stringify({
    wpm: tts.wpm,
    voice: localStorage.getItem("voice") || (PREFS && PREFS.voice) || null,
    profile: window.__profile,
    autofocus_off: prefOn("autofocus_off") ? 1 : 0,
    questions: prefOn("questions") ? 1 : 0,
    rewards: prefOn("rewards") ? 1 : 0,
    skips: skipsOn() ? 1 : 0,
    hint_seen: pref("hint_seen", 0) ? 1 : 0,
    theme: window.__theme || "auto",
    typo: TYPO,
  });
}
// Any change that reflows the page bumps this. The recorder polls it and
// re-measures where every word is -- a word map made for one layout is fiction
// for another, which corrupted gaze data silently before this existed.
window.__layout = 0;
function bumpLayout(){ window.__layout = (window.__layout | 0) + 1; }

// ---- theme: system preference by default, one button to override ----
function applyTheme(t){
  const r = document.documentElement;
  if (t === "light" || t === "dark") r.dataset.theme = t; else delete r.dataset.theme;
  window.__theme = t;
  const b = document.getElementById("theme");
  if (b){ b.innerHTML = ICONS[t] || ICONS.auto; b.title = t === "auto" ? "Colours follow your Mac" : t === "dark" ? "Dark" : "Light"; }
}
function setTheme(t){ localStorage.setItem("theme", t); applyTheme(t); publishPrefs(); }
applyTheme(pref("theme", "auto"));

// ---- typography: the reader's own numbers, per mode ----
const TYPO_KEYS = {size:["--size","px"], lead:["--lead",""], measure:["--measure","ch"],
                   wsp:["--wsp","em"], lsp:["--lsp","em"]};
let TYPO = (() => { try { return JSON.parse(localStorage.getItem("typo") || "null")
                              || (PREFS && PREFS.typo) || {}; } catch(e){ return {}; } })();
// Whatever changes the layout, the line being read stays where it is. Switching from Comfort to
// Focus used to leave the scroll position alone while the text shrank under it: on 31 December
// 2026 that carried the reader 17 paragraphs ahead, and the app then said those had "slipped past".
function stay(change){
  if (window.scrollY < 5){ change(); return; }
  const p = document.querySelector("#text .speaking") || currentPar(), low = window.innerHeight * .42;
  const at = p && p.getBoundingClientRect().top < 60 ? [...p.querySelectorAll("span[data-w]")].find(s => s.getBoundingClientRect().bottom > low) || p : p;
  const y = at ? at.getBoundingClientRect().top : 0;
  change();
  if (at) window.scrollBy({top: at.getBoundingClientRect().top - y, behavior: "instant"});
}
function applyTypo(){
  const mine = TYPO[window.__profile] || {};
  for (const k of Object.keys(TYPO_KEYS)){
    const [prop, unit] = TYPO_KEYS[k];
    if (mine[k] !== undefined && mine[k] !== null) document.body.style.setProperty(prop, mine[k] + unit);
    else document.body.style.removeProperty(prop);
  }
  // Short lines sit ON TOP of her own line length, so switching them off gives
  // her number back instead of a default.
  if (mine.short) document.body.style.setProperty("--measure", SHORT_MEASURE[window.__profile] || "22ch");
  syncTypoPanel();
}
// Three or four words a line. Schneps et al. 2013: 27% faster than ~12 words a line
// for 27 high-school students who struggle to read -- but in their second study
// (103 students) stronger decoders did better with LONG lines. So: a switch to
// try, never a default.
const SHORT_MEASURE = {comfort:"25ch", focus:"20ch", skim:"21ch"};
function toggleShort(){
  const m = TYPO[window.__profile] = TYPO[window.__profile] || {};
  if (m.short) delete m.short; else m.short = 1;
  keepPlace();
  nudge(m.short ? "Short lines on" : "Short lines off");
}
function currentTypo(){
  const cs = getComputedStyle(document.body);
  const num = v => parseFloat(v) || 0;
  return {size: num(cs.getPropertyValue("--size")) || 19,
          lead: num(cs.getPropertyValue("--lead")) || 1.65,
          measure: num(cs.getPropertyValue("--measure")) || 66,
          wsp: (cs.getPropertyValue("--wsp").trim() === "normal") ? 0 : num(cs.getPropertyValue("--wsp")),
          lsp: num(cs.getPropertyValue("--lsp"))};
}
function syncTypoPanel(){
  const t = currentTypo();
  const sb = document.getElementById("shortlines"), short = !!(TYPO[window.__profile] || {}).short;
  if (sb){ sb.classList.toggle("on", short); sb.textContent = short ? "short lines: on" : "try short lines"; }
  const ml = document.getElementById("s-measure"); if (ml) ml.disabled = short;
  for (const k of ["questions", "rewards"]){ const c = document.getElementById("c-" + k); if (c) c.checked = prefOn(k); }
  const sk = document.getElementById("c-skips"); if (sk) sk.checked = skipsOn();
  for (const k of Object.keys(TYPO_KEYS)){
    const s = document.getElementById("s-" + k), v = document.getElementById("v-" + k);
    if (!s) continue;
    s.value = t[k];
    v.textContent = k === "size" ? t.size + "px" : k === "measure" ? t.measure + " characters"
                  : k === "lead" ? (+t.lead).toFixed(2) + "\u00d7" : (+t[k]).toFixed(2) + "em";
  }
}
function setTypo(k, val){
  TYPO[window.__profile] = TYPO[window.__profile] || {};
  TYPO[window.__profile][k] = +val;
  keepPlace();
}
function resetTypo(){
  delete TYPO[window.__profile];
  keepPlace();
  nudge("Back to the standard " + window.__profile + " layout");
}
function showText(open){
  const panel = document.getElementById("textpanel");
  const want = (open === undefined) ? !panel.classList.contains("open") : open;
  if (want) showNotes(false);
  panel.classList.toggle("open", want);
  stay(() => document.body.classList.toggle("text-open", want));
  if (want) syncTypoPanel();
  bumpLayout();
}
window.__profile = pref("profile", DEFAULT_PROFILE);
function setProfile(p){
  window.__profile = p; localStorage.setItem("profile", p); publishPrefs();
  stay(() => {
    applyTypo();
    document.body.classList.remove(...PROFILES);   // only the layout: open panels and the
    document.body.classList.add(p);                // spotlight used to be wiped here too
  });
  bumpLayout();
  for (const b of document.querySelectorAll("#bar button[data-p]"))
    b.classList.toggle("on", b.dataset.p === p);
}
document.addEventListener("DOMContentLoaded", () => {
  for (const b of document.querySelectorAll("#bar button[data-p]"))
    b.onclick = () => setProfile(b.dataset.p);
  for (const b of document.querySelectorAll(".speak"))
    b.onclick = () => startFrom(parIndex(b));      // "start reading from here"
  document.getElementById("play").onclick = () => tts.on ? stopTTS() : resumeTTS();
  fillVoiceMenu();
  document.getElementById("vtest").onclick = () => {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(
      "Reading should feel easy. This is how this voice sounds at your pace.");
    const v = bestVoice(); if (v) u.voice = v;
    u.rate = tts.wpm / 180; speechSynthesis.speak(u);
  };
  document.getElementById("voice").onchange = (e) => {
    localStorage.setItem("voice", e.target.value); publishPrefs();
    restartHere();
  };
  document.getElementById("slower").onclick = () => bumpWpm(-15);
  document.getElementById("faster").onclick = () => bumpWpm(+15);
  setProfile(window.__profile);
  updateTTSUI();
  if (sessionStorage.getItem("autoplay")) {      // arrived here mid-read-along
    sessionStorage.removeItem("autoplay");
    setTimeout(() => startFrom(0), 400);
  }
  document.getElementById("focusbtn").onclick = () => toggleFocus();
  document.getElementById("textbtn").onclick = () => showText();
  document.getElementById("textclose").onclick = () => showText(false);
  document.getElementById("typo-reset").onclick = resetTypo;
  document.getElementById("shortlines").onclick = toggleShort;
  for (const k of ["questions", "rewards", "skips"]) document.getElementById("c-" + k).onchange = (e) => choose(k, e.target.checked);
  document.getElementById("drift").onclick = () => wander ? closeWander() : openWander("button");
  for (const k of Object.keys(TYPO_KEYS)){
    const sl = document.getElementById("s-" + k);
    if (sl) sl.oninput = () => setTypo(k, sl.value);
  }
  document.getElementById("theme").onclick = () => {
    const cur = window.__theme || "auto";
    setTheme(cur === "auto" ? "dark" : cur === "dark" ? "light" : "auto");
    nudge("Theme: " + (window.__theme === "auto" ? "follows your system" : window.__theme));
  };
  applyTheme(window.__theme || "auto");
  applyTypo();
  document.getElementById("marks").onclick = () => showNotes();
  document.getElementById("noteclose").onclick = () => showNotes(false);
  document.getElementById("clearmarks").onclick = () => {
    if (!Object.keys(marks).length) return;
    if (!confirm("Remove every highlight on this page?")) return;
    for (const id of Object.keys(marks)) removeMark(id);
  };
  for (const sp of document.querySelectorAll("#text span[data-w]"))
    sp.onclick = () => {                 // click a highlight to jump to its note
      if (wander){ pickWander(sp); return; }
      const id = sp.dataset.mark;
      if (id === undefined){ tapWord(sp); return; }     // a card that closes again, never a mark
      showNotes(true);
      const card = document.querySelector(`#notelist [data-note="${id}"] textarea`);
      if (card) card.focus();
    };
  restoreMarks();
  if (!document.documentElement.dataset.test)
    for (const b of JSON.parse(sessionStorage.getItem("asked") || "[]")) recallWord(b, true);
  setupRecall(); setupParts();
  updateProgress();
  markHere();
  if (localStorage.getItem("focusing")) setFocusing(true);
  for (const b of [document.getElementById("finish"), document.querySelector("#end button")]) b.onclick = finishReading;
  const help = document.getElementById("help");
  document.getElementById("helpbtn").onclick = () => help.showModal();
  document.getElementById("helpclose").onclick = () => help.close();
  help.onclick = (e) => { if (e.target === help) help.close(); };       // click outside
  if (!prefOn("hint_seen")){                    // said once, ever, and it leaves by itself
    localStorage.setItem("hint_seen", "1");
    nudge("Tap any word to see what it means. Press ? for more.");
  }
  publishPrefs();
});

// The recorder looks for __finish, saves everything and closes this window.
function finishReading(){
  if (document.documentElement.dataset.test && !window.__tapping){ startTapping(); return; }
  if (tts.on) stopTTS();
  closeWord();
  publishPrefs();
  window.__finish = 1;
  const s = document.createElement("div");
  s.id = "saving"; s.textContent = "Saving your reading\u2026";
  document.body.append(s);
  setTimeout(() => { s.textContent = "You can close this window now."; }, 8000);
}

// ---------------- words: tap for help, and be remembered ----------------
// __help: what the reader did, in order. __read: words of every paragraph that was
// really read. Together they say which words needed help and which did not.
const helped = [];
window.__read = [];
function tell(kind, word, base, text){
  helped.push({kind: kind, word: word, base: base, text: text || ""});
  window.__help = JSON.stringify(helped);
}
const cleanWord = (t) => t.replace(/^[^\p{L}]+|[^\p{L}]+$/gu, "").replace(/\u2019/g, "'").toLowerCase().replace(/'s$/, "");
let wordCard = null, cardResume = false;
function closeWord(){
  if (!wordCard) return;
  wordCard.remove(); wordCard = null;
  for (const e of document.querySelectorAll(".asked")) e.classList.remove("asked");
  if (cardResume){ cardResume = false; resumeTTS(); }      // the voice waited; carry on where it was
}
// The next chapters are built before reading starts, so a word asked about in
// this chapter is passed along here; the database takes over next session.
function recallWord(base, on){
  const set = new Set(JSON.parse(sessionStorage.getItem("asked") || "[]"));
  on ? set.add(base) : set.delete(base);
  sessionStorage.setItem("asked", JSON.stringify([...set]));
  for (const p of paragraphs()){                            // once a paragraph is enough
    let first = true;
    for (const o of p.querySelectorAll("span[data-w]"))
      if ((GLOSS[cleanWord(o.innerText)] || {}).base === base){ o.classList.toggle("tricky", on && first); first = false; }
  }
}
function tapWord(sp){
  if (sp.matches(".math, .mathdisp, .codeword, .cl")) return;
  const w = cleanWord(sp.innerText);
  if (w.length < 3) return;
  if (document.documentElement.dataset.test){
    if (!window.__tapping) return;                         // while reading, the test page stays plain
    const on = !sp.classList.contains("tapped");
    for (const o of document.querySelectorAll("#text p span[data-w]")) if (cleanWord(o.innerText) === w) o.classList.toggle("tapped", on);
    tell(on ? "tap" : "untap", w, w); return;
  }
  const again = wordCard && wordCard.dataset.word === w;
  const resume = cardResume || tts.on;
  cardResume = false; closeWord();
  if (again){ if (resume) resumeTTS(); return; }           // second tap closes it
  if (tts.on) stopTTS();
  cardResume = resume;
  const g = GLOSS[w] || {base: w};
  tell("help", w, g.base); sp.classList.add("asked");
  const tp = sp.closest("p"); tapsIn.set(tp, (tapsIn.get(tp) || 0) + 1);
  recallWord(g.base, true);                                 // marked from here on, and in the next chapter
  const card = wordCard = make("div", "wordcard");
  card.dataset.word = w; card.setAttribute("role", "dialog"); card.setAttribute("aria-label", "About " + w);
  const say = press("", () => { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(w);
                              const v = bestVoice(); if (v) u.voice = v; u.rate = .75; speechSynthesis.speak(u); });
  say.innerHTML = ICONS.speaker; say.title = "Hear it"; say.setAttribute("aria-label", "Hear it");
  const top = make("div", "top"); top.append(make("b", "", (g.parts || g.base).replaceAll("\u00b7", "\u200a\u00b7\u200a")), say);
  const mine = make("p", "own", g.own); mine.hidden = !g.own;
  const parts = [top, mine];
  if (g.everyday) parts.push(make("p", "", g.everyday));
  if (g.special){ const p = make("p"); p.append(make("i", "", "In " + g.field + ": "), g.special); parts.push(p); }
  if (!g.everyday && !g.special && !g.own) parts.push(make("p", "", "It isn\u2019t in the dictionary. Write what you think it means and it will be here next time."));
  const row = make("div", "row"), field = document.createElement("textarea");
  field.placeholder = "What it means, in your words"; field.value = g.own || ""; field.hidden = true;
  const save = () => { g.own = field.value.trim(); GLOSS[w] = g; tell("meaning", w, g.base, g.own);
                       mine.textContent = g.own; mine.hidden = !g.own; field.hidden = true; write.textContent = "My own words"; };
  const write = press("My own words", () => { if (field.hidden){ field.hidden = false; write.textContent = "Save"; field.focus(); } else save(); });
  field.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter"){ e.preventDefault(); save(); } if (e.key === "Escape") closeWord(); };
  row.append(write, press("I know this one", () => {
    tell("known", w, g.base); recallWord(g.base, false);
    bumpLayout(); closeWord(); }));
  card.append(...parts, field, row);
  document.body.append(card);
  const r = sp.getBoundingClientRect(), below = r.bottom + card.offsetHeight + 14 < window.innerHeight;
  card.style.left = Math.max(12, Math.min(r.left + r.width / 2 - card.offsetWidth / 2, window.innerWidth - card.offsetWidth - 12)) + "px";
  card.style.top = (window.scrollY + (below ? r.bottom + 10 : Math.max(64, r.top - card.offsetHeight - 10))) + "px";
}
document.addEventListener("mousedown", (e) => {
  if (wordCard && !wordCard.contains(e.target) && !e.target.closest("#text span[data-w], .skiptag")) closeWord();
});
// A paragraph counts as read once it has been the current one for a quarter of the
// time it would take at this reader's pace: scrolling past is not reading.
const spent = new Map();
window.__plain = 0;                        // read by the recorder: may the eyes be judged now?
setInterval(() => {
  window.__plain = runningText();
  if (document.hidden || window.__presence === "away" || window.__tapping || wordCard || wander) return;
  shareTime(.5); if (!document.documentElement.dataset.test) lookBack(.5); updateGaps(); checkParts();
  const p = tts.on ? paragraphs()[tts.par] : currentPar();
  if (!p || p.tagName !== "P" || p.dataset.read) return;
  const spans = [...p.querySelectorAll("span[data-w]:not(.math):not(.mathdisp):not(.codeword)")];
  const t = (spent.get(p) || 0) + .5; spent.set(p, t);
  if (t < Math.max(1.5, spans.length / Math.max(60, tts.wpm) * 60 * .25)) return;
  countRead(p);
}, 500);
function countRead(p){
  if (p.dataset.read) return;
  p.dataset.read = "1";
  const spans = [...p.querySelectorAll("span[data-w]:not(.math):not(.mathdisp):not(.codeword)")];
  const seen = new Set(spans.map(s => cleanWord(s.innerText)).filter(w => w.length > 2));
  window.__read.push([...seen].map(w => [w, (GLOSS[w] || {}).base || w]));
}
// ---------------- parts that slipped past ----------------
// Two kinds. "passed": it left the screen, or the voice jumped over it, with less than a quarter of
// the time this reader usually gives a part of that length. "away": the voice read it while the eyes were elsewhere (the recorder says so:
// setDrift). Time on screen is shared over everything visible, by length.
// Tried on two real readings, one of them also as it would be in a laptop window: 1 of 227 parts was
// marked, a box to sign up for a newsletter that had really been passed over. With stretches cut out, so that the page moved on and the reading had not
// happened, 69 to 81% of the skips of a whole screen were noticed, and 90 to 100% of those of one
// and a half or more, about 4 seconds later. (A third instead of a quarter found 5 to 9 points more
// of the first kind, and marked a part that had been read.) Giving the time to the first unread
// part instead found more small skips, and marked 12 of 59 parts of a real reading for nothing.
// A few lines passed over on a screen that never moves stay unseen. Up and down the camera is
// off by about four lines, and a mark in the wrong place is worse than no mark.
const chance = new Map(), idle = new Map();          // seconds on the screen; of those, seconds the eyes were not reading
const missed = new Map();                            // paragraph -> {why, from}
const again = new Map();                             // marked once: paragraph -> seconds it got since
const settled = new Set(), sought = new Set(), hinted = new Set();   // never mark again; went back for it; told once
const noted = new Map();                             // paragraph -> what was saved about it last
let gapsOffered = false, gapsClosed = false;
const wordsIn = (p) => p.querySelectorAll("span[data-w]").length;
const needs = (p) => wordsIn(p) / Math.max(60, tts.wpm) * 60;
// Somebody who reads faster than the voice gives every paragraph less time. So a paragraph is held
// against what this reader gives one in the middle of the range: 1 = the whole time at the set pace.
let usual = .7;
function findUsual(){
  const r = paragraphs().filter(p => wordsIn(p) >= 15 && chance.has(p) && p.getBoundingClientRect().bottom < 70).map(p => had(p) / needs(p)).sort((a, b) => a - b);
  usual = r.length < 5 ? .7 : Math.max(.1, Math.min(1, r[r.length >> 1]));
}
const QUARTER = .25, enough = (p) => (chance.get(p) || 0) >= needs(p) * QUARTER * usual;
const had = (p) => (chance.get(p) || 0) - (idle.get(p) || 0);
const skipsOn = () => { const v = pref("skips", 1); return v === 1 || v === "1" || v === true; };
const add = (m, p, s) => m.set(p, Math.max(0, (m.get(p) || 0) + s));
// The recorder watches whether the eyes go through the lines (rhythm.py). While they do not, time
// on the screen is not reading time, and it finds that out a few seconds late: `ago`.
// null = it cannot tell. Then every second counts, as it does without a camera.
let lineState = null; const ticks = [], stops = [];
window.setReading = function(state, ago, y){
  const last = ticks.slice(-Math.round((ago || 0) * 2) || ticks.length);
  for (const t of last) if (t.idle !== (state === false)){ t.idle = state === false; for (const [p, s] of t.got) add(idle, p, t.idle ? s : -s); }
  const open = stops[stops.length - 1];
  if (lineState === false && open && !open.s) open.s = (Date.now() - open.at) / 1000 - (state ? ago || 0 : 0);
  lineState = state;
  if (state !== false) return "";
  const spot = nearest(y), say = spot ? opening(spot, 14) : "";
  stops.push({at: Date.now() - (ago || 0) * 1000, say: say, s: 0});
  return say;
};
// The paragraph at this height of the page; without a camera position, the one in the middle of the screen.
function nearest(y){
  if (y === null || y === undefined) return currentPar();
  const gap = (p) => { const r = p.getBoundingClientRect(), at = y - window.scrollY; return Math.max(0, r.top - at, at - r.bottom); };
  return paragraphs().filter(p => wordsIn(p) >= 8 && onScreen(p)).sort((a, b) => gap(a) - gap(b))[0] || currentPar();
}
const onScreen = (p) => { const r = p.getBoundingClientRect(); return r.bottom > 80 && r.top < window.innerHeight - 40; };
// Is there running text to follow, and nothing else going on? In code, tables and short lists the
// eyes move in another way, and nobody should be called distracted for it.
function runningText(){
  if (wordCard || wander || document.hidden || document.getElementById("help").open || /^(TEXTAREA|INPUT|SELECT)$/.test((document.activeElement || {}).tagName || "")) return 0;
  const H = window.innerHeight, line = currentTypo().size * currentTypo().lead;
  return paragraphs().reduce((n, p) => { const r = p.getBoundingClientRect();
    return r.height > line * 1.6 ? n + Math.max(0, Math.min(r.bottom, H) - Math.max(r.top, 56)) : n; }, 0) > (H - 56) * .45 ? 1 : 0;
}
function shareTime(sec){
  const ps = paragraphs(), H = window.innerHeight;
  let vis = tts.on ? [ps[tts.par]].filter(Boolean) : ps.filter(onScreen);
  if (!tts.on){                                      // came back for a part: then that is what is being read, one paragraph after the other
    const back = vis.find(p => again.has(p) && again.get(p) < needs(p) && (sought.has(p) || (missed.get(p) || {}).why !== "away")
                               && p.getBoundingClientRect().top < H * .75 && p.getBoundingClientRect().bottom > H * .15);
    if (back) vis = [back];
  }
  const total = vis.reduce((n, p) => n + wordsIn(p), 0) || 1, got = vis.map(p => [p, sec * wordsIn(p) / total]), still = !tts.on && lineState === false;
  for (const [p, s] of got){ add(chance, p, s); if (still) add(idle, p, s); else if (again.has(p)) add(again, p, s); }
  ticks.push({got: got, idle: still}); if (ticks.length > 240) ticks.shift();
}
const unmark = (p) => { missed.delete(p); again.delete(p); };
// What was left behind? Asked once the page has stayed in one place for three seconds, give or take
// the two or three lines somebody rolls on while reading (or the voice has been on a paragraph
// that long), so that it is said while the reader still knows where they were.
let stood = 0, stoodAt = null;
function lookBack(sec){
  const ps = paragraphs(), H = window.innerHeight, at = tts.on ? 1e7 + tts.par * 1e4 : window.scrollY;
  if (stoodAt !== null && Math.abs(at - stoodAt) < H * .12) stood += sec; else { stood = 0; stoodAt = at; }
  const box = new Map(ps.map(p => [p, p.getBoundingClientRect()]));
  for (const [p, m] of [...missed]){
    if (again.get(p) >= needs(p) * .5){ missed.delete(p); settled.add(p); noteSkip(p, "read it after all"); }
    else if (m.why === "passed" && !tts.on && box.get(p).top > H) unmark(p);               // it lies ahead again, so it was not skipped
  }
  for (const [p, did] of noted) if (did === "passed" && !missed.has(p) && had(p) >= needs(p) * .5){ settled.add(p); noteSkip(p, "read it after all"); }
  if (window.__profile === "skim"){ ps.filter(onScreen).forEach(p => settled.add(p)); return; }       // skimming is passing over on purpose
  if (stood < 3) return;
  findUsual();
  const first = ps.findIndex(enough); if (first < 0) return;
  const left = ps.filter((p, i) => i > first && wordsIn(p) >= 15 && !missed.has(p) && !settled.has(p) && had(p) < needs(p) * QUARTER * usual
                                   && (tts.on ? i < tts.par : box.get(p).bottom < 70));
  if (!left.length) return;
  // a long way down, perhaps only to see how it ends: wait until some reading was done there
  if ((tts.on || box.get(left[0]).top < -1.5 * H) && ps.slice(ps.indexOf(left[left.length - 1]) + 1).reduce((s, p) => s + had(p), 0) < 12) return;
  for (const p of left){ missed.set(p, {why: "passed", from: 0}); again.set(p, 0); noteSkip(p, "passed"); }
}
function noteSkip(p, did){
  if (did === "passed" ? noted.has(p) : !noted.has(p)) return;
  noted.set(p, did);
  window.__parts.push({what: "skip", did: did, opening: opening(p), words: wordsIn(p), got: +had(p).toFixed(1), need: +needs(p).toFixed(1), voice: tts.on ? 1 : 0});
}
const findGaps = () => paragraphs().map((p, i) => [p, i]).filter(([p]) => missed.has(p));
// Gaps next to each other under one heading are one part, not five.
function headingOf(p){ let e = p; while ((e = e.previousElementSibling)) if (/^H[23]$/.test(e.tagName)) return e.innerText.trim(); return ""; }
function gapParts(){
  const out = [], ps = paragraphs();
  for (const [p, i] of findGaps()){
    const g = out[out.length - 1], h = headingOf(p), why = missed.get(p).why;
    if (g && g.head === h && g.why === why && ps.slice(g.last + 1, i).every(q => wordsIn(q) < 15)){ g.ps.push(p); g.last = i; }
    else out.push({head: h, why: why, ps: [p], first: i, last: i, from: missed.get(p).from});
  }
  return out;
}
const spell = (s) => s < 1 ? "less than a second" : s < 1.5 ? "about a second" : s < 10 ? "about " + Math.round(s) + " seconds"
  : s < 55 ? "about " + Math.round(s / 5) * 5 + " seconds" : s < 90 ? "about a minute" : "about " + Math.round(s / 60) + " minutes";
// Why it is marked, in the numbers the decision was made with.
function whyMissed(g){
  const one = g.ps.length === 1;
  if (g.why === "away"){
    const spot = sentenceSpans(g.ps[0].querySelectorAll("span[data-w]")[g.from]).slice(0, 6).map(e => e.innerText.trim()).join(" ");
    return "The voice read " + (one ? "it" : "them") + " while your eyes were somewhere else" + (g.from > 0 && spot ? ", from about \u201c" + spot + " \u2026\u201d on." : ".");
  }
  const got = g.ps.reduce((n, p) => n + had(p), 0), need = g.ps.reduce((n, p) => n + needs(p), 0);
  return (one ? "It" : "These " + g.ps.length + " paragraphs") + " got " + spell(got) + " of your time. At your pace " + (one ? "it takes " : "they take ") + spell(need) + ".";
}
// What it says, in the author's own words: the sentence with most of the words this text keeps
// coming back to (Luhn 1958). Nothing is made up, and nothing leaves the computer.
const COMMON = new Set("about after again another because before being between could different during every first found given great however large little makes might never often other people really right shall should since small something still their there these thing things think those though three through under until using where which while whose within without would years".split(" "));
let often = null;
function keySentence(ps){
  if (!often){ often = new Map();
    for (const s of document.querySelectorAll("#text p span[data-w]")){ const w = cleanWord(s.innerText); if (w.length > 4 && !COMMON.has(w)) often.set(w, (often.get(w) || 0) + 1); } }
  let best = null, top = 0;
  for (const p of ps){
    let line = [], nth = 0;
    const spans = [...p.querySelectorAll("span[data-w]")];
    spans.forEach((s, k) => {
      line.push(s.innerText.trim());
      if (!/[.!?]["\u201d')]*$/.test(line[line.length - 1]) && k < spans.length - 1) return;
      const words = new Set(line.map(cleanWord)), score = [...words].reduce((n, w) => n + Math.min(8, often.get(w) || 0), 0) / (line.length + 6) * (nth++ ? 1 : 1.3);
      if (line.length > 6 && line.length < 40 && score > top){ top = score; best = line.join(" "); }
      line = [];
    });
  }
  return best || opening(ps[0], 16) + " \u2026";
}
// Its words from the list at the top of the page, with their meanings.
function wordsOf(ps){
  const here = new Set(ps.flatMap(p => [...p.querySelectorAll("span[data-w]")].map(s => { const w = cleanWord(s.innerText); return (GLOSS[w] || {}).base || w; })));
  return [...document.querySelectorAll("#text .know div")].map(d => [d.children[0].textContent, d.children[1].textContent]).filter(([w]) => here.has(w)).slice(0, 2);
}
const opening = (p, n) => [...p.querySelectorAll("span[data-w]")].slice(0, n || 9).map(e => e.innerText.trim()).join(" ");
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const press = (label, act, cls) => { const b = make("button", cls, label); b.onclick = act; return b; };
// Three paragraphs in a row without looking is no drifting: somebody is listening, and that is reading too.
const unseen = [];
window.setDrift = function(i, away, w){
  const p = paragraphs()[i]; if (!p) return ["", ""];
  const all = [...p.querySelectorAll("span[data-w]")], from = away && all[w] ? sentenceSpans(all[w]) : [];
  if (away) unseen.push(p); else unseen.length = 0;
  if (unseen.length > 2){ for (const q of unseen) if ((missed.get(q) || {}).why === "away") unmark(q); }
  else if (away){ missed.set(p, {why: "away", from: Math.max(0, all.indexOf(from[0]))}); again.set(p, 0); }
  else if ((missed.get(p) || {}).why === "away") unmark(p);
  updateGaps();
  return [opening(p), from.slice(0, 16).map(e => e.innerText.trim()).join(" ")];
};
function drop(g, did){ for (const p of g.ps){ noteSkip(p, did); unmark(p); settled.add(p); } updateGaps(); }
// ---- shown where it happened, as it happens ----
// One calm block behind the whole part. The words themselves keep their look: marking some
// words makes the others look unimportant, as one reader found out the hard way.
const bands = new Map();
function paintSkips(parts){
  const now = new Map(parts.map(g => [g.ps[0], g]));
  for (const [p, el] of [...bands]) if (!now.has(p)){
    bands.delete(p); el.band.classList.remove("on"); el.tag.remove(); setTimeout(() => el.band.remove(), 900); }
  for (const [p, g] of now){
    let el = bands.get(p);
    if (!el){
      el = {band: make("div", "skipband"), tag: press("", (e) => { e.stopPropagation(); whyCard(el.g); }, "skiptag"), high: 0};
      el.band.setAttribute("aria-hidden", "true"); p.append(el.band, el.tag); bands.set(p, el);
      el.band.getBoundingClientRect(); el.band.classList.add("on");
    }
    el.g = g;
    const high = g.ps[g.ps.length - 1].getBoundingClientRect().bottom - p.getBoundingClientRect().top, says = g.why === "away" ? "Eyes elsewhere" : "Skipped";
    if (Math.abs(high - el.high) > .5){ el.high = high; el.band.style.height = high + 20 + "px"; }
    if (el.tag.dataset.says !== says){ el.tag.dataset.says = says; el.tag.replaceChildren(says + " \u00b7 ", make("span", "", "why?")); }
  }
}
function whyCard(g){
  const open = wordCard && wordCard.about === g.ps[0], voice = cardResume || tts.on;
  cardResume = false; closeWord();
  if (open){ if (voice) resumeTTS(); return; }
  if (voice) leaveFrom();
  if (tts.on) stopTTS();
  const card = wordCard = make("div", "wordcard why"), at = bands.get(g.ps[0]).tag, done = (act) => () => { cardResume = false; closeWord(); act(); };
  card.about = g.ps[0]; cardResume = voice;
  card.setAttribute("role", "dialog"); card.setAttribute("aria-label", "Why this part is marked");
  const on = (act) => () => { const going = cardResume; cardResume = false; closeWord(); act(); if (going) resumeTTS(); };
  const row = make("div", "row");
  row.append(press("Read it to me", done(() => hear(g))), ...(g.why === "away" ? [press("I was listening", on(() => drop(g, "listened")))]
    : [press("I did read it", on(() => drop(g, "had read it"))), press("I skipped it on purpose", on(() => drop(g, "on purpose")))]));
  card.append(make("b", "", g.why === "away" ? "Your eyes were elsewhere" : g.ps.length === 1 ? "You passed over this" : "You passed over these " + g.ps.length + " paragraphs"),
              make("p", "", whyMissed(g)), make("p", "says", "\u201c" + keySentence(g.ps) + "\u201d"), make("p", "small", "The colour goes once you have read it."), row);
  document.body.append(card);
  // beside the text if there is room, so that it never covers the part it is about
  const r = at.getBoundingClientRect(), edge = g.ps[0].getBoundingClientRect().right + 32, beside = edge + card.offsetWidth + 12 < window.innerWidth - (document.body.matches(".notes-open, .text-open") ? 336 : 0);
  card.style.left = (beside ? edge : Math.max(12, Math.min(r.right - card.offsetWidth, window.innerWidth - card.offsetWidth - 12))) + "px";
  card.style.top = window.scrollY + (beside ? Math.max(64, Math.min(r.top, window.innerHeight - card.offsetHeight - 12)) : r.top > card.offsetHeight + 70 ? r.top - card.offsetHeight - 8 : r.bottom + 8) + "px";
  row.firstChild.focus({preventScroll: true});
}
// ---- there and back ----
let cameFrom = null, wayTimer = null;
function hideWay(){ clearTimeout(wayTimer); const w = document.getElementById("way"); if (w) w.remove(); }
function showWay(text, act, ms, also){
  hideWay();
  const el = make("div"), r = document.getElementById("text").getBoundingClientRect();
  el.id = "way"; el.setAttribute("role", "status"); el.style.left = r.left + r.width / 2 + "px";
  const x = press("\u00d7", () => { hideWay(); cameFrom = null; }, "x"); x.setAttribute("aria-label", "Leave it");
  el.append(press(text, act, "go"), ...(also ? [also] : []), x); document.body.append(el);
  const leave = () => { wayTimer = setTimeout(() => el.matches(":hover, :focus-within") ? leave() : hideWay(), ms); };
  if (ms) leave();
}
const glide = (by) => window.scrollBy({top: by, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
function leaveFrom(){                                // remember the exact line, and the voice's word
  const w = document.querySelector("#text .speaking") || currentWord();
  if (!cameFrom && w) cameFrom = {w: w, y: w.getBoundingClientRect().top, voice: tts.on ? [tts.par, tts.word] : null, gone: false};
}
function goBack(){
  const c = cameFrom; cameFrom = null; hideWay(); if (!c) return;
  glide(c.w.getBoundingClientRect().top - c.y); showSentence(c.w);
  if (c.voice) speakFrom(c.voice[0], c.voice[1]);
}
const wayBack = () => showWay("\u2193 Back to where you were", goBack, 0);
function visit(g){
  report("gaps", "went back"); leaveFrom(); if (tts.on) stopTTS(); clearTimeout(tts.timer);
  g.ps.forEach(p => sought.add(p)); glide(g.ps[0].getBoundingClientRect().top - Math.max(window.innerHeight * .2, 190)); wayBack();      // its heading stays clear of the button
}
function hear(g){
  report("gaps", "listened"); leaveFrom(); g.ps.forEach(p => sought.add(p)); hideWay();
  startFrom(g.first, g.last, g.why === "away" ? g.from : 0);
}
function partHeard(){                                // the voice has read the part it was asked for
  if (!cameFrom){ nudge("That was the part."); return; }
  if (cameFrom.voice){ nudge("That was the part. Back to where you were."); tts.timer = setTimeout(goBack, 1200); } else wayBack();
}
// The sentence, not the word: marking the last sentence or lines after an interruption cut the time to find
// the way back in from 2.4 to 1.2-1.3 seconds (Jo et al. 2015, 9 readers; the same in 13 more).
let sentenceTimer = null;
function showSentence(sp){
  const all = sentenceSpans(sp); if (!all.length || !window.CSS || !CSS.highlights) return;
  const r = new Range(); r.setStartBefore(all[0]); r.setEndAfter(all[all.length - 1]);
  CSS.highlights.set("here", new Highlight(r)); clearTimeout(sentenceTimer); sentenceTimer = setTimeout(() => CSS.highlights.delete("here"), 5000);
}
// Said once, while they still know where they were. Nothing if the part is still in view: the colour says it.
function hintSkips(parts){
  const up = parts.filter(g => g.why === "passed" && g.ps.some(p => !hinted.has(p)) && g.ps[g.ps.length - 1].getBoundingClientRect().bottom < 70);
  for (const g of parts) g.ps.forEach(p => hinted.add(p));
  if (!up.length || cameFrom) return;
  const n = up.reduce((n, g) => n + g.ps.length, 0);
  showWay("\u2191 You skipped " + (n === 1 ? "a paragraph" : n + " paragraphs"), () => visit(up[0]), 12000,
    press("On purpose", () => { hideWay(); up.forEach(g => drop(g, "on purpose")); }, "also"));
}
function updateGaps(){
  if (document.documentElement.dataset.test) return;                 // the test page stays plain
  const parts = skipsOn() && window.__profile !== "skim" ? gapParts() : [];
  paintSkips(parts); hintSkips(parts);
  if (cameFrom && document.getElementById("way")){                    // read on until the old place came up
    const w = cameFrom.w, r = w.getBoundingClientRect(), here = r.bottom > 60 && r.top < window.innerHeight * .6;
    if (!here) cameFrom.gone = true;
    else if (cameFrom.gone){ cameFrom = null; showSentence(w); showWay("You were here", hideWay, 5000); }
  }
  const found = gapsClosed ? [] : parts.filter(g => g.ps.reduce((n, p) => n + wordsIn(p), 0) >= 25);      // a line or two is not worth a question
  const still = gapsClosed || !skipsOn() ? [] : stops.filter(s => s.s >= 8 && !s.answer).sort((a, b) => b.s - a.s).slice(0, 2);
  const key = [found.map(g => g.why + g.ps.map(p => wordsIn(p)) + "@" + g.first), still.map(s => s.at), parked.length].join("|"), old = document.getElementById("gaps");
  if ((old ? old.dataset.key : "||0") === key) return;
  if (old) old.remove();
  if (key !== "||0"){
    const card = make("div"), more = found.length - 4, one = found.length === 1;
    card.id = "gaps"; card.dataset.key = key;
    card.append(make("b", "", "Before you go"));
    if (found.length) card.append(make("div", "", (one ? "This part" : "These parts") + " may have slipped past you. Here is why, and what " + (one ? "it says." : "they say.")));
    // the longest ones, in the order of the text
    for (const g of found.map(g => [g, g.ps.reduce((n, p) => n + wordsIn(p), 0)]).sort((a, b) => b[1] - a[1]).slice(0, 4).map(x => x[0]).sort((a, b) => a.first - b.first)){
      const box = make("div", "gap"), row = make("div", "do");
      box.append(make("b", "", g.head || opening(g.ps[0], 6) + " \u2026"), make("div", "why", whyMissed(g)), make("div", "says", "\u201c" + keySentence(g.ps) + "\u201d"));
      for (const [w, means] of wordsOf(g.ps)){ const d = make("div", "word"); d.append(make("b", "", w), ": " + means); box.append(d); }
      row.append(press("Take me there", () => visit(g)), press("Read it to me", () => hear(g))); box.append(row); card.append(box);
    }
    if (more > 0) card.append(make("div", "why", more + " shorter " + (more === 1 ? "part is" : "parts are") + " coloured in the text."));
    // Only the reader knows whether it was a daydream. Their answer is what the app can learn from.
    for (const s of still){
      const box = make("div", "gap"), row = make("div", "do"), say = (a) => () => { s.answer = a; window.__parts.push({what: "stopwas", s: Math.round(s.s), say: s.say, was: a}); updateGaps(); };
      box.append(make("b", "", "Your eyes left the lines for " + spell(s.s)), make("div", "why", "Somewhere around \u201c" + s.say + " \u2026\u201d What was it?"));
      row.append(press("My mind wandered", say("wandered")), press("I was thinking about it", say("thinking")), press("I don\u2019t know", say("unsure"))); box.append(row); card.append(box);
    }
    if (parked.length){ const box = make("div", "gap"); box.append(make("b", "", "Parked while you read")); parked.forEach(t => box.append(make("div", "says", t))); card.append(box); }
    if (found.length || still.length) card.append(press("I\u2019m fine, carry on", () => { report("gaps", "carried on"); gapsClosed = true; const roll = tts.on && gapsOffered; updateGaps(); if (roll) goNext(); }, "quiet"));
    (document.getElementById("next") || document.getElementById("end")).before(card);
  }
  bumpLayout();
}
function offerGaps(){                     // the voice is about to turn the page: say so once, never get stuck
  updateGaps();
  const card = document.getElementById("gaps");
  if (!card || gapsOffered || !prefOn("questions")) return false;
  gapsOffered = true; clearHi(); card.scrollIntoView({block:"center", behavior:"smooth"});
  tts.timer = setTimeout(goNext, 20000);
  return true;
}
// After the test passage: which words slowed you down? Asked afterwards, so that
// reading itself is not interrupted. Exact answers, from every reader, on the same words.
function startTapping(){
  window.__tapping = 1;
  paragraphs().forEach(countRead);              // they have the whole passage in front of them now
  document.documentElement.classList.add("tapping");
  const c = document.querySelector("#text .recall"); if (c) c.remove();
  document.querySelector("#end button").textContent = "Done";
  const b = document.createElement("div");
  b.id = "tapbar"; b.innerHTML = "<span><b>One last thing.</b> Tap any word that slowed you down, or that you weren\u2019t sure of. None is fine too.</span>";
  const done = document.createElement("button"); done.textContent = "Done"; done.onclick = finishReading; b.append(done);
  document.body.append(b); window.scrollTo({top: 0}); bumpLayout();
}

// ---------------- parts: progress marks and quick questions, only if chosen ----------------
// A part is a few paragraphs, about 300 words. Two things can hang on it, each its own
// yes/no choice, both off until the reader turns them on:
//   rewards   -> a mark for every part really read, and a treat they picked at their goal.
//                Small, straight away, and about what they DID. Being told how you are doing
//                raises interest (d = .31-.33); being paid for something you already like lowers
//                it (d = -.36 to -.40) (Deci et al. 1999). So: no points, no streaks, nothing
//                is ever taken away, and the camera has no say in it.
//   questions -> "How was that part?" The answer is what struggle.py learns from.
// Neither ever stands inside the text.
const parts = [], tapsIn = new Map(), backIn = new Set();
window.__parts = [];                       // read by the recorder, in order
const looks = new Set();                   // parts the trained model expects were hard
window.looksHard = (n) => looks.add(n);
function setupParts(){
  if (document.documentElement.dataset.test) return;
  const size = +pref("stretch", 300); let cur = null;
  for (const p of paragraphs()){
    if (!cur) parts.push(cur = {n: parts.length + 1, ps: [], words: 0});
    cur.ps.push(p); cur.words += wordsIn(p);
    if (cur.words >= size) cur = null;
  }
  const last = parts[parts.length - 1], prev = parts[parts.length - 2];
  if (prev && last.words < size * .4){ prev.ps.push(...last.ps); prev.words += last.words; parts.pop(); }
  const want = pref("goal", "half");
  const goal = want === "all" ? parts.length : want === "short" ? 2 : Math.ceil(parts.length / 2);
  if (parts.length) parts[Math.min(goal, parts.length) - 1].goal = 1;
  applyChoices();
}
function applyChoices(){
  document.body.classList.toggle("asks", prefOn("questions"));
  document.body.classList.toggle("rewards", prefOn("rewards"));
  drawBeads(); syncTypoPanel();
}
function choose(key, on){ localStorage.setItem(key, on ? "1" : "0"); publishPrefs(); applyChoices(); bumpLayout(); }
function drawBeads(){
  const box = document.getElementById("beads"); if (!box) return;
  box.replaceChildren(...parts.map(p => { const b = document.createElement("i");
    b.className = (p.done ? "on" : "") + (p.goal ? " goal" : ""); return b; }));
  box.setAttribute("aria-label", parts.filter(p => p.done).length + " of " + parts.length + " parts read");
}
const wordsRead = () => parts.filter(p => p.done).reduce((n, p) => n + p.words, 0);
function checkParts(){
  const at = currentPar(), end = !tts.on && window.scrollY + window.innerHeight > document.documentElement.scrollHeight - 160;
  for (const part of parts){
    if (part.done) continue;
    const real = part.ps.filter(p => wordsIn(p) >= 15);
    if (!real.length || !real.every(enough)) continue;
    // still in it? The last part has nothing after it, so there time decides.
    if (part.ps.includes(at) && !(end && real.every(p => (chance.get(p) || 0) >= wordsIn(p) / Math.max(60, tts.wpm) * 60 * .7))) continue;
    partDone(part);
  }
}
function partDone(part){
  part.done = 1;
  const real = part.ps.filter(p => p.dataset.h), t = currentTypo();
  part.taps = part.ps.reduce((n, p) => n + (tapsIn.get(p) || 0), 0);
  part.back = part.ps.some(p => backIn.has(p)) ? 1 : 0;
  window.__parts.push({what: "stretch", n: part.n, words: part.words, taps: part.taps, back: part.back,
    away: part.ps.filter(p => (missed.get(p) || {}).why === "away").length, mode: window.__profile, voice: tts.on ? tts.wpm : 0,
    hard: +(real.reduce((s, p) => s + +p.dataset.h, 0) / (real.length || 1)).toFixed(3),
    room: {size: t.size, lead: t.lead, wsp: t.wsp, lsp: t.lsp, measure: t.measure}});
  drawBeads();
  if (prefOn("rewards")){
    window.__parts.push({what: "reward", n: part.n, of: parts.length, words: wordsRead(), goal: !!part.goal});
    if (part.goal) return goalReached(part);
  }
  partBar(part);
}
// One line at the bottom of the window. It never stops the voice and leaves by itself.
let barTimer = null;
function bar(text, buttons, ms, gone){
  const old = document.getElementById("partbar"); if (old) old.remove();
  clearTimeout(barTimer);
  if (!text) return;
  const el = document.createElement("div"); el.id = "partbar"; el.className = "ask"; el.setAttribute("role", "status");
  const s = document.createElement("span"); s.textContent = text; el.append(s);
  for (const [label, act] of buttons || []){
    const b = document.createElement("button"); b.textContent = label; b.onclick = () => { bar(); act(); }; el.append(b); }
  document.body.append(el);
  barTimer = setTimeout(() => { bar(); if (gone) gone(); }, ms);
}
function partBar(part){
  const busy = document.getElementById("ask") || document.querySelector(".recall.waiting") || document.getElementById("goal");
  const did = prefOn("rewards") ? "Part " + part.n + " read, " + wordsRead().toLocaleString() + " words so far. " : "";
  if (!prefOn("questions") || busy){ if (did) bar(did.trim(), [], 5000); return; }
  const felt = (a) => () => { window.__parts.push({what: "felt", n: part.n, felt: a}); if (a === "hard") offerEasier("Want the next part easier?", part); };
  // The question is always worded the same, whatever the app suspects: a leading
  // question would teach the model its own guess. Suspicion only acts on silence.
  bar(did + "How was that part?", [["Easy", felt("easy")], ["Okay", felt("okay")], ["Hard", felt("hard")]], 14000,
      () => { if (part.taps >= 3 || part.back || looks.has(part.n)) offerEasier("That looked like a heavy part. Want the next one easier?", part); });
}
const ROOM = {lead: [.1, 2.2], wsp: [.04, .3], lsp: [.01, .05], measure: [-5, 44]};      // one step, and where to stop
function offerEasier(text, part){
  const t = currentTypo(), said = (choice) => window.__parts.push({what: "easier", n: part.n, choice: choice}), opts = [];
  if (t.lead < ROOM.lead[1] - .01) opts.push(["More space", () => {
    const mode = window.__profile, before = JSON.stringify(TYPO[mode] || null);
    said("space"); moreSpace(t);
    bar("More space from here on, and next time too.", [["Put it back", () => {
      said("undo"); const b = JSON.parse(before); if (b) TYPO[mode] = b; else delete TYPO[mode]; keepPlace(); }]], 9000); }]);
  if (tts.on && tts.wpm > 90) opts.push(["Slower voice", () => { said("slower"); bumpWpm(-15); }]);
  if (opts.length) bar(text, opts.concat([["It\u2019s fine", () => said("no")]]), 14000);
}
function moreSpace(t){
  const m = TYPO[window.__profile] = TYPO[window.__profile] || {};
  for (const [k, [step, stop]] of Object.entries(ROOM)){
    if (k === "measure" && m.short) continue;
    m[k] = +(step > 0 ? Math.max(t[k], Math.min(stop, t[k] + step)) : Math.min(t[k], Math.max(stop, t[k] + step))).toFixed(3);
  }
  keepPlace();
}
// Changing the spacing moves every line. The line being read must not move.
function keepPlace(){
  localStorage.setItem("typo", JSON.stringify(TYPO)); stay(applyTypo); publishPrefs(); bumpLayout();
}
function goalReached(part){
  const treat = (pref("treat", "") || "").trim(), el = document.createElement("div"), b = document.createElement("b"), d = document.createElement("div"), row = document.createElement("div");
  bar(); el.id = "goal"; el.setAttribute("role", "status");
  b.textContent = "You reached your goal"; d.textContent = wordsRead().toLocaleString() + " words read." + (treat ? " Your treat: " + treat + "." : " Time for a break if you want one.");
  for (const [label, act] of [["Take a break", () => { if (tts.on) stopTTS(); nudge("Enjoy it. Your place is kept."); }], ["Keep reading", () => { if (prefOn("questions")) partBar(part); }]]){
    const x = document.createElement("button"); x.textContent = label; x.onclick = () => { el.remove(); act(); }; row.append(x); }
  el.append(b, d, row); document.body.append(el);
}

// ---------------- "my mind wandered" ----------------
// The camera can see that the eyes left the lines. It cannot see a thought, nor the word that set it
// off: only the reader knows. So there is one key for it, and naming the word is the record
// that can show a pattern later. About half of the thoughts people catch while reading or watching
// were set off by something in the text or film itself (Faber & D'Mello 2018, 88 people).
// Writing down what the thought is about and WHEN it gets its turn is not decoration: unfinished plans
// kept interrupting a reading task until people had made a concrete plan for them (Masicampo & Baumeister 2011).
let wander = null;
const parked = [];
function openWander(how){
  if (document.documentElement.dataset.test || wander) return;
  const voice = cardResume || tts.on; cardResume = false; closeWord(); hideWay(); bar();
  const old = document.getElementById("ask"); if (old) old.remove();
  for (const [id, close] of [["notes", showNotes], ["textpanel", showText]]) if (document.getElementById(id).classList.contains("open")) close(false);
  wander = {how: how, voice: voice ? [tts.par, tts.word] : null, sp: null, setOff: null};
  if (tts.on) stopTTS();
  if (window.CSS && CSS.highlights) CSS.highlights.delete("here");
  document.body.classList.add("wandering"); document.getElementById("drift").classList.add("on");
  const el = make("div"), top = make("div", "top"), ask = make("div", "ask2"), ta = make("textarea"), row = make("div", "row"), x = press("\u00d7", closeWander, "x");
  el.id = "wander"; el.setAttribute("role", "dialog"); el.setAttribute("aria-label", "My mind wandered");
  x.setAttribute("aria-label", "Close"); top.append(make("b", "", "It happens to everyone"), x);
  ask.append("Tap the last word you remember.");
  ta.rows = 2; ta.placeholder = "Want to keep the thought? Park it here, and say when it gets its turn: \u201ccall the bank tomorrow at 10\u201d";
  ta.setAttribute("aria-label", "Park the thought for later");
  ta.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter" && !e.shiftKey){ e.preventDefault(); endWander(); } if (e.key === "Escape") closeWander(); };
  row.append(press("Back to reading", endWander, "go")); el.append(top, ask, ta, row); document.body.append(el);
}
function pickWander(sp){
  for (const e of document.querySelectorAll(".lastword")) e.classList.remove("lastword");
  wander.sp = sp; wander.setOff = null; sp.classList.add("lastword");
  const ask = document.querySelector("#wander .ask2"), word = sp.innerText.trim().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "") || sp.innerText.trim();
  const choice = (label, v) => { const b = press(label, () => { wander.setOff = v; for (const o of ask.querySelectorAll("button")){ o.classList.toggle("on", o === b); o.setAttribute("aria-pressed", o === b); } }); b.setAttribute("aria-pressed", "false"); return b; };
  ask.replaceChildren(make("span", "", "Did \u201c" + word + "\u201d set it off?"), choice("Yes", true), choice("No", false));
}
function closeWander(){
  if (!wander) return null;
  const w = wander; wander = null;
  document.getElementById("wander").remove(); document.body.classList.remove("wandering"); document.getElementById("drift").classList.remove("on");
  for (const e of document.querySelectorAll(".lastword")) e.classList.remove("lastword");
  return w;
}
function endWander(){
  const thought = document.querySelector("#wander textarea").value.trim().slice(0, 300), w = closeWander(), all = w.sp ? sentenceSpans(w.sp) : [];
  const text = (es) => es.map(e => e.innerText.trim()).join(" "), home = w.sp && w.sp.closest("p");
  window.__parts.push({what: "wander", how: w.how, word: w.sp ? cleanWord(w.sp.innerText) || w.sp.innerText.trim() : "", set_off: w.setOff,
    say: text(all.slice(0, 40)), opening: home ? opening(home) : "", thought: thought, voice: w.voice ? 1 : 0});
  if (thought){ parked.push(thought); nudge("Parked. You\u2019ll see it again when you finish."); }
  if (w.sp){                                          // back to the start of that sentence
    const r = all[0].getBoundingClientRect(), H = window.innerHeight;
    if (r.top < H * .15 || r.bottom > H * .7) glide(r.top - H * .34);
    showSentence(w.sp);
  }
  if (w.voice) home ? speakFrom(parIndex(home), [...home.querySelectorAll("span[data-w]")].indexOf(all[0])) : speakFrom(...w.voice);
}

// ---------------- attention, progress, recall ----------------
// Long technical reading fails in a specific way: you keep looking at the page
// while your attention has left. Three counters against that, in increasing
// order of intrusiveness:
//   1. visible progress (how far, how much left, in YOUR minutes)
//   2. a focus spotlight that quiets everything except the passage you are on
//   3. a short recall prompt at section boundaries -- retrieval, not re-reading,
//      is what actually keeps attention and memory alive
function currentPar(){
  if (tts.on && paragraphs()[tts.par]) return paragraphs()[tts.par];     // the voice knows exactly
  const mid = window.innerHeight * 0.42;
  let best = null, bestD = 1e9;
  for (const p of document.querySelectorAll("#text p, #text pre")){
    const r = p.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight) continue;
    const d = Math.abs(r.top + Math.min(r.height, 200) / 2 - mid);
    if (d < bestD){ bestD = d; best = p; }
  }
  return best;
}
function markHere(){
  const p = currentPar();
  for (const el of document.querySelectorAll(".here")) el.classList.remove("here");
  if (p) p.classList.add("here");
}
function updateProgress(){
  const doc = document.documentElement;
  const done = Math.min(1, (window.scrollY + window.innerHeight) / doc.scrollHeight);
  document.getElementById("rail").style.width = (done * 100).toFixed(1) + "%";
  const words = document.querySelectorAll("#text p span[data-w]").length;
  const leftWords = Math.max(0, Math.round(words * (1 - done)));
  const mins = leftWords / Math.max(60, tts.wpm);
  document.getElementById("left").textContent =
    leftWords < 40 ? "nearly done" :
    (mins < 1 ? "under a minute left" : `about ${Math.ceil(mins)} min left at your pace`);
}
function setFocusing(on){
  document.body.classList.toggle("focusing", on);
  markHere();
  localStorage.setItem("focusing", on ? "1" : "");
  const b = document.getElementById("focusbtn");
  if (b){ b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }
}
// the ONLY way focus changes, from any of: F, Esc, the toolbar button, the
// nudge's exit link, or the eye tracker
function toggleFocus(force){
  const on = (force === undefined) ? !document.body.classList.contains("focusing") : force;
  setFocusing(on);
  if (!on){
    // a manual exit is a decision: do not let the tracker override it again
    localStorage.setItem("autofocus_off", "1"); publishPrefs();
    nudge("Spotlight off");
  }
}
// the recorder calls this from the eye tracker: "low" when the reader's gaze has
// been off the text for a while, "ok" when it comes back.
// The recorder calls this when the reader physically looks away (taking notes
// on paper, for instance) and when they come back. Away is not distraction:
// nothing gets dimmed, the voice simply waits for them.
window.setPresence = function(state){
  window.__presence = state;
  if (state === "away"){
    tts.paused = true;
    if (tts.on){ speechSynthesis.pause(); window.__ttsPaused = true; }
    nudge("Paused — take your time with your notes");
  } else if (state === "back"){
    tts.paused = false;
    if (window.__ttsPaused){ speechSynthesis.resume(); window.__ttsPaused = false; }
    const here = document.querySelector(".here") || document.querySelector(".speaking");
    if (here){
      here.classList.add("resume");
      setTimeout(() => here.classList.remove("resume"), 2600);
      nudge("Welcome back — you left off here");
    }
  }
};
// ---- when attention drifts: ask, never take over ----
// Focus mode is never switched on from here any more. Dimming the page
// uninvited is the thing the reader asked to have removed, and it came back once
// because this code read localStorage (forgotten every session) instead of the
// saved preference.
//   voice off -> ask whether the mind wandered, and offer the read-along
//   voice on  -> ask for the gist, and offer to go back to where the eyes left. Explaining the passage
//                at the moment attention drifts, then re-reading, improved
//                comprehension a WEEK later (Mills et al. 2020, d = .35 and .31).
// The voice keeps going while the question is up: a webcam gets this wrong often
// enough that a false alarm must cost nothing.
const PROMPT_GAP_MS = 240000;            // at most one question every 4 minutes
let lastPrompt = -1e12;
function report(kind, answer){ window.__offer = JSON.stringify({at: Date.now(), kind: kind, answer: answer}); }
function ask(kind, question, choices){
  if (document.getElementById("ask") || Date.now() - lastPrompt < PROMPT_GAP_MS) return;
  lastPrompt = Date.now();
  const el = document.createElement("div");
  el.id = "ask"; el.className = "ask nudge-like"; el.textContent = question + " ";
  const close = (answer) => { report(kind, answer); clearTimeout(timer); el.remove(); };
  for (const [label, answer, act] of choices.concat([["stop asking", "disabled",
        () => { choose("questions", false); nudge("I won't ask again. Turn it back on under Aa."); }]])){
    const b = document.createElement("button");
    b.textContent = label; b.dataset.answer = answer;
    b.onclick = () => { close(answer); if (act) act(); };
    el.appendChild(b);
  }
  const timer = setTimeout(() => close("ignored"), 20000);
  document.body.appendChild(el);
}
window.setAttention = function(level, at){           // at: [paragraph, word] where the eyes left the voice
  window.__attention = level;
  if (level !== "low" || !prefOn("questions")) return;
  if (document.querySelector(".recall.waiting")) return;      // already asking
  if (wander) return;
  if (!tts.on) ask("wander", "Did your mind wander?",
                   [["yes", "wandered", () => openWander("asked")], ["no, I was thinking", "thinking"], ["read to me from here", "accepted", resumeTTS]]);
  else ask("drift", "Can you say what this part is about?",
           [["yes, carry on", "with it"],
            ["take me back a bit", "went back", () => {
              const sp = at && paragraphs()[at[0]] && paragraphs()[at[0]].querySelectorAll("span[data-w]")[at[1]];
              if (!sp){ startFrom(Math.max(0, tts.par - 1)); return; }
              startFrom(at[0], undefined, [...paragraphs()[at[0]].querySelectorAll("span[data-w]")].indexOf(sentenceSpans(sp)[0])); }]]);
};
let nudgeTimer = null;
function nudge(msg, ms){
  let el = document.querySelector(".nudge");
  if (!el){ el = document.createElement("div"); el.className = "nudge"; document.body.appendChild(el); }
  el.textContent = msg;
  clearTimeout(nudgeTimer);
  nudgeTimer = setTimeout(() => el.remove(), ms || 3200);
}
// Say it back: one card per ~700 words. Spoken, not typed. Learners with dyslexia
// did worse than their peers when they had to TYPE answers from memory -- mostly
// from slower processing, not weaker memory -- and just as well when they SPOKE
// them (Wilschut et al. 2024, N = 118). Nothing is recorded and no microphone is
// used: the reader says it and rates it.
// The rating is a self-rating, so it is a signal about memory, not a test score.
const recalls = [];
function setupRecall(){
  let acc = 0, n = 0, start = 0;
  if (document.documentElement.dataset.test){      // test passage: one card, at the end,
    const last = paragraphs().pop();               // so nothing interrupts the reading itself
    if (last) last.after(recallCard(1, 0));
    return;
  }
  paragraphs().forEach((p, i) => {
    acc += p.querySelectorAll("span[data-w]").length;
    if (acc < 700) return;
    n += 1;
    p.after(recallCard(n, start));
    acc = 0; start = i + 1;
  });
}
function recallCard(n, start){
  const card = document.createElement("div");
  card.className = "recall"; card.dataset.n = n;
  const opening = [...paragraphs()[start].querySelectorAll("span[data-w]")].slice(0, 9)
                  .map(e => e.innerText.trim()).join(" ");
  const save = (item) => {
    recalls.push(Object.assign({at: n, opening: opening}, item));
    window.__recall = JSON.stringify(recalls);
    card.dataset.answered = "1";
  };
  const btn = (label, act, cls) => {
    const b = document.createElement("button");
    b.textContent = label; b.className = cls || ""; b.onclick = act; return b;
  };
  const show = (nodes) => { card.replaceChildren(...nodes); bumpLayout(); };   // height changed
  const row = (...bs) => { const r = document.createElement("div"); r.className = "choices"; r.append(...bs); return r; };
  const say = (tag, text, cls) => { const e = document.createElement(tag); e.textContent = text; e.className = cls || ""; return e; };
  const done = (text) => { show([say("div", text, "done")]); releaseVoice(card, 1200); };
  const again = () => {
    show(front()); delete card.dataset.answered;             // and ask again afterwards
    if (tts.on) startFrom(start);
    else paragraphs()[start].scrollIntoView({block:"center", behavior:"smooth"});
  };
  const rate = (rating) => {
    save({how: "said", rating: rating});
    if (rating === "got it"){ done("\u2713 Good. Carrying on."); return; }
    holdTimer(card, 30000);
    show([say("b", "That happens. Want to go over that part again?"),
          row(btn("read it again", again), btn("carry on", () => done("Carrying on.")))]);
  };
  const type = () => {
    clearTimeout(tts.timer);                                 // no rush while typing
    const ta = document.createElement("textarea");
    ta.placeholder = "from memory, in your own words";
    show([say("b", "What was that part about?"), ta,
          row(btn("save", () => { if (!ta.value.trim()) return;
                                  save({how: "typed", text: ta.value.trim()}); done("\u2713 Saved with your notes."); }))]);
    ta.focus();
  };
  const front = () => [
    say("b", "Say it back"),
    say("div", "Out loud, in one sentence: what was that part about? Nothing is recorded."),
    row(btn("got it", () => rate("got it")), btn("partly", () => rate("partly")), btn("lost it", () => rate("lost it")),
        btn("type it instead", type, "quiet"),
        btn("skip", () => { report("recall", "skipped"); card.dataset.answered = "1"; done("Skipped."); }, "quiet"))];
  card.append(...front());
  return card;
}
// The voice used to read straight past these cards and scroll them away, so
// anyone using the read-along never got to answer one. Now it waits -- and after
// 30 s carries on by itself, so it can never get stuck.
let heldAt = null;                       // {card, next} while the voice is waiting
function holdForRecall(card, next){
  heldAt = {card: card, next: next};
  card.classList.add("waiting"); clearHi();
  card.scrollIntoView({block:"center", behavior:"smooth"});
  holdTimer(card, 30000);
}
function holdTimer(card, ms){
  if (!heldAt || heldAt.card !== card) return;
  clearTimeout(tts.timer);
  tts.timer = setTimeout(() => {
    if (tts.paused){ holdTimer(card, 5000); return; }        // looked away: keep waiting
    if (!card.dataset.answered) report("recall", "no answer");
    releaseVoice(card, 0);
  }, ms);
}
function releaseVoice(card, delay){
  if (!heldAt || heldAt.card !== card) return;               // voice was not waiting here
  const next = heldAt.next;
  clearTimeout(tts.timer);
  // the short delay also lets the recorder pick the answer up before a chapter change
  tts.timer = setTimeout(() => { dropHold(); if (tts.on) speakPar(next, 0); }, delay);
}
function dropHold(){ if (heldAt) heldAt.card.classList.remove("waiting"); heldAt = null; }
document.addEventListener("scroll", () => { updateProgress(); markHere(); }, {passive: true});
document.addEventListener("mousemove", markHere, {passive: true});
setInterval(markHere, 1200);   // and while the voice reads and nothing else moves

// ---------------- highlighting + notes ----------------
// One highlight = one note. Select a sentence with the mouse (or press M to take
// the sentence you are on) and it becomes a single entry you can tag, annotate
// and delete. Marks are stored as {id: {ws:[word ids], text, note, tag}} so a
// highlight spanning twenty words is still ONE note, not twenty.
const TAGS = ["question", "definition", "important", "todo"];
let lastMark = null;
let marks = JSON.parse(localStorage.getItem("marks") || "{}");
// migrate the old one-word-per-note format
for (const id of Object.keys(marks)) if (!marks[id].ws) marks[id].ws = [+id];

function spanOf(id){ return document.querySelector(`#text span[data-w="${id}"]`); }
function saveMarks(){
  localStorage.setItem("marks", JSON.stringify(marks));
  window.__marks = JSON.stringify(Object.keys(marks).map(k => ({
    w: +k, ws: marks[k].ws, note: marks[k].note || "",
    text: marks[k].text, tag: marks[k].tag || null })));
  renderNotes();
}
function paintMark(id){
  const m = marks[id];
  if (!m) return;
  for (const w of m.ws){
    const sp = spanOf(w);
    if (!sp) continue;
    sp.classList.add("marked");
    for (const t of TAGS) sp.classList.remove("tag-" + t);
    if (m.tag) sp.classList.add("tag-" + m.tag);
    sp.classList.toggle("hasnote", !!(m.note || "").trim());
    sp.dataset.mark = id;
  }
}
function removeMark(id){
  for (const w of (marks[id] || {}).ws || []){
    const sp = spanOf(w);
    if (!sp) continue;
    sp.classList.remove("marked", "hasnote", ...TAGS.map(t => "tag-" + t));
    delete sp.dataset.mark;
  }
  delete marks[id];
  saveMarks();
}
function addMark(spans){
  spans = spans.filter(Boolean);
  if (!spans.length) return;
  const ws = spans.map(sp => +sp.dataset.w).sort((x, y) => x - y);
  // if this overlaps an existing highlight, replace it rather than stacking
  for (const id of Object.keys(marks))
    if (marks[id].ws.some(w => ws.includes(w))) removeMark(id);
  const id = ws[0];
  marks[id] = {ws, text: spans.map(sp => sp.innerText).join(" ").trim(), note: "", tag: null};
  paintMark(id);
  saveMarks();
  lastMark = id;
  nudge("Highlighted — press U to undo");
  return id;
}
// the sentence around a word, inside its own paragraph
function sentenceSpans(sp){
  if (!sp) return [];
  const sibs = [...sp.parentElement.querySelectorAll("span[data-w]")];
  let i = sibs.indexOf(sp);
  if (i < 0) return [sp];
  let start = i, end = i;
  while (start > 0 && !/[.!?]["')]?$/.test(sibs[start - 1].innerText)) start--;
  while (end < sibs.length - 1 && !/[.!?]["')]?$/.test(sibs[end].innerText)) end++;
  return sibs.slice(start, end + 1);
}
// what the mouse selected, snapped to whole words
function selectedSpans(){
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return [];
  const range = sel.getRangeAt(0);
  const host = document.getElementById("text");
  if (!host.contains(range.commonAncestorContainer)) return [];
  return [...host.querySelectorAll("span[data-w]")]
    .filter(sp => range.intersectsNode(sp));
}
// Where the press started, so a stray click or a double-click cannot become a
// permanent highlight. Reading involves a lot of incidental clicking; before
// this, every one of them left a coloured band in the text.
let pressAt = null;
document.addEventListener("mousedown", (e) => { pressAt = [e.clientX, e.clientY]; });
document.addEventListener("mouseup", (e) => {
  const dragged = pressAt && Math.hypot(e.clientX - pressAt[0], e.clientY - pressAt[1]) > 12;
  pressAt = null;
  if (!dragged || wander) { window.getSelection().removeAllRanges(); return; }
  const spans = selectedSpans();
  if (spans.length){
    const id = addMark(spans);
    window.getSelection().removeAllRanges();
    showNotes(true);
    const el = document.querySelector(`#notelist [data-note="${id}"] textarea`);
    if (el) el.focus();
  }
});

function renderNotes(){
  const list = document.getElementById("notelist");
  if (!list) return;
  const filter = (document.getElementById("tagfilter") || {}).value || "all";
  const ids = Object.keys(marks).map(Number).sort((x, y) => x - y)
                    .filter(id => filter === "all" || marks[id].tag === filter);
  list.innerHTML = "";
  if (!ids.length){
    list.innerHTML = "<i>Nothing highlighted yet.<br>Select a sentence with the mouse, "
                   + "or press M to take the sentence you are reading.</i>";
    return;
  }
  for (const id of ids){
    const m = marks[id];
    const d = document.createElement("div");
    d.className = "note";
    d.dataset.note = id;

    const del = document.createElement("button");
    del.className = "del"; del.title = "delete this highlight"; del.innerHTML = "&times;";
    del.onclick = (ev) => { ev.stopPropagation(); removeMark(id); };
    d.appendChild(del);

    const quote = document.createElement("b");
    quote.textContent = "“" + m.text + "”";
    quote.onclick = () => { const sp = spanOf(m.ws[0]);
                            if (sp) sp.scrollIntoView({block: "center", behavior: "smooth"}); };
    d.appendChild(quote);

    const tagbar = document.createElement("div");
    tagbar.className = "tags";
    for (const t of TAGS){
      const b = document.createElement("button");
      b.textContent = t;
      if (m.tag === t) b.classList.add("on");
      b.onclick = (ev) => { ev.stopPropagation();
                            m.tag = (m.tag === t) ? null : t; paintMark(id); saveMarks(); };
      tagbar.appendChild(b);
    }
    d.appendChild(tagbar);

    const ta = document.createElement("textarea");
    ta.value = m.note || ""; ta.placeholder = "your note...";
    ta.onchange = () => { m.note = ta.value; paintMark(id); saveMarks(); };
    d.appendChild(ta);
    list.appendChild(d);
  }
}
function restoreMarks(){
  for (const id of Object.keys(marks)) paintMark(id);
  const f = document.getElementById("tagfilter");
  if (f) f.onchange = renderNotes;
  renderNotes(); saveMarks();
}
// M takes the sentence you are on: the spoken one if the voice is reading,
// otherwise the one nearest the middle of the screen.
function currentWord(){
  const spoken = document.querySelector(".speaking");
  if (spoken) return spoken;
  const mid = window.innerHeight / 2;
  let best = null, bestD = 1e9;
  for (const sp of document.querySelectorAll("#text p span[data-w]")){
    const r = sp.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight) continue;
    const d = Math.abs(r.top + r.height / 2 - mid);
    if (d < bestD){ bestD = d; best = sp; }
  }
  return best;
}
function showNotes(open){
  const panel = document.getElementById("notes");
  const want = (open === undefined) ? !panel.classList.contains("open") : open;
  if (want){ const tp = document.getElementById("textpanel");
             if (tp){ tp.classList.remove("open"); document.body.classList.remove("text-open"); } }
  panel.classList.toggle("open", want);
  stay(() => document.body.classList.toggle("notes-open", want));
  bumpLayout();
}
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA"){
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.key === "m" || e.key === "M"){
    const id = addMark(sentenceSpans(currentWord()));
    if (id !== undefined) nudge("Sentence highlighted — press N to write a note");
  }
  if (e.key === "n" || e.key === "N") showNotes();
  if (e.key === "t" || e.key === "T") showText();
  if ("1234".includes(e.key) && e.key !== "" && lastMark !== null && marks[lastMark]){
    const t = TAGS[+e.key - 1];
    marks[lastMark].tag = (marks[lastMark].tag === t) ? null : t;
    paintMark(lastMark); saveMarks();
    nudge(marks[lastMark].tag ? "Tagged: " + t : "Tag removed");
  }
  if (e.key === "u" || e.key === "U"){
    if (lastMark !== null && marks[lastMark]){ removeMark(lastMark); lastMark = null;
      nudge("Highlight removed"); }
  }
  if (document.getElementById("help").open) return;      // Esc there just closes the card
  if (e.key === "Escape" && wander){ closeWander(); return; }
  if ((e.key === "d" || e.key === "D") && !e.metaKey && !e.ctrlKey && !e.altKey){ wander ? closeWander() : openWander("key"); return; }
  if (e.key === "Escape" && wordCard){ closeWord(); return; }
  if (e.key === "f" || e.key === "F") toggleFocus();
  if (e.key === "?") document.getElementById("help").showModal();
  if (e.key === "Escape"){
    if (document.body.classList.contains("focusing")) toggleFocus(false);
    else { showNotes(false); showText(false); }
  }
});

// ---------------- continuous read-along ----------------
// One decision at the top, then it flows: paragraph n ends -> n+1 begins,
// the page scrolls itself, and the spoken word is highlighted so eyes and
// voice stay locked together. Default pace = the reader's measured wpm.
// tts.par + tts.word IS the position. Before, only the paragraph was kept, so
// "resume" meant "say that whole paragraph again from the top" -- she could lose
// sixty words she had already listened to. gen kills stale chains: cancel() makes
// the dying utterance fire its handler, which used to queue the NEXT paragraph a
// moment later and hijack whatever she had just started.
const tts = { on:false, par:0, word:0, gen:0, paused:false,
              wpm:+(pref("wpm", DEFAULT_WPM)) };
// one stop path for everyone. cancel() alone leaves an engine that the eye
// tracker paused still paused, so the next speak() is silent under a lit button.
function haltEngine(){
  tts.gen += 1;
  clearTimeout(tts.timer);
  dropHold();
  tts.ahead = -1;
  speechSynthesis.cancel();
  if (!tts.paused) speechSynthesis.resume();
}
function publish(){                    // the recorder polls this and logs changes
  window.__tts = JSON.stringify({on:tts.on, wpm:tts.wpm});
  updateTTSUI();
}
function updateTTSUI(){
  const p = document.getElementById("play");
  p.innerHTML = tts.on ? ICONS.stop + "Stop" : ICONS.play + "Read along";
  p.classList.toggle("on", tts.on);
  document.getElementById("wpm").textContent = tts.wpm + " wpm";
}
function paragraphs(){ return [...document.querySelectorAll("#text p")]; }
// The only way to name a paragraph is to ask the list the player actually walks.
// A build-time index counted every block (headings and code blocks too), so on a
// chapter with code EVERY speaker icon pointed somewhere else -- and the ones
// past the end quietly navigated to the next chapter.
function parIndex(el){ return paragraphs().indexOf(el.closest("p")); }
// Where the voice is, in the same document coordinates the recorder uses for
// word boxes. This is the ground truth the project has never had: while she
// follows the read-along, every spoken word is a place we know she is probably
// looking. It cannot be perfect -- she may run ahead of the voice or glance
// away -- but across thousands of words the BIAS and SPREAD of the gaze
// estimate become measurable, which is the only way to tell whether a fix to
// the tracking actually made it more accurate rather than just more confident.
function publishSpoken(span){
  if (!span) return;
  const r = span.getBoundingClientRect();
  // This page scrolls the window itself (see the progress rail, which reads
  // window.scrollY). The recorder's scroller() hunt is for other people's
  // pages, where the scrolling element can be a div -- it does not exist here.
  const top = window.scrollY || document.documentElement.scrollTop || 0;
  const left = window.scrollX || document.documentElement.scrollLeft || 0;
  window.__spoken = JSON.stringify({
    x: Math.round(r.left + r.width / 2 + left),
    y: Math.round(r.top + r.height / 2 + top),
    w: Math.round(r.width), h: Math.round(r.height),
    par: tts.par, word: tts.word, t: Date.now()
  });
}

const unsay = () => { for (const s of document.querySelectorAll(".speaking")) s.classList.remove("speaking"); };
function clearHi(){ unsay(); if (voiceMark) voiceMark.classList.remove("on"); }
let voiceMark = null, markAt = null;
function markWord(span, still){                 // the mark glides along the line, and appears at the start of the next
  if (!voiceMark){ voiceMark = document.createElement("div"); voiceMark.id = "voicemark"; document.body.appendChild(voiceMark);
    new ResizeObserver(() => { const s = document.querySelector("#text .speaking"); if (s && tts.on) markWord(s, true); }).observe(document.getElementById("text")); }
  const r = span.getClientRects()[0]; if (!r) return;
  const x = r.left + window.scrollX - 4, y = r.top + window.scrollY - 1, on = voiceMark.classList.contains("on");
  const jump = still || !on || !markAt || Math.abs(y - markAt) > r.height * .5;
  if (jump){ voiceMark.classList.add("jump"); if (!still) voiceMark.classList.remove("on"); }
  voiceMark.style.width = r.width + 8 + "px"; voiceMark.style.height = r.height + 1 + "px";
  voiceMark.style.transform = `translate(${x}px,${y}px)`; markAt = y;
  if (jump){ voiceMark.getBoundingClientRect(); voiceMark.classList.remove("jump"); }
  voiceMark.classList.add("on");
}
function stopTTS(){ tts.on = false; haltEngine(); clearHi(); publish(); }
// resume from the word she was on, in the paragraph she was in -- unless she has
// scrolled somewhere else entirely, in which case start from what she is looking at
function resumePoint(){
  const pars = paragraphs();
  const stopped = pars[tts.par];
  if (stopped){
    // "still roughly where she left it" -- one screen of slack, because the
    // karaoke scroll is animated and may still be settling when she hits stop.
    const r = stopped.getBoundingClientRect();
    const slack = window.innerHeight;
    if (r.bottom > -slack && r.top < window.innerHeight + slack) return [tts.par, tts.word];
  }
  const here = currentPar();
  const i = here ? pars.indexOf(here) : 0;
  return [i < 0 ? 0 : i, 0];
}
function resumeTTS(){
  const [i, w] = resumePoint();
  // She pressed play herself, so she is plainly back at the page: clear the
  // eye-tracker's "away" pause first, or speak() goes into a paused engine and
  // she gets silence under a lit stop button.
  tts.paused = false; window.__ttsPaused = false;
  haltEngine(); tts.on = true; tts.until = null; publish(); speakPar(i, w);
  if (voices().length && !voices().some(natural) && !sessionStorage.getItem("basicvoice")){       // once per reading
    sessionStorage.setItem("basicvoice", "1"); nudge("This is a basic voice. Aa shows how to get a smoother one, free.", 6000); }
}
function restartHere(){          // voice or speed changed mid-sentence
  if (!tts.on) return;
  haltEngine(); speakPar(tts.par, tts.word);
}
function bumpWpm(d){
  tts.wpm = Math.min(320, Math.max(60, tts.wpm + d));
  localStorage.setItem("wpm", tts.wpm); publish(); publishPrefs();
  restartHere();                                  // take effect from this word on
}
function startFrom(i, until, word){          // until: the last paragraph to read, if only a part is wanted
  // Reject an index that is not a paragraph of THIS page: only the read-along
  // chain itself may reach speakPar's end-of-chapter branch, which navigates.
  if (!(i >= 0 && i < paragraphs().length)) { stopTTS(); return; }
  tts.paused = false; window.__ttsPaused = false;   // an explicit start beats "away"
  if (paragraphs()[i].dataset.read) backIn.add(paragraphs()[i]);       // going over it again
  speakFrom(i, word || 0, until);
}
function speakFrom(i, word, until){
  tts.paused = false; window.__ttsPaused = false;
  haltEngine(); tts.on = true; tts.until = until === undefined ? null : until; publish(); speakPar(i, word);
}
// macOS ships several voice tiers. The default is the flat robotic one; the
// Siri / Premium / Enhanced voices are markedly more human. Pick the best
// available once, and let the reader change it.
// macOS also lists joke voices (Bubbles, Bad News, Zarvox): nobody studies with those.
const JOKES = /^(albert|bad news|bahh|bells|boing|bubbles|cellos|good news|jester|organ|superstar|trinoids|whisper|wobble|zarvox)(?![a-z])/i;
const voices = () => speechSynthesis.getVoices().filter(v => v.lang.startsWith("en") && !JOKES.test(v.name));
const natural = v => /siri|premium|enhanced|natural|neural/i.test(v.name);
const plain = v => v.name.replace(/ \(.*\)/, "") + (/UK|Kingdom/.test(v.name) ? " (UK)" : "");
function bestVoice(){
  const vs = voices();
  if (!vs.length) return null;
  const saved = pref("voice", null);
  if (saved) { const hit = vs.find(v => v.name === saved); if (hit) return hit; }
  const rank = v => (/siri/i.test(v.name) ? 0 :
                     /premium|enhanced|natural|neural/i.test(v.name) ? 1 :
                     /samantha|ava|allison|serena|zoe|evan|tom/i.test(v.name) ? 2 : 3);
  return vs.sort((a, b) => rank(a) - rank(b))[0];
}
function fillVoiceMenu(){
  const sel = document.getElementById("voice");
  const best = bestVoice(), first = v => (best && v.name === best.name ? 2 : 0) + natural(v);
  const vs = voices().sort((a, b) => first(b) - first(a));
  if (!vs.length || sel.options.length) return;
  for (const v of vs){
    const o = document.createElement("option");
    o.value = v.name; o.textContent = plain(v) + (natural(v) ? " \u2013 natural" : "");
    if (best && v.name === best.name) o.selected = true;
    sel.appendChild(o);
  }
  const say = document.getElementById("voicenote"), saved = pref("voice", null), gone = saved && !vs.some(v => v.name === saved);
  say.textContent = (gone ? saved + " isn\u2019t on this Mac, so " + plain(best) + " reads instead. " : "")
    + (vs.some(natural) ? "" : "Only basic voices are installed. For a natural one (free): System Settings, Accessibility, "
       + "Read & Speak, System voice, Manage Voices, English, then Zoe or Ava with \u201cPremium\u201d. It is used from your next reading.");
  say.hidden = !say.textContent;
}
speechSynthesis.onvoiceschanged = fillVoiceMenu;

function goNext(){
  const a = document.getElementById("next");
  if (!a) return false;
  // carry the read-along state over the boundary: if the voice was reading,
  // the next chapter starts reading itself
  if (tts.on) sessionStorage.setItem("autoplay", "1");
  location.href = a.getAttribute("href");
  return true;
}
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowRight" && (e.metaKey || e.altKey)) goNext();
});

// The page used to glide on almost every word to hold the voice mid-screen. Text
// that never stands still is hard to hold on to, and it hid up/down eye movement
// from the camera. Then it jumped nearly half a screen at once, and the reader lost the
// voice. Now it stands still for a few lines, and when the voice starts a new one low on
// the screen, it rolls up slowly with the mark on the word all the way.
let rolling = 0;
function keepInView(span){
  const r = span.getBoundingClientRect(), h = window.innerHeight;
  if (rolling || (r.top > h * .14 && r.bottom < h * .6)) return;
  const by = r.top - h * .34, from = window.scrollY, t0 = performance.now();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches){ window.scrollBy({top: by, behavior: "instant"}); return; }
  const ms = Math.min(1600, 700 + Math.abs(by) * 1.6), me = rolling = t0;
  const step = (now) => {
    if (rolling !== me) return;                    // the reader scrolled: theirs wins
    const u = Math.min(1, Math.max(0, (now - t0) / ms));
    window.scrollTo({top: from + by * (1 - Math.cos(Math.PI * u)) / 2, behavior: "instant"});
    if (u < 1) requestAnimationFrame(step); else rolling = 0;
  };
  requestAnimationFrame(step);
}
for (const e of ["wheel", "touchstart", "mousedown", "keydown"]) document.addEventListener(e, () => { rolling = 0; }, {passive: true});
// The next paragraph is handed over while this one is still being read, so the voice goes on
// after a breath, as between two sentences. Waiting for the end first left a silence of more
// than a second, with a natural voice even longer.
function speakPar(i, startWord){
  const pars = paragraphs();
  if (!tts.on || i >= pars.length) {
    // finished the chapter while reading aloud -> roll straight into the next
    if (tts.on && i >= pars.length && document.getElementById("next")) { if (!offerGaps()) goNext(); return; }
    stopTTS(); return;
  }
  tts.par = i; tts.word = startWord || 0; tts.ahead = -1;
  speechSynthesis.speak(sayPar(i, startWord));
}
function sayPar(i, startWord){
  const pars = paragraphs(), myGen = tts.gen;
  const all = [...pars[i].querySelectorAll("span[data-w]")];
  const from = Math.max(0, Math.min(startWord || 0, Math.max(all.length - 1, 0)));
  const spans = all.slice(from);
  // Speak one SENTENCE at a time. A whole paragraph in one utterance makes the
  // synthesiser run out of breath and flatten its intonation; sentence-sized
  // chunks let it shape each one, and the gaps land where a human would pause.
  let text = "", starts = [];
  // data-say carries the spoken form of rendered maths, so the voice says
  // "beta one", not the letter shapes and not "backslash b e t a".
  for (const sp of spans) { starts.push(text.length);
                            text += (sp.dataset.say || sp.innerText) + " "; }
  const u = new SpeechSynthesisUtterance(text);
  const v = bestVoice(); if (v) u.voice = v;
  u.rate = tts.wpm / 180;                        // rate 1.0 ~ 180 wpm
  u.pitch = 1.0;
  u.volume = 1.0;
  const card = () => { const c = pars[i].nextElementSibling;
    return c && c.classList.contains("recall") && !c.dataset.answered && prefOn("questions") ? c : null; };
  u.onstart = () => {
    if (myGen !== tts.gen || !tts.on) return;
    tts.par = i; tts.word = from;
    if (i + 1 < pars.length && i !== tts.until && !card() && tts.ahead <= i){ tts.ahead = i + 1; speechSynthesis.speak(sayPar(i + 1, 0)); }
  };
  u.onboundary = (e) => {
    if (myGen !== tts.gen) return;                 // a stale utterance talking
    if (e.name && e.name !== "word") return;
    let k = starts.findIndex(st => st > e.charIndex) - 1;
    if (k < -1+1 && starts[starts.length-1] <= e.charIndex) k = starts.length-1;
    if (k >= 0) { unsay(); tts.par = i; tts.word = from + k; spans[k].classList.add("speaking"); markWord(spans[k]);
                  if (document.body.classList.contains("focusing")){
                    for (const el of document.querySelectorAll(".here")) el.classList.remove("here");
                    pars[i].classList.add("here");     // spotlight follows the voice
                  }
                  keepInView(spans[k]);
                  publishSpoken(spans[k]); }
  };
  u.onend = () => {
    if (myGen !== tts.gen || !tts.on || tts.ahead > i) return;      // cancelled, or the next one is already on its way
    if (i === tts.until){ tts.until = null; stopTTS(); partHeard(); return; }
    tts.timer = setTimeout(() => {
      if (myGen !== tts.gen || !tts.on || tts.paused) return;
      if (card()) holdForRecall(card(), i + 1); else speakPar(i + 1, 0);
    }, 150);
  };
  return u;
}
"""


def _steps(spans, heavy, size=44, tail=18):
    """Give a long paragraph a breathing space at the end of a sentence, sooner when
    the passage is hard: a hard word counts double. Nothing is moved, cut or
    emphasised, so no word looks more important than another."""
    text = [html.unescape(re.sub(r"<[^>]+>", "", s)).strip() for s in spans]
    out, load = [], 0
    for i, s in enumerate(spans):
        out.append(s)
        load += 2 if i in heavy else 1
        if (load >= size and len(spans) - i - 1 >= tail and re.search(r"[.!?][\"\u201d')]?$", text[i])
                and re.match(r"[\"\u201c'(]?[A-Z]", text[i + 1]) and not re.search(r"\b(?:al|vs|Fig|Dr|Eq|e\.g|i\.e)\.$", text[i])):
            out.append("<span class='step' aria-hidden='true'></span>")
            load = 0
    return out


def _words_to_know(prose, gloss, memory, model, most=5):
    """A short list to read BEFORE the chapter: words asked about earlier that come
    up here again, then words the model expects to be hard and that this chapter
    keeps using. Learning a text's key words first helps readers follow it, and
    helps most when reading is hard work (Elleman et al. 2009)."""
    from recorder import words as _words
    count = {}
    for w in map(_words.clean, prose):
        if w in gloss:
            b = gloss[w]["base"]
            n, longest = count.get(b, (0, w))
            count[b] = (n + 1, min(longest, w, key=len))
    again = sorted((b for b in count if b in memory["active"]), key=lambda b: -count[b][0])[:most]
    new = [b for b in sorted(count, key=lambda b: -hardness(count[b][1], model))
           if gloss[count[b][1]].get("sure") and b not in memory["active"] and b not in memory["known"] and count[b][0] >= 2
           and len(b) > 5][:most - len(again)] if model or not again else []

    def row(b):
        g = gloss[count[b][1]]
        meaning = g["own"] or (g.get("special") if g.get("field") == "statistics" else "") or g.get("everyday") or g.get("special", "")
        return (f"<div><b>{html.escape(b)}</b><span>{html.escape(meaning)}</span></div>")
    if not (again or new):
        return ""
    return (f"<details class='know'{' open' if again else ''}><summary>Words to know first</summary>"
            + ("<h5>You asked about these before</h5>" + "".join(map(row, again)) if again else "")
            + ("<h5>This chapter uses these a lot</h5>" + "".join(map(row, new)) if new else "") + "</details>")


def build_page(text_path, out_dir, wpm=135, model=None, profile="comfort",
               next_href=None, next_title=None, prefs=None, density=0.12, test=False,
               memory=None):
    """text/markdown file -> adaptive html page. Returns the output path.
    wpm: the reader's own measured pace (recorder computes it from their
    best-calibrated sessions); becomes the read-along default speed."""
    global _MODEL
    _MODEL = model                       # used by hardness() for every word below
    raw = open(text_path, encoding="utf-8", errors="replace").read()
    # split on blank lines, but keep ```fenced``` blocks whole
    parts, buf, in_code = [], [], False
    for line in raw.split("\n"):
        if line.strip().startswith("```"):
            if in_code:
                buf.append(line); parts.append("\n".join(buf)); buf, in_code = [], False
            else:
                if buf: parts.append("\n".join(buf))
                buf, in_code = [line], True
            continue
        if in_code:
            buf.append(line)
        elif line.strip():
            buf.append(line)
        else:
            if buf: parts.append("\n".join(buf))
            buf = []
    if buf: parts.append("\n".join(buf))
    paragraphs = [p for p in parts if p.strip()]
    memory = memory or {"active": set(), "known": set(), "own": {}, "lost": [], "drift": [], "skipped": []}
    from recorder import words as _words
    gloss = {}                           # word on the page -> what its card says

    # ADAPTIVE THRESHOLD: "hard" is the hardest ~12% of THIS document's words, not
    # everything over a fixed score. The words themselves are never marked; they
    # decide how soon a long paragraph gets a breathing space (see _steps).
    prose_words, table_words = [], []
    for par in paragraphs:
        if par.lstrip().startswith("```") or re.match(r"\s*!\[[^\]]*\]\(", par):
            continue
        if read_table(par):
            table_words += re.sub(r"[*`|]", " ", par).split()
            continue
        prose_words += [w for w in re.sub(r"[*`#]", "", par).split()]
    scores = sorted(hardness(w, model) for w in prose_words if len(w) > 2) or [0.6, 0.75]
    d = min(0.30, max(0.02, density))          # share of words to mark at all
    cut_hard = scores[int((1 - d) * (len(scores) - 1))]

    if not test:                         # the test passage gets no help: it is the measurement
        for w in {_words.clean(w) for w in prose_words + table_words}:
            g = _words.define(w)
            base = g["base"] if g else w
            if g or base in memory["own"]:
                gloss[w] = {**(g or {"base": w}), "own": memory["own"].get(base, "")}
    lost = [o.split() for o in memory["lost"]]
    drift = [o.split() for o in memory.get("drift", [])]
    skipped, passing = [o.split() for o in memory.get("skipped", [])], False
    know = _words_to_know(prose_words, gloss, memory, model)
    plain = {"coef": COEF, "intercept": INTERCEPT}       # an average reader, to see what the reader's own model changes
    usual = sorted(hardness(w, plain) for w in prose_words if len(w) > 2) or [0.6, 0.75]
    cut_usual = usual[int((1 - d) * (len(usual) - 1))]
    listed = lambda h: set(re.findall(r"<div><b>([^<]+)</b>", h))  # noqa: E731
    a, b = listed(know), listed(_words_to_know(prose_words, gloss, memory, plain))
    swapped = max(len(a - b), len(b - a))
    spaces, moved, tapped, earlier = 0, 0, set(), 0

    widx = 0
    body = []

    def cell(text):
        """The words of a table cell, each in its own span, so they can be tapped and highlighted."""
        nonlocal widx
        out = []
        text, maths = _protect_math(text)
        for w, style in _tokenize(text):
            sent = _SENT_RE.match(w)
            if sent:
                frag, spoken = render_math(maths[int(sent.group(2))][0])
                out.append(f'<span data-w="{widx}" class="math" data-say="{html.escape(spoken, quote=True)}">'
                           f"{html.escape(sent.group(1))}{frag}{html.escape(sent.group(3))}</span>")
            else:
                w = w if style == "codeword" else w.strip("*`") or w
                out.append(f'<span data-w="{widx}"' + (f' class="{style}"' if style else "") + f">{html.escape(w)}</span>")
            widx += 1
        return " ".join(out)

    for par in paragraphs:
        # CODE AND OUTPUT: never restyled, never re-spaced, never read aloud.
        # Code is not prose -- letter-spacing and word-wrapping destroy its
        # meaning, and "hard word" styling on a variable name is nonsense.
        # Each LINE gets one span so gaze still maps to it.
        if par.lstrip().startswith("```"):
            lines = [l for l in par.split("\n") if not l.strip().startswith("```")]
            rendered = []
            for line in lines:
                rendered.append(f'<span data-w="{widx}" class="cl">{html.escape(line)}</span>')
                widx += 1
            body.append("<pre class='code'><code>" + "".join(rendered) + "</code></pre>")   # each line is its own block
            continue
        # TABLES: the author's rows and columns, never read aloud
        table = read_table(par)
        if table:
            caption, head, rows = table
            side = not head[0] and any(head)               # an empty corner: the first column names the rows
            t = "<div class='tbl' tabindex='0' role='region' aria-label='Table'><table>"
            t += f"<caption>{cell(caption)}</caption>" if caption else ""
            t += "<thead><tr>" + "".join(f"<th scope='col'>{cell(c)}</th>" if c else "<td></td>" for c in head) + "</tr></thead>" if any(head) else ""
            body.append(t + "<tbody>" + "".join("<tr>" + "".join(
                f"<th scope='row'>{cell(c)}</th>" if side and not i and c else f"<td>{cell(c)}</td>" for i, c in enumerate(r)) + "</tr>"
                for r in rows) + "</tbody></table></div>")
            continue
        # (this used to strip # and ** as "noise" -- that was the bug that made
        # the adaptive page lose every heading and every bolded term)
        # FIGURES: a plot is the point of a stats chapter. Rendered as a block,
        # never word-spanned (there are no words to track inside a picture) and
        # never read aloud; the caption stays trackable prose.
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)(?:\{w=(\d+)\})?\s*(?:\n(.+))?$", par.strip(), re.S)
        if m_img:
            alt, src, given, said = m_img.groups()
            size, cap = picture_size(os.path.join(os.path.dirname(text_path), src)), ""
            wide = min(int(given) if given else size[0] if size else FIG_MAX, FIG_MAX)
            # The author's caption, or a description that is one ("Figure 3.1: ..."). Any other
            # description was written for screen readers and stays where they find it.
            said = said or (alt if re.match(r"(?:fig(?:ure|\.)|table|plot|chart)\s*\d", alt, re.I) else "")
            if said:
                cap_words = []
                for w in re.sub(r"[*`]", "", said).split():
                    cap_words.append(f'<span data-w="{widx}">{html.escape(w)}</span>')
                    widx += 1
                cap = "<figcaption>" + " ".join(cap_words) + "</figcaption>"
            tall = f' height="{round(wide * size[1] / size[0])}"' if size else ""       # room is kept while it loads
            plate = ' class="plate"' if see_through(os.path.join(os.path.dirname(text_path), src)) else ""
            body.append(f'<figure class="fig" style="--w:{wide}px"><img{plate} src="{html.escape(src)}" width="{wide}"{tall} '
                        f'alt="{html.escape(alt)}">{cap}</figure>')
            continue

        # headings keep their level; the author's own hierarchy IS the emphasis
        tag, heading = "p", 0
        m = re.match(r"^(#{1,3})\s+", par)
        if m:
            heading = len(m.group(1))
            tag = {1: "h2", 2: "h2", 3: "h3"}[heading]
            par = par[m.end():]

        words_html, lined, heavy, heavy_usual, hards = [], set(), set(), set(), []
        first_sentence = True          # skim mode leans on topic sentences
        par = re.sub(r"(?<!\*)\*(?!\*)\s*$", "", par)      # dangling emphasis markers
        # lift \(...\) and \[...\] out before the whitespace split, so an
        # equation containing spaces stays one thing
        par, mathstore = _protect_math(par)
        for j, (w, style) in enumerate(_tokenize(par)):
            sent = _SENT_RE.match(w)
            if sent:
                lead, idx, trail = sent.group(1), int(sent.group(2)), sent.group(3)
                tex, display = mathstore[idx]
                frag, spoken = render_math(tex)
                cls = "mathdisp" if display else "math"
                # keep the sentence-final "." on the spoken form: speakPar sizes
                # the pause between paragraphs from the last character it says
                spoken = (spoken + trail).strip()
                # one span[data-w] per visual token, exactly as before: the
                # symbols live INSIDE it, so gaze attribution is untouched.
                words_html.append(
                    f'<span data-w="{widx}" class="{cls}" '
                    f'data-say="{html.escape(spoken, quote=True)}">'
                    f'{html.escape(lead)}{frag}{html.escape(trail)}</span>')
                widx += 1
                continue
            # Leftover TeX that never closed its delimiter: still render it,
            # so a stray "\beta" is never shown to her as a backslash.
            if re.match(r"^\\[\(\[]|^\\[A-Za-z]", w):
                frag, spoken = render_math(re.sub(r"^\\[\(\[]|\\[\)\]]$", "", w))
                words_html.append(f'<span data-w="{widx}" class="math" '
                                  f'data-say="{html.escape(spoken, quote=True)}">'
                                  f'{frag}</span>')
                widx += 1
                continue
            # An R name that lost its backticks ("Age_centred", "na.rm=T)") is
            # code, not maths. It used to get the maths style purely because it
            # contains "_" or "=" -- and so did a bare "=", a URL and "{childhood".
            if _CODEISH.search(w) and not _NOT_CODE.search(w):
                words_html.append(
                    f'<span data-w="{widx}" class="codeword">{html.escape(w)}</span>')
                widx += 1
                continue
            w = w.strip("*`")                       # unbalanced marker, never show it
            if not w:
                continue
            cls = []
            if style: cls.append(style)             # b / i / codeword from the source
            if first_sentence and not heading: cls.append("lead")
            if not style and not heading:
                h = hardness(w, model); hards.append(h)
                known = gloss.get(_words.clean(w), {}).get("base") in memory["known"]
                if h >= cut_hard and not known: heavy.add(len(words_html))
                if hardness(w, plain) >= cut_usual and not known: heavy_usual.add(len(words_html))
            base = gloss.get(_words.clean(w), {}).get("base")
            if not heading and base in memory["active"] and base not in lined:
                cls.append("tricky"); lined.add(base); tapped.add(base)      # asked about before: once a paragraph
            words_html.append(
                f'<span data-w="{widx}"' + (f' class="{" ".join(cls)}"' if cls else "")
                + f'>{html.escape(w)}</span>')
            widx += 1
            if re.search(r"[.!?][\"\')]?$", w):
                first_sentence = False
        speak = ("" if heading else
                 '<button class="speak" title="Read aloud from here" aria-label="Read aloud from here">' + ICONS["speaker"] + '</button>')
        if not heading and know:
            body.append(know); know = ""             # just before the first paragraph
        first = [re.sub(r"\s+", " ", w) for w in re.sub(r"[*`]", "", par).split()]
        if not heading and any(len(o) >= 4 and first[:len(o)] == o for o in lost):
            earlier += 1
            body.append("<div class='again'>This part slipped away last time. Go slowly, or let the "
                        "voice read it to you.</div>")
        elif not heading and any(len(o) >= 4 and first[:len(o)] == o for o in drift):
            earlier += 1
            body.append("<div class='again'>Your eyes wandered off around here last time. "
                        "It may be worth a second look.</div>")
        elif not heading and any(len(o) >= 4 and first[:len(o)] == o for o in skipped):
            if not passing:                              # one note for a whole run of them
                earlier += 1
                body.append("<div class='again'>You skipped this part last time.</div>")
            passing = True
        elif not heading and len(first) >= 15:           # a short line in between does not end the run
            passing = False
        if not heading:
            mine, usual_way = _steps(words_html, heavy), _steps(words_html, heavy_usual)
            at = [{i for i, s in enumerate(w) if s.startswith("<span class='step'")} for w in (mine, usual_way)]
            spaces, moved = spaces + len(at[0]), moved + max(len(at[0] - at[1]), len(at[1] - at[0]))
            words_html = mine
        h = f" data-h='{sum(hards) / len(hards):.3f}'" if hards else ""      # how hard the words are
        body.append(f"<{tag}{h}>" + speak + " ".join(words_html) + f"</{tag}>")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(text_path) + ".adaptive.html")
    nav = ""
    if next_href:
        label = html.escape(next_title or "Next chapter")
        nav = (f"<a id='next' href='{html.escape(next_href)}'>Next chapter &rarr;"
               f"<small>{label}</small></a>")
    with open(out, "w", encoding="utf-8") as fh:
        theme = (prefs or {}).get("theme") if isinstance(prefs, dict) else None
        root_attr = f" data-theme='{theme}'" if theme in ("light", "dark") else ""
        root_attr += " data-test='1'" if test else ""
        fh.write(f"<!doctype html><html lang='en'{root_attr}><head><meta charset='utf-8'>"
                 f"<title>{html.escape(os.path.basename(text_path))}</title>"
                 f"<style>{CSS}</style><script>const DEFAULT_WPM={int(wpm)};"
                 f"const DEFAULT_PROFILE={profile!r};"
                 f"const PREFS={json.dumps(prefs or {})};const ICONS={json.dumps(ICONS)};"
                 f"const GLOSS={json.dumps(gloss, ensure_ascii=False).replace('<', chr(92) + 'u003c')};{JS}</script></head>"
                 f"<body class='{profile}'>"
                 "<div id='bar'><div id='modes' role='group' aria-label='Page layout'>"
                 "<button data-p='comfort'>Comfort</button><button data-p='focus'>Focus</button>"
                 "<button data-p='skim'>Skim</button></div>"
                 "<div id='voicebar'><button id='play'></button>"
                 "<div id='pace'><button id='slower' title='Slower' aria-label='Slower'>&minus;</button>"
                 "<span id='wpm'></span><button id='faster' title='Faster' aria-label='Faster'>+</button></div></div>"
                 "<div id='tools'>"
                 f"<button id='focusbtn' title='Dim everything except the paragraph you are on (F)'>{ICONS['spot']}"
                 "<span class='word'>Spotlight</span></button>"
                 f"<button id='drift' title='My mind wandered (D)'>{ICONS['cloud']}<span class='word'>Daydream</span></button>"
                 f"<button id='marks' title='Your highlights and notes (N)'>{ICONS['note']}<span class='word'>Notes</span></button>"
                 "<button id='textbtn' title='Text size, spacing and voice (T)'>Aa<span class='word'>Text</span></button>"
                 "<button id='theme' aria-label='Light or dark'></button>"
                 f"<button id='helpbtn' title='Help (?)' aria-label='Help'>{ICONS['help']}</button>"
                 "<button id='finish' title='Save and close'>Finish</button></div></div>"
                 "<dialog id='help'><h4>While you read</h4><dl>"
                 "<dt>Tap a word</dt><dd>See what it means. The app remembers it for next time</dd>"
                 "<dt>Select text</dt><dd>Highlight it and write a note</dd>"
                 "<dt><kbd>M</kbd></dt><dd>Highlight the sentence you are on</dd>"
                 "<dt><kbd>N</kbd></dt><dd>Open your notes</dd>"
                 "<dt><kbd>T</kbd></dt><dd>Change text size, spacing or voice</dd>"
                 "<dt><kbd>F</kbd></dt><dd>Spotlight one paragraph. <kbd>Esc</kbd> turns it off</dd>"
                 "<dt><kbd>D</kbd></dt><dd>My mind wandered. Shows the way back, and keeps the thought for later</dd>"
                 "<dt>Coloured part</dt><dd>You passed over it. Tap its label to see why. Turn this off under Aa</dd>"
                 "<dt>Questions and rewards</dt><dd>Both are your choice. Turn them on or off under Aa</dd></dl>"
                 f"{_from_you(model, prefs, wpm, len(tapped), earlier, spaces, moved, swapped)}"
                 "<button class='ctl' id='helpclose'>Close</button></dialog>"
                 "<div id='rail'></div><div id='left'></div><div id='beads' role='img'></div>"
                 f"<div id='text'>{''.join(body)}{nav}<div id='end'><button>I\u2019ve finished reading</button></div></div>"
                 "<div id='notes'><button id='noteclose' title='close'>&times;</button>"
                 "<h4>Marked while reading</h4>"
                 "<div class='filter'>show: <select id='tagfilter'>"
                 "<option value='all'>all</option><option>question</option>"
                 "<option>definition</option><option>important</option>"
                 "<option>todo</option></select></div>"
                 "<div id='notelist'></div>"
                 "<p style='color:#888;font-size:12px'>Drag across text to highlight "
                 "&middot; M takes the sentence you are on &middot; U undoes the last one "
                 "&middot; N or Esc closes this panel</p>"
                 "<button id='clearmarks'>clear all highlights</button></div>"
                 "<div id='textpanel'><button id='textclose' title='close'>&times;</button>"
                 "<h4>Text and voice</h4>"
                 "<label>Size <b id='v-size'></b></label>"
                 "<input type='range' id='s-size' min='16' max='30' step='1'>"
                 "<label>Line spacing <b id='v-lead'></b></label>"
                 "<input type='range' id='s-lead' min='1.3' max='2.3' step='0.05'>"
                 "<label>Line length <b id='v-measure'></b></label>"
                 "<input type='range' id='s-measure' min='35' max='95' step='1'>"
                 "<label>Word spacing <b id='v-wsp'></b></label>"
                 "<input type='range' id='s-wsp' min='0' max='0.4' step='0.02'>"
                 "<label>Letter spacing <b id='v-lsp'></b></label>"
                 "<input type='range' id='s-lsp' min='0' max='0.12' step='0.01'>"
                 "<div class='row'><button id='shortlines'>try short lines</button>"
                 "<button id='typo-reset'>reset this mode</button></div>"
                 "<label><input type='checkbox' id='c-skips'> Show me what I skipped</label>"
                 "<label><input type='checkbox' id='c-questions'> Ask me how each part was</label>"
                 "<label><input type='checkbox' id='c-rewards'> Show my progress and my treat</label>"
                 "<label>Voice</label><select id='voice' title='voice'></select> "
                 "<button id='vtest' class='ctl' title='hear this voice'>&#9835; test</button>"
                 "<p class='meta' id='voicenote' hidden></p>"
                 "<p class='meta'>These settings are yours: they are saved per reading mode, "
                 "restored next time, and every change is recorded so your profile can show "
                 "what you actually keep.</p></div></body></html>")
    return out
