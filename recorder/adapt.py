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


def _state_line(model):
    """One line telling the reader how much of this page is tuned to them."""
    if not model:
        return ("Word difficulty: general reading model (not yet personalised) &mdash; "
                "read a few well-calibrated sessions and this page starts tuning to you.")
    return (f"Word difficulty: <b>{model['weight_you']:.0%} learned from your own reading</b> "
            f"({model['n_words']:,} words across {model['sessions']} sessions), "
            f"{1 - model['weight_you']:.0%} general reading model.")


CSS = """
/* ===== TOKENS. Every colour on the page comes from here, so dark mode is a
   second block rather than a second stylesheet. Contrast ratios (WCAG, computed
   not asserted) are noted; warm off-white, never pure white on pure black. ===== */
:root {
  --bg:#FBF7F0; --surface:#FFFCF5; --sunken:#F1EBE0;
  --ink:#3D3732;        /* 10.98:1 on bg */
  --ink-muted:#6E6357;  /*  5.48:1 */
  --ink-dim:#726A61;    /*  4.98:1  skim body text (opacity .4 was 2.49:1) */
  --ink-ghost:#C6BFB6;  /*  1.71:1  focus spotlight, deliberately faint */
  --line:#E0D8CB; --line-strong:#9C8D7B;
  --accent:#6B4A8F; --on-accent:#FFFCF5;
  --accent-soft:#EFE7F6; --on-accent-soft:#4A356A;
  --code-bg:#F1EBE0; --code-ink:#4A423A;
  --fig-plate:#FFFFFF;
  --hl:#BED9EC;            --hl-edge:#1E79B9;
  --hl-note:#B4E0BC;       --hl-note-edge:#268539;
  --hl-question:#F3CBD2;   --hl-question-edge:#DC2A47;
  --hl-definition:#D9D1EF; --hl-definition-edge:#7D5FD5;
  --hl-important:#F2D287;  --hl-important-edge:#986C06;
  --hl-todo:#B4E0BC;       --hl-todo-edge:#268539;
  --speak:#F7CA35; --on-speak:#3D3732;
  --emph:#FBEBB8;          /* the author's bold, comfort mode */
  --rail:#6B4A8F; --rail-track:#E9E1D4;
  --select:#CFE0F0;
  --danger:#B03030; --ok:#2E7D32;
  --shadow:0 2px 10px rgba(61,55,50,.10);
  --nudge-bg:#4B3B60; --nudge-ink:#FFFCF5;
}
:root[data-theme="dark"] {
  --bg:#1C1B19; --surface:#262421; --sunken:#141311;
  --ink:#D4CEC5; --ink-muted:#999182; --ink-dim:#958C7E; --ink-ghost:#4A453E;
  --line:#35322D; --line-strong:#777066;
  --accent:#B79BDA; --on-accent:#1C1B19;
  --accent-soft:#2C2440; --on-accent-soft:#C9B6E4;
  --code-bg:#141311; --code-ink:#C3BCB0;
  --fig-plate:#E8E4DC;
  --hl:#243642;            --hl-edge:#2E87C6;
  --hl-note:#233928;       --hl-note-edge:#339346;
  --hl-question:#50282E;   --hl-question-edge:#DD4F67;
  --hl-definition:#372F50; --hl-definition-edge:#8A71D6;
  --hl-important:#3E3218;  --hl-important-edge:#A6790D;
  --hl-todo:#233928;       --hl-todo-edge:#339346;
  --speak:#E8C64A; --on-speak:#1C1B19;
  --emph:#3E3218;
  --rail:#B79BDA; --rail-track:#302D29;
  --select:#2A3D4C;
  --danger:#E06B6B; --ok:#6FBF73;
  --shadow:0 2px 10px rgba(0,0,0,.45);
  --nudge-bg:#C9B6E4; --nudge-ink:#1C1B19;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg:#1C1B19; --surface:#262421; --sunken:#141311;
    --ink:#D4CEC5; --ink-muted:#999182; --ink-dim:#958C7E; --ink-ghost:#4A453E;
    --line:#35322D; --line-strong:#777066;
    --accent:#B79BDA; --on-accent:#1C1B19;
    --accent-soft:#2C2440; --on-accent-soft:#C9B6E4;
    --code-bg:#141311; --code-ink:#C3BCB0;
    --fig-plate:#E8E4DC;
    --hl:#243642;            --hl-edge:#2E87C6;
    --hl-note:#233928;       --hl-note-edge:#339346;
    --hl-question:#50282E;   --hl-question-edge:#DD4F67;
    --hl-definition:#372F50; --hl-definition-edge:#8A71D6;
    --hl-important:#3E3218;  --hl-important-edge:#A6790D;
    --hl-todo:#233928;       --hl-todo-edge:#339346;
    --speak:#E8C64A; --on-speak:#1C1B19;
    --emph:#3E3218;
    --rail:#B79BDA; --rail-track:#302D29;
    --select:#2A3D4C;
    --danger:#E06B6B; --ok:#6FBF73;
    --shadow:0 2px 10px rgba(0,0,0,.45);
    --nudge-bg:#C9B6E4; --nudge-ink:#1C1B19;
  }
}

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
               --font:-apple-system,system-ui,sans-serif; --pgap:1.3em; }

* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       transition:background .18s linear, color .18s linear; }
::selection { background:var(--select); color:var(--ink); }

/* ---- toolbar ---- */
#bar { position:sticky; top:0; z-index:9; display:flex; align-items:center; gap:10px;
       padding:8px 14px; background:var(--surface); border-bottom:1px solid var(--line);
       font:15px/1 -apple-system,system-ui,sans-serif; }
#brand { font:700 14px -apple-system,sans-serif; color:var(--accent); white-space:nowrap;
         margin-right:4px; }
#modes { display:inline-flex; background:var(--sunken); border:1px solid var(--line);
         border-radius:11px; padding:2px; }
#modes button { appearance:none; border:0; background:none; color:var(--ink-muted);
                font:600 14px/1 -apple-system,sans-serif; padding:8px 14px; border-radius:9px;
                cursor:pointer; min-height:34px; }
#modes button:hover { color:var(--ink); }
#modes button.on { background:var(--accent); color:var(--on-accent); box-shadow:var(--shadow); }
#bar button, #bar .ctl { font:14px/1 -apple-system,sans-serif; min-height:34px; padding:0 12px;
              border:1px solid var(--line-strong); border-radius:11px; background:var(--surface);
              color:var(--ink); cursor:pointer; display:inline-flex; align-items:center; gap:5px; }
#bar button:hover, #bar .ctl:hover { background:var(--sunken); }
#bar button.on { background:var(--accent); color:var(--on-accent); border-color:var(--accent); }
#bar button:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
#modes button { border:0; min-height:30px; }
#rbar { margin-left:auto; display:flex; align-items:center; gap:8px;
        font:14px -apple-system,sans-serif; }
#pace { display:inline-flex; align-items:center; border:1px solid var(--line-strong);
        border-radius:11px; overflow:hidden; background:var(--surface); min-height:34px; }
#pace button { border:0; border-radius:0; min-height:32px; width:32px; padding:0;
               justify-content:center; font-size:17px; }
#wpm { min-width:64px; text-align:center; font:13px -apple-system,sans-serif;
       color:var(--ink-muted); border-inline:1px solid var(--line); padding:0 6px; }
/* its own element, not a .nudge: nudge() reuses and then removes any .nudge on
   the page, which would have wiped a question while it was being read */
.ask { position:fixed; left:50%; transform:translateX(-50%); bottom:26px; z-index:41;
       background:var(--nudge-bg); color:var(--nudge-ink); padding:12px 18px; border-radius:20px;
       font:15px -apple-system,sans-serif; box-shadow:0 4px 16px rgba(0,0,0,.25); }
.ask button { margin-left:6px; border:1px solid var(--nudge-ink); border-radius:10px;
              background:transparent; color:var(--nudge-ink); font:14px -apple-system,sans-serif;
              padding:4px 11px; cursor:pointer; }
.ask button:hover { background:var(--nudge-ink); color:var(--nudge-bg); }
#rbar select { font:13px -apple-system,sans-serif; padding:6px 8px; border-radius:11px;
               border:1px solid var(--line-strong); background:var(--surface); color:var(--ink);
               max-width:140px; min-height:34px; }
#play.on { background:var(--ok); color:#fff; border-color:var(--ok); }
#focusbtn.on { background:var(--accent); color:var(--on-accent); border-color:var(--accent); }
#theme, #textbtn { padding:0 10px; }
#profile { font:13px -apple-system,sans-serif; text-decoration:none; color:var(--accent);
           border:1px solid var(--line-strong); border-radius:11px; padding:0 12px;
           min-height:34px; display:inline-flex; align-items:center; }
#profile:hover { background:var(--sunken); }
#nextbar { margin-left:8px; }

/* ---- status + hint strips ---- */
#pstate { background:var(--accent-soft); color:var(--on-accent-soft); padding:6px 16px;
          font:12.5px -apple-system,sans-serif; border-bottom:1px solid var(--line); }
#hint { background:var(--accent-soft); color:var(--on-accent-soft); border-bottom:1px solid var(--line);
        padding:10px 16px; font:14px/1.5 -apple-system,sans-serif; display:flex; gap:10px;
        align-items:center; }
#hint .h3 { padding:0 3px; }
#hint button { margin-left:auto; border:none; background:none; cursor:pointer;
               font-size:15px; opacity:.6; color:inherit; }

/* ---- the reading surface ---- */
#text { margin:32px auto; padding:0 24px; max-width:var(--measure);
        font:var(--size)/var(--lead) var(--font);
        /* Wider letters need wider word gaps too: letter spacing raised on its
           own SLOWED reading in Galliussi et al. 2020 (64 children with dyslexia,
           64 without), because the words start to run together. The factor of 2
           is our choice, not a number from the paper. */
        word-spacing:calc(var(--wsp) + 2 * var(--lsp)); letter-spacing:var(--lsp);
        text-align:left; hyphens:none; }
#text p { margin:0 0 var(--pgap); }
p { position:relative; }
.speak { position:absolute; left:-34px; top:2px; border:none; background:none;
         cursor:pointer; font-size:15px; opacity:.35; color:var(--ink-muted); }
.speak:hover { opacity:1; }
#text h2 { font-size:1.35em; margin:1.6em 0 .5em; line-height:1.3; }
#text h3 { font-size:1.12em; margin:1.3em 0 .4em; line-height:1.35; }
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
pre.code .cl { display:block; }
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

/* figures: white plates so the plot's own colours survive dark mode */
figure.fig { margin:22px 0; text-align:center; }
figure.fig img { max-width:100%; height:auto; border:1px solid var(--line); border-radius:6px;
                 background:var(--fig-plate); padding:6px; }
figure.fig figcaption { font:13px/1.5 -apple-system,sans-serif; color:var(--ink-muted); margin-top:6px; }
body.skim figure.fig img { opacity:1; }

/* next chapter */
#next { display:block; margin:40px auto 80px; max-width:var(--measure); padding:16px 20px;
        background:var(--accent); color:var(--on-accent); border-radius:12px; text-decoration:none;
        font:600 17px -apple-system,sans-serif; text-align:center; }
#next small { display:block; font-weight:400; opacity:.85; margin-top:3px; font-size:13px; }
#next:hover { filter:brightness(1.08); }

/* focus spotlight, progress, presence */
body.focusing #text p, body.focusing #text pre { opacity:.28; transition:opacity .5s; }
body.focusing #text p.here, body.focusing #text pre.here { opacity:1; }
#text p.here { box-shadow:-14px 0 0 -11px var(--accent); }
.resume { animation:resumeflash 2.4s ease-out 1; }
@keyframes resumeflash { 0% { background:var(--speak); } 100% { background:transparent; } }
#rail { position:fixed; left:0; top:0; height:3px; background:var(--rail);
        width:0; z-index:30; transition:width .3s; }
#left { position:fixed; right:14px; bottom:12px; font:12px -apple-system,sans-serif;
        color:var(--ink-muted); background:var(--surface); padding:5px 10px; border-radius:12px;
        border:1px solid var(--line); z-index:12; }
/* With short lines the text column gets very narrow. Code, figures and the
   say-it-back card keep a usable width and stay centred on the column. */
#text pre.code, #text figure.fig, #text .recall {
  width:max(100%, min(600px, calc(100vw - 48px))); margin-left:50%; transform:translateX(-50%); }
.recall { margin:26px auto; background:var(--surface);
          border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:10px;
          padding:14px 16px; font:15px/1.5 -apple-system,sans-serif; color:var(--ink); }
.recall b { display:block; margin-bottom:6px; }
.recall textarea { width:100%; height:52px; border:1px solid var(--line-strong); border-radius:6px;
                   padding:6px; font:14px -apple-system,sans-serif; background:var(--surface);
                   color:var(--ink); }
.recall .done { color:var(--ok); font-size:14px; margin-top:8px; }
.recall .choices { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.recall button { font:15px -apple-system,sans-serif; padding:8px 16px; border-radius:8px; cursor:pointer;
                 border:1px solid var(--line-strong); background:var(--surface); color:var(--ink); }
.recall button:hover { background:var(--sunken); }
.recall button.quiet { border-color:transparent; color:var(--ink-muted); font-size:13px; padding:8px; }
.recall.waiting { border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft); }
.nudge { position:fixed; left:50%; transform:translateX(-50%); bottom:26px; z-index:40;
         background:var(--nudge-bg); color:var(--nudge-ink); padding:10px 16px; border-radius:20px;
         font:14px -apple-system,sans-serif; box-shadow:0 4px 16px rgba(0,0,0,.25); }

/* karaoke */
.speaking { background:var(--speak); color:var(--on-speak); border-radius:3px; }
body.skim .speaking { opacity:1 !important; }

/* highlights -- scoped under #text so they win the cascade (see git history:
   a bare .marked lost to .codeword / .b / .h3 and punched holes in every band) */
#text .marked { background:var(--hl); box-shadow:0 1px 0 var(--hl-edge); border-radius:2px; }
#text .marked.hasnote { background:var(--hl-note); box-shadow:0 1px 0 var(--hl-note-edge); }
#text .marked.tag-question { background:var(--hl-question); box-shadow:0 1px 0 var(--hl-question-edge); }
#text .marked.tag-definition { background:var(--hl-definition); box-shadow:0 1px 0 var(--hl-definition-edge); }
#text .marked.tag-important { background:var(--hl-important); box-shadow:0 1px 0 var(--hl-important-edge); }
#text .marked.tag-todo { background:var(--hl-todo); box-shadow:0 1px 0 var(--hl-todo-edge); }
#text .marked.speaking { background:var(--speak); color:var(--on-speak); box-shadow:0 1px 0 var(--hl-important-edge); }

/* ---- side panels (notes, text settings) ---- */
#notes, #textpanel { position:fixed; right:0; top:52px; bottom:0; width:300px; background:var(--surface);
         color:var(--ink); border-left:1px solid var(--line); padding:14px 14px 40px; overflow:auto;
         display:none; font:14px/1.5 -apple-system,sans-serif; z-index:8; box-shadow:var(--shadow); }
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
#clearmarks { margin-top:10px; font:12px -apple-system,sans-serif; padding:5px 10px;
              border:1px solid var(--line-strong); border-radius:8px; background:var(--surface);
              cursor:pointer; color:var(--danger); }
#notes .tags { margin:6px 0 4px; display:flex; gap:4px; flex-wrap:wrap; }
#notes .tags button { border:1px solid var(--line-strong); background:var(--surface); color:var(--ink);
                      border-radius:12px; font-size:11px; padding:3px 8px; cursor:pointer; }
#notes .tags button.on { background:var(--accent); color:var(--on-accent); border-color:var(--accent); }
#notes .filter { margin-bottom:10px; font-size:12px; color:var(--ink-muted); }
#notes .filter select, #notes textarea {
     font:13px -apple-system,sans-serif; border:1px solid var(--line-strong); border-radius:6px;
     background:var(--surface); color:var(--ink); }
#notes .filter select { font-size:12px; padding:3px; }
#notes textarea { width:100%; height:54px; padding:6px; }

/* text settings panel */
#textpanel label { display:block; margin:12px 0 4px; color:var(--ink-muted); font-size:12.5px; }
#textpanel label b { color:var(--ink); float:right; font-weight:500; }
#textpanel input[type=range] { width:100%; accent-color:var(--accent); }
#textpanel .row { display:flex; gap:6px; margin-top:14px; }
#textpanel .row button { flex:1; font:12.5px -apple-system,sans-serif; padding:7px 8px;
     border:1px solid var(--line-strong); border-radius:8px; background:var(--surface);
     color:var(--ink); cursor:pointer; }
#textpanel .row button:hover { background:var(--sunken); }
#textpanel .row button.on { background:var(--accent); color:var(--on-accent); }
#textpanel .meta { margin-top:14px; font-size:12px; color:var(--ink-muted); line-height:1.45; }

/* ===== MODE TREATMENTS (typography itself lives in the custom properties) ===== */
body.comfort .h2 { letter-spacing:.045em; font-weight:600; }
body.comfort .h3 { letter-spacing:.09em; font-weight:700; background:var(--accent-soft); border-radius:3px; }
body.comfort .b { background:var(--emph); padding:0 2px; border-radius:3px; }
body.focus .h2, body.focus .h3 { letter-spacing:normal; font-weight:inherit; background:none; }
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
    prompts_off: prefOn("prompts_off") ? 1 : 0,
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
  if (b) b.innerHTML = t === "dark" ? "&#9790;" : t === "light" ? "&#9728;" : "&#9681;";
}
function setTheme(t){ localStorage.setItem("theme", t); applyTheme(t); publishPrefs(); }
applyTheme(pref("theme", "auto"));

// ---- typography: the reader's own numbers, per mode ----
const TYPO_KEYS = {size:["--size","px"], lead:["--lead",""], measure:["--measure","ch"],
                   wsp:["--wsp","em"], lsp:["--lsp","em"]};
let TYPO = (() => { try { return JSON.parse(localStorage.getItem("typo") || "null")
                              || (PREFS && PREFS.typo) || {}; } catch(e){ return {}; } })();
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
  localStorage.setItem("typo", JSON.stringify(TYPO));
  applyTypo(); publishPrefs(); bumpLayout();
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
  const ci = document.getElementById("checkins"); if (ci) ci.checked = !prefOn("prompts_off");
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
  localStorage.setItem("typo", JSON.stringify(TYPO));
  applyTypo(); publishPrefs(); bumpLayout();
}
function resetTypo(){
  delete TYPO[window.__profile];
  localStorage.setItem("typo", JSON.stringify(TYPO));
  applyTypo(); publishPrefs(); bumpLayout();
  nudge("Back to the standard " + window.__profile + " layout");
}
function showText(open){
  const panel = document.getElementById("textpanel");
  const want = (open === undefined) ? !panel.classList.contains("open") : open;
  if (want) showNotes(false);
  panel.classList.toggle("open", want);
  document.body.classList.toggle("text-open", want);
  if (want) syncTypoPanel();
  bumpLayout();
}
window.__profile = pref("profile", DEFAULT_PROFILE);
function setProfile(p){
  window.__profile = p; localStorage.setItem("profile", p); publishPrefs();
  applyTypo(); bumpLayout();
  document.body.className = p;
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
  document.getElementById("checkins").onchange = (e) => setPromptsOff(!e.target.checked);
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
      const id = sp.dataset.mark;
      if (id === undefined) return;      // plain words do nothing: no accidental marks
      showNotes(true);
      const card = document.querySelector(`#notelist [data-note="${id}"] textarea`);
      if (card) card.focus();
    };
  restoreMarks();
  setupRecall();
  updateProgress();
  markHere();
  if (localStorage.getItem("focusing")) setFocusing(true);
  const hint = document.getElementById("hint");
  if (pref("hint_seen", 0)) hint.style.display = "none";
  document.getElementById("hintx").onclick = () => {
    hint.style.display = "none"; localStorage.setItem("hint_seen", "1"); publishPrefs();
  };
  publishPrefs();
});

// ---------------- attention, progress, recall ----------------
// Long technical reading fails in a specific way: you keep looking at the page
// while your attention has left. Three counters against that, in increasing
// order of intrusiveness:
//   1. visible progress (how far, how much left, in YOUR minutes)
//   2. a focus spotlight that quiets everything except the passage you are on
//   3. a short recall prompt at section boundaries -- retrieval, not re-reading,
//      is what actually keeps attention and memory alive
function currentPar(){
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
  if (b){ b.classList.toggle("on", on); b.textContent = on ? "focus: on" : "focus"; }
}
// the ONLY way focus changes, from any of: F, Esc, the toolbar button, the
// nudge's exit link, or the eye tracker
function toggleFocus(force){
  const on = (force === undefined) ? !document.body.classList.contains("focusing") : force;
  setFocusing(on);
  if (!on){
    // a manual exit is a decision: do not let the tracker override it again
    localStorage.setItem("autofocus_off", "1"); publishPrefs();
    nudge("Focus mode off — it will stay off");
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
//   voice off -> offer the read-along
//   voice on  -> ask for the gist, and offer to go back. Explaining the passage
//                at the moment attention drifts, then re-reading, improved
//                comprehension a WEEK later (Mills et al. 2020, d = .35 and .31).
// The voice keeps going while the question is up: a webcam gets this wrong often
// enough that a false alarm must cost nothing.
const PROMPT_GAP_MS = 240000;            // at most one question every 4 minutes
let lastPrompt = -1e12;
function report(kind, answer){ window.__offer = JSON.stringify({at: Date.now(), kind: kind, answer: answer}); }
function setPromptsOff(off){
  localStorage.setItem("prompts_off", off ? "1" : "0"); publishPrefs(); syncTypoPanel();
}
function ask(kind, question, choices){
  if (document.getElementById("ask") || Date.now() - lastPrompt < PROMPT_GAP_MS) return;
  lastPrompt = Date.now();
  const el = document.createElement("div");
  el.id = "ask"; el.className = "ask nudge-like"; el.textContent = question + " ";
  const close = (answer) => { report(kind, answer); clearTimeout(timer); el.remove(); };
  for (const [label, answer, act] of choices.concat([["stop asking", "disabled",
        () => { setPromptsOff(true); nudge("I won't ask again. Turn it back on under Aa."); }]])){
    const b = document.createElement("button");
    b.textContent = label; b.dataset.answer = answer;
    b.onclick = () => { close(answer); if (act) act(); };
    el.appendChild(b);
  }
  const timer = setTimeout(() => close("ignored"), 20000);
  document.body.appendChild(el);
}
window.setAttention = function(level){
  window.__attention = level;
  if (level !== "low" || prefOn("prompts_off")) return;
  if (document.querySelector(".recall.waiting")) return;      // already asking
  if (!tts.on) ask("voice", "Shall I read along from here?",
                   [["yes", "accepted", resumeTTS], ["not now", "declined"]]);
  else ask("drift", "Can you say what this part is about?",
           [["yes, carry on", "with it"],
            ["take me back a bit", "went back", () => startFrom(Math.max(0, tts.par - 1))]]);
};
let nudgeTimer = null;
function nudge(msg){
  let el = document.querySelector(".nudge");
  if (!el){ el = document.createElement("div"); el.className = "nudge"; document.body.appendChild(el); }
  el.textContent = msg;
  clearTimeout(nudgeTimer);
  nudgeTimer = setTimeout(() => el.remove(), 3200);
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
  if (!dragged) { window.getSelection().removeAllRanges(); return; }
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
  document.body.classList.toggle("notes-open", want);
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
  if (e.key === "f" || e.key === "F") toggleFocus();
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
  speechSynthesis.cancel();
  if (!tts.paused) speechSynthesis.resume();
}
function publish(){                    // the recorder polls this and logs changes
  window.__tts = JSON.stringify({on:tts.on, wpm:tts.wpm});
  updateTTSUI();
}
function updateTTSUI(){
  const p = document.getElementById("play");
  p.textContent = tts.on ? "\u25a0 stop" : "\u25b6 read along";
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

function clearHi(){ for (const s of document.querySelectorAll(".speaking")) s.classList.remove("speaking"); }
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
  haltEngine(); tts.on = true; publish(); speakPar(i, w);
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
function startFrom(i){
  // Reject an index that is not a paragraph of THIS page: only the read-along
  // chain itself may reach speakPar's end-of-chapter branch, which navigates.
  if (!(i >= 0 && i < paragraphs().length)) { stopTTS(); return; }
  tts.paused = false; window.__ttsPaused = false;   // an explicit start beats "away"
  haltEngine(); tts.on = true; publish(); speakPar(i);
}
// macOS ships several voice tiers. The default is the flat robotic one; the
// Siri / Premium / Enhanced voices are markedly more human. Pick the best
// available once, and let the reader change it.
function bestVoice(){
  const vs = speechSynthesis.getVoices().filter(v => v.lang.startsWith("en"));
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
  const vs = speechSynthesis.getVoices().filter(v => v.lang.startsWith("en"));
  if (!vs.length || sel.options.length) return;
  const best = bestVoice();
  for (const v of vs){
    const o = document.createElement("option");
    o.value = v.name; o.textContent = v.name.replace(/ \(.*\)/, "");
    if (best && v.name === best.name) o.selected = true;
    sel.appendChild(o);
  }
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

function speakPar(i, startWord){
  const pars = paragraphs();
  const myGen = tts.gen;
  if (!tts.on || i >= pars.length) {
    // finished the chapter while reading aloud -> roll straight into the next
    if (tts.on && i >= pars.length && document.getElementById("next")) { goNext(); return; }
    stopTTS(); return;
  }
  tts.par = i;
  const all = [...pars[i].querySelectorAll("span[data-w]")];
  const from = Math.max(0, Math.min(startWord || 0, Math.max(all.length - 1, 0)));
  tts.word = from;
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
  u.onboundary = (e) => {
    if (myGen !== tts.gen) return;                 // a stale utterance talking
    if (e.name && e.name !== "word") return;
    let k = starts.findIndex(st => st > e.charIndex) - 1;
    if (k < -1+1 && starts[starts.length-1] <= e.charIndex) k = starts.length-1;
    if (k >= 0) { clearHi(); tts.word = from + k; spans[k].classList.add("speaking");
                  if (document.body.classList.contains("focusing")){
                    for (const el of document.querySelectorAll(".here")) el.classList.remove("here");
                    pars[i].classList.add("here");     // spotlight follows the voice
                  }
                  spans[k].scrollIntoView({block:"center", behavior:"smooth"});
                  publishSpoken(spans[k]); }
  };
  // a short breath between paragraphs: continuous speech with no pauses is a
  // big part of what makes synthetic reading feel relentless
  // pause length follows the punctuation the paragraph ends on
  const tail = text.trim().slice(-1);
  const gap = tail === "." || tail === "!" || tail === "?" ? 480 :
              tail === ":" || tail === ";" ? 340 : 260;
  u.onend = () => {
    if (myGen !== tts.gen || !tts.on) return;      // cancelled: do NOT queue more
    tts.timer = setTimeout(() => {
      if (myGen !== tts.gen || !tts.on || tts.paused) return;
      const card = pars[i].nextElementSibling;
      if (card && card.classList.contains("recall") && !card.dataset.answered && !prefOn("prompts_off"))
        holdForRecall(card, i + 1);
      else speakPar(i + 1, 0);
    }, gap);
  };
  speechSynthesis.speak(u);
}
"""


def build_page(text_path, out_dir, wpm=135, model=None, profile="comfort",
               next_href=None, next_title=None, prefs=None, density=0.12):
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

    # ADAPTIVE THRESHOLD: mark the hardest ~12% of THIS document's words rather
    # than everything over a fixed score. As the personal model learns, which
    # words fall in that 12% changes -- but the amount of marking stays steady,
    # so a dense chapter is not a sea of highlights and an easy one is not bare.
    prose_words = []
    for par in paragraphs:
        if par.lstrip().startswith("```"):
            continue
        prose_words += [w for w in re.sub(r"[*`#]", "", par).split()]
    scores = sorted(hardness(w, model) for w in prose_words if len(w) > 2) or [0.6, 0.75]
    d = min(0.30, max(0.02, density))          # share of words to mark at all
    cut_hard = scores[int((1 - d) * (len(scores) - 1))]
    cut_very = scores[int((1 - d / 3) * (len(scores) - 1))]

    widx = 0
    body = []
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
            body.append("<pre class='code'><code>" + "\n".join(rendered) + "</code></pre>")
            continue
        # (this used to strip # and ** as "noise" -- that was the bug that made
        # the adaptive page lose every heading and every bolded term)
        # FIGURES: a plot is the point of a stats chapter. Rendered as a block,
        # never word-spanned (there are no words to track inside a picture) and
        # never read aloud; the caption stays trackable prose.
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", par.strip())
        if m_img:
            alt, src = m_img.group(1), m_img.group(2)
            cap = ""
            if alt and alt.lower() not in ("figure", "image", "plot"):
                cap_words = []
                for w in alt.split():
                    cap_words.append(f'<span data-w="{widx}">{html.escape(w)}</span>')
                    widx += 1
                cap = "<figcaption>" + " ".join(cap_words) + "</figcaption>"
            body.append(f'<figure class="fig"><img src="{html.escape(src)}" '
                        f'alt="{html.escape(alt)}">{cap}</figure>')
            continue

        # headings keep their level; the author's own hierarchy IS the emphasis
        tag, heading = "p", 0
        m = re.match(r"^(#{1,3})\s+", par)
        if m:
            heading = len(m.group(1))
            tag = {1: "h2", 2: "h2", 3: "h3"}[heading]
            par = par[m.end():]

        words_html = []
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
                h = hardness(w, model)
                if h >= cut_very: cls.append("h3")
                elif h >= cut_hard: cls.append("h2")
            words_html.append(
                f'<span data-w="{widx}"' + (f' class="{" ".join(cls)}"' if cls else "")
                + f'>{html.escape(w)}</span>')
            widx += 1
            if re.search(r"[.!?][\"\')]?$", w):
                first_sentence = False
        speak = ("" if heading else
                 '<button class="speak" title="read aloud from here">&#128264;</button>')
        body.append(f"<{tag}>" + speak + " ".join(words_html) + f"</{tag}>")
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
        fh.write(f"<!doctype html><html{root_attr}><head><meta charset='utf-8'>"
                 f"<title>{html.escape(os.path.basename(text_path))}</title>"
                 f"<style>{CSS}</style><script>const DEFAULT_WPM={int(wpm)};"
                 f"const DEFAULT_PROFILE={profile!r};"
                 f"const PREFS={json.dumps(prefs or {})};{JS}</script></head>"
                 f"<body class='{profile}'>"
                 "<div id='bar'><span id='brand'>&#128065; Adaptive Reading</span>"
                 "<div id='modes'><button data-p='comfort'>Comfort</button>"
                 "<button data-p='focus'>Focus</button>"
                 "<button data-p='skim'>Skim</button></div>"
                 "<div id='rbar'>"
                 "<div id='pace'><button id='slower' title='slower'>&minus;</button>"
                 "<span id='wpm'></span><button id='faster' title='faster'>+</button></div>"
                 "<button id='play'>&#9654; read along</button>"
                 "<button id='focusbtn' title='dim everything except the passage "
                 "you are reading (F)'>focus</button>"
                 "<button id='marks' title='highlights and notes (N)'>&#9998; notes</button>"
                 "<button id='textbtn' title='text size, spacing, voice (T)'>Aa</button>"
                 "<button id='theme' title='light / dark'>&#9681;</button>"
                 "<a id='profile' href='../progress.html' title='your reading profile'>"
                 "&#128100; my reading</a>"
                 "</div></div>"
                 f"<div id='pstate'>{_state_line(model)}</div>"
                 "<div id='hint'><span>This page adapts to you: "
                 "<b>select any sentence</b> to highlight and note it "
                 "(or <b>M</b> for the sentence you are on) &middot; <b>N</b> opens your "
                 "notes &middot; <b>T</b> adjusts text size and spacing &middot; "
                 "<b>F</b> or <b>Esc</b> toggles focus &middot; "
                 "<span class='h3'>marked words</span> are ones readers usually find "
                 "hard &middot; pick a mode above &middot; &#9654; reads along at your "
                 "own measured pace.</span><button id='hintx' title='got it'>&#10005;"
                 "</button></div>"
                 "<div id='rail'></div><div id='left'></div>"
                 f"<div id='text'>{''.join(body)}{nav}</div>"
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
                 "<h4>Text &amp; voice</h4>"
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
                 "<label><input type='checkbox' id='checkins'> Check in with me while I read</label>"
                 "<label>Voice</label><select id='voice' title='voice'></select> "
                 "<button id='vtest' class='ctl' title='hear this voice'>&#9835; test</button>"
                 "<p class='meta'>These settings are yours: they are saved per reading mode, "
                 "restored next time, and every change is recorded so your profile can show "
                 "what you actually keep.</p></div></body></html>")
    return out
