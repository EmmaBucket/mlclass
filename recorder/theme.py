"""
One look for every screen: the home page, the reading page and the profile.

Every colour comes from here, so dark mode is a second set of values rather than
a second stylesheet, and changing a colour changes it everywhere at once.
Contrast ratios (WCAG, computed not asserted) are noted; warm off-white, never
pure white on pure black.
"""

_LIGHT = """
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
  --skip:#FBE8D8; --skip-edge:#B8652E; --skip-ink:#8A4517;      /* passed over: peach, no highlight uses it */
  --select:#CFE0F0;
  --danger:#B03030; --ok:#2E7D32;
  --shadow:0 2px 10px rgba(61,55,50,.10);
  --nudge-bg:#4B3B60; --nudge-ink:#FFFCF5;
"""

_DARK = """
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
  --skip:#35271E; --skip-edge:#C98250; --skip-ink:#EBB58D;
  --select:#2A3D4C;
  --danger:#E06B6B; --ok:#6FBF73;
  --shadow:0 2px 10px rgba(0,0,0,.45);
  --nudge-bg:#C9B6E4; --nudge-ink:#1C1B19;
"""

UI_FONT = '"Avenir Next",-apple-system,system-ui,"Segoe UI",sans-serif'

TOKENS = (":root {" + _LIGHT + "  --ui:" + UI_FONT + ";\n  color-scheme:light; }\n"
          ':root[data-theme="dark"] {' + _DARK + "  color-scheme:dark; }\n"
          "@media (prefers-color-scheme: dark) {\n"
          ':root:not([data-theme="light"]) {' + _DARK + "  color-scheme:dark; }\n}\n"
          "@media (prefers-reduced-motion: reduce) {\n"
          "  *, *::before, *::after { animation-duration:.01ms !important;"
          " transition-duration:.01ms !important; }\n}\n")


def _svg(body, fill=False):
    paint = ('fill="currentColor"' if fill else 'fill="none" stroke="currentColor" '
             'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"')
    return (f'<svg class="ic" viewBox="0 0 24 24" width="17" height="17" {paint} '
            f'aria-hidden="true">{body}</svg>')


# Drawn rather than typed: emoji change with the system, ignore the text colour,
# and look muddy on the dark page.
ICONS = {
    "play": _svg('<path d="M7 4.8v14.4L19 12z"/>', fill=True),
    "stop": _svg('<rect x="6" y="6" width="12" height="12" rx="2"/>', fill=True),
    "speaker": _svg('<path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.500z"/><path d="M15.5 9a4.2 4.2 0 0 1 0 6"/>'),
    "note": _svg('<path d="M4 20l1-4L16.5 4.500l3 3L8 19z"/><path d="M14 7l3 3"/>'),
    "spot": _svg('<path d="M4 6h16M4 18h16" opacity=".4"/><path d="M4 12h16" stroke-width="3"/>'),
    "cloud": _svg('<path d="M7.5 15.5a3.7 3.7 0 0 1-.4-7.400 5 5 0 0 1 9.600-.6 4 4 0 0 1 .3 8z"/><circle cx="7.500" cy="19" r="1.200"/>'),
    "auto": _svg('<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/>'),
    "dark": _svg('<path d="M19.5 14.500A8 8 0 0 1 9.5 4.500a8 8 0 1 0 10 10z"/>'),
    "light": _svg('<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.600L7 7M17 17l1.4 1.400M5.6 18.400L7 17M17 7l1.4-1.4"/>'),
    "help": _svg('<circle cx="12" cy="12" r="8.5"/><path d="M9.7 9.500a2.4 2.4 0 1 1 3.5 2.200c-.8.4-1.2.9-1.2 1.8"/><path d="M12 16.700v.1"/>'),
    "file": _svg('<path d="M6 3.500h8l4 4v13H6z"/><path d="M14 3.500v4h4"/>'),
    "back": _svg('<path d="M14.5 5.500L8 12l6.5 6.5"/>'),
    "check": _svg('<path d="M5 12.500l4.5 4.500L19 7.5"/>'),
}
