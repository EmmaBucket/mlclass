#!/usr/bin/env python3
"""
Adaptive Reading — the whole thing, in one window.

Before this, using the project meant remembering which file to run: record.py to
read, progress.py for the profile, notes_pdf.py for a study sheet,
personalize.py to refit the model. This is the front door for all of it.

    python app.py          (or double-click Read.command)

Everything still lives in recorder/ and can be run on its own; this adds a home
screen, not a new system.
"""
import os
import subprocess
import sys
import threading
import tkinter as tk
import traceback
from tkinter import ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import _env  # noqa: F401,E402  -- re-launches in the mlclass env if needed
from recorder import db    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "recorder", "reading.db")

BG, CARD, INK, DIM, ACCENT = "#FBF7F0", "#FFFCF5", "#3D3732", "#6E6357", "#6B4A8F"


def pretty_source(source):
    """A readable chapter name from a URL or path (and not '?utm_source=...')."""
    import re
    name = re.sub(r"^https?://", "", source or "").split("?")[0].split("#")[0].rstrip("/")
    name = name.rsplit("/", 1)[-1] or name
    name = re.sub(r"\.(html?|md|txt|pdf)$", "", name).replace("-", " ").replace("_", " ")
    return (name.strip().capitalize() or "a chapter")[:58]


def human_minutes(seconds):
    if not seconds:
        return "—"
    m = seconds / 60
    return f"{m:.0f} min" if m >= 1 else f"{seconds:.0f} s"


class App:
    def __init__(self, root):
        self.root = root
        self.conn = db.connect(DB_PATH)
        self.uid = self._reader()
        root.title("Adaptive Reading")
        root.configure(bg=BG)
        root.geometry("560x640")
        self._build()
        self.refresh()

    # ---------------------------------------------------------------- data
    def _reader(self):
        """Whoever read most recently; create one on a first run."""
        row = self.conn.execute("""SELECT u.user_id FROM users u
                                   LEFT JOIN sessions s ON s.user_id = u.user_id
                                   GROUP BY u.user_id ORDER BY MAX(s.started_at) DESC
                                   LIMIT 1""").fetchone()
        return row[0] if row else db.get_or_create_user(self.conn, os.getenv("USER", "reader"))

    def stats(self):
        c = self.conn
        n, mins = c.execute("""SELECT COUNT(*), COALESCE(SUM(sm.duration_s), 0)
                               FROM sessions s JOIN session_summary sm USING(session_id)
                               WHERE s.user_id = ?""", (self.uid,)).fetchone()
        notes = c.execute("""SELECT COUNT(*) FROM notes n JOIN sessions s USING(session_id)
                             WHERE s.user_id = ?""", (self.uid,)).fetchone()[0]
        last = c.execute("""SELECT text_source, started_at FROM sessions
                            WHERE user_id = ? ORDER BY started_at DESC LIMIT 1""",
                         (self.uid,)).fetchone()
        prefs = db.get_prefs(self.conn, self.uid)
        model = db.get_setting(self.conn, f"model_user_{self.uid}")
        return n, mins, notes, last, prefs, model

    # ---------------------------------------------------------------- view
    def _build(self):
        wrap = tk.Frame(self.root, bg=BG, padx=26, pady=22)
        wrap.pack(fill="both", expand=True)

        tk.Label(wrap, text="Adaptive Reading", bg=BG, fg=ACCENT,
                 font=("Helvetica", 22, "bold")).pack(anchor="w")
        self.sub = tk.Label(wrap, text="", bg=BG, fg=DIM, font=("Helvetica", 12),
                            justify="left")
        self.sub.pack(anchor="w", pady=(2, 16))

        card = tk.Frame(wrap, bg=CARD, highlightbackground="#E0D8CB",
                        highlightthickness=1, padx=18, pady=16)
        card.pack(fill="x")
        tk.Label(card, text="Read", bg=CARD, fg=INK,
                 font=("Helvetica", 15, "bold")).pack(anchor="w")
        self.resume = tk.Label(card, text="", bg=CARD, fg=DIM, font=("Helvetica", 11),
                               wraplength=460, justify="left")
        self.resume.pack(anchor="w", pady=(2, 10))

        self.track = tk.BooleanVar(value=True)
        tk.Checkbutton(card, text="follow my eyes (camera on)", variable=self.track,
                       bg=CARD, fg=INK, selectcolor=CARD, activebackground=CARD,
                       font=("Helvetica", 12)).pack(anchor="w")
        self.start_btn = tk.Button(card, text="Start reading", command=self.start,
                                   font=("Helvetica", 14, "bold"), height=2)
        self.start_btn.pack(fill="x", pady=(10, 0))

        tools = tk.Frame(wrap, bg=BG)
        tools.pack(fill="x", pady=(18, 0))
        for label, hint, fn in (
            ("My reading profile", "sessions, what adapts, what you keep", self.profile),
            ("Notes and study sheets", "Markdown and printable PDF", self.sheets),
            ("Update what it knows about me", "refit the word-difficulty model", self.refit),
        ):
            row = tk.Frame(tools, bg=BG)
            row.pack(fill="x", pady=4)
            tk.Button(row, text=label, command=fn, width=28,
                      font=("Helvetica", 12)).pack(side="left")
            tk.Label(row, text=hint, bg=BG, fg=DIM,
                     font=("Helvetica", 11)).pack(side="left", padx=10)

        self.status = tk.Label(wrap, text="", bg=BG, fg=DIM, font=("Helvetica", 11),
                               wraplength=500, justify="left")
        self.status.pack(anchor="w", pady=(18, 0))

    def refresh(self):
        n, mins, notes, last, prefs, model = self.stats()
        pct = ""
        if model:
            try:
                import json
                pct = f" · word difficulty {json.loads(model)['weight_you']:.0%} learned from you"
            except Exception:
                pass
        self.sub.config(text=f"{n} sessions · {human_minutes(mins)} read · {notes} notes{pct}")
        if last and last[0]:
            name = pretty_source(last[0])
            self.resume.config(text=f"Last time: {name}\n{last[1][:10]} · "
                                    f"mode {prefs.get('profile') or 'comfort'}, "
                                    f"voice {prefs.get('voice') or 'best available'}")
        else:
            self.resume.config(text="Nothing read yet. Start a session and pick a chapter "
                                    "or a file on your computer.")

    def say(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()

    # -------------------------------------------------------------- actions
    def background(self, job):
        """Run `job` off the main thread so the window stays responsive, then show
        the message it returns. An error is shown too: a button that fails
        silently looks exactly like one that is still working."""
        def run():
            try:
                msg = job()
            except Exception as e:
                traceback.print_exc()
                msg = f"That didn't work: {e}"
            self.root.after(0, lambda: (self.refresh(), self.say(msg)))

        threading.Thread(target=run, daemon=True).start()

    def latest_session(self):
        return self.conn.execute("SELECT COALESCE(MAX(session_id), 0) FROM sessions").fetchone()[0]

    def start(self):
        """Run a reading session in a separate process so its windows are its own."""
        self.start_btn.config(state="disabled")
        self.say("Starting a session… the setup window opens in a moment.")
        env = dict(os.environ, CLAUDE_READ_NO_CAMERA="0" if self.track.get() else "1")
        before = self.latest_session()

        def run():
            code = subprocess.run([sys.executable, os.path.join(HERE, "recorder", "record.py")],
                                  cwd=HERE, env=env).returncode
            self.root.after(0, lambda: self.done_reading(code, before))

        threading.Thread(target=run, daemon=True).start()

    def done_reading(self, code, before):
        self.start_btn.config(state="normal")
        self.conn = db.connect(DB_PATH)
        self.refresh()
        if code != 0:
            self.say("The session stopped with an error. The details are in the terminal "
                     "window the app was started from.")
        elif self.latest_session() == before:
            self.say("No session was recorded.")
        else:
            self.say("Session finished and saved. Your profile and model are up to date.")

    def profile(self):
        self.say("Building your reading profile…")

        def job():
            from recorder import progress
            path = progress.build(self.uid)
            if not path:
                return "No sessions to show yet."
            subprocess.run(["open", path])
            return f"Profile opened: {path}"

        self.background(job)

    def sheets(self):
        self.say("Writing your notes out…")

        def job():
            from recorder import export_notes, notes_pdf
            # SQLite connections only work in the thread that opened them, so this
            # job needs its own rather than self.conn.
            conn = db.connect(DB_PATH)
            made = export_notes.export_user(conn, self.uid)
            pdfs, failed = [], 0
            for (sid,) in conn.execute(
                    "SELECT session_id FROM sessions WHERE user_id=? ORDER BY session_id",
                    (self.uid,)).fetchall():
                try:
                    p = notes_pdf.export_pdf(conn, sid)
                    if p:
                        pdfs.append(p)
                except Exception:
                    traceback.print_exc()
                    failed += 1
            conn.close()
            if not (made or pdfs or failed):
                return "No notes yet — highlight something while reading."
            folder = os.path.join(HERE, "recorder", "notes")
            subprocess.run(["open", folder])
            msg = f"{len(made)} Markdown file(s) and {len(pdfs)} PDF(s) in {folder}"
            return msg + (f" ({failed} PDF(s) could not be made)" if failed else "")

        self.background(job)

    def refit(self):
        self.say("Refitting the model on your well-calibrated sessions…")

        def job():
            from recorder import personalize
            m = personalize.fit(self.uid, DB_PATH, verbose=False)
            return (f"Model updated: {m['weight_you']:.0%} learned from you "
                    f"({m['n_words']:,} words across {m['sessions']} sessions)." if m else
                    "Not enough well-calibrated reading yet — the general model stays in use.")

        self.background(job)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
