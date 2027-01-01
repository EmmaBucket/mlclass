#!/usr/bin/env python3
"""
Adaptive Reading: the whole thing, starting from one window.

    python app.py          (or double-click Read.command)

This is a very small web server that only this computer can reach. It shows the
home page (recorder/home.html) in its own window, and when you press Start it
runs recorder/record.py with the answers you gave. The page and the reading view
are both HTML, so they can share one look (recorder/theme.py).

How a click travels:
    home.html  --POST /start-->  Home.start()  --runs-->  recorder/record.py
    home.html  <--GET /events--  Home.run      <--"@phase reading"-- its output
"""
import datetime
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import _env  # noqa: F401,E402  -- re-launches in the mlclass env if needed
from recorder import db    # noqa: E402
from recorder.theme import ICONS, TOKENS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "recorder")
DB_PATH = os.path.join(REC, "reading.db")
TEXTS = os.path.join(REC, "texts")
TEST = os.path.join(REC, "passages", "test-passage.md")   # the same text for every tester
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MAX_BODY = 8_000_000


# ------------------------------------------------------------------ what to show
def slug(url):
    """The file name record.py gives a downloaded chapter."""
    return re.sub(r"[^\w.-]+", "_", url.split("//")[-1])[:60]


def headings(path):
    """(book title, chapter title, opening words) of a saved text."""
    try:
        with open(path, encoding="utf-8") as fh:
            blocks = [b.strip() for b in fh.read(6000).split("\n\n") if b.strip()]
    except OSError:
        return None, None, None
    clean = lambda b: re.sub(r"\s+", " ", re.sub(r"[*_`#]+", " ", b)).strip()  # noqa: E731
    heads = [clean(b) for b in blocks[:6] if b.startswith("#")]
    plain = next((clean(b) for b in blocks if not b.startswith(("#", "`", "!", "|", "\\"))
                  and len(b.split()) > 14), None)
    book = heads[0] if heads else None
    chapter = next((h for h in heads if re.match(r"(chapter|part|\d+[.\s])", h, re.I)),
                   heads[1] if len(heads) > 1 else book)
    return book, chapter, plain[:260] if plain else None


def recent(conn, uid, limit=3):
    """The last few things this reader had open, at the chapter they REACHED:
    a session that began on chapter 1 and ended on chapter 3 resumes on 3."""
    rows = conn.execute("""
        SELECT s.text_source, s.started_at,
               (SELECT e.value FROM events e WHERE e.session_id = s.session_id AND e.kind = 'page'
                AND e.value LIKE '%.adaptive.html' ORDER BY e.t_ms DESC LIMIT 1)
        FROM sessions s WHERE s.user_id = ? AND s.text_source IS NOT NULL
        ORDER BY s.started_at DESC LIMIT 60""", (uid,)).fetchall()
    sources = [r[0] for r in rows if r[0].startswith("http")]
    out, seen = [], set()
    for source, when, reached in rows:
        url, name = source, slug(source)
        if reached:
            name = reached[:-len(".txt.adaptive.html")] if reached.endswith(".txt.adaptive.html") else name
            # turn the saved file name back into its address, and keep it only if
            # that address really produces this file name
            bases = {u.split("?")[0].rsplit("/", 1)[0] + "/" for u in sources}
            guesses = sources + [b + name[len(slug(b)):] for b in bases if name.startswith(slug(b))]
            url = next((g for g in guesses if slug(g) == name), source)
            name = slug(url)
        is_url = url.startswith("http")
        path = os.path.join(TEXTS, name + ".txt" if is_url else os.path.basename(url))
        if name in seen or not (is_url or os.path.exists(path)):
            continue
        seen.add(name)
        book, chapter, opening = headings(path)
        tail = url.split("?")[0].split("#")[0].rstrip("/").rsplit("/", 1)[-1]
        fallback = re.sub(r"\.(html?|md|txt|pdf)+$", "", tail).replace("-", " ").replace("_", " ").capitalize()
        day = datetime.datetime.fromisoformat(when).astimezone()
        out.append({"url": url if is_url else None, "file": None if is_url else os.path.basename(url),
                    "title": (chapter or fallback or "A chapter")[:90],
                    "book": (book if book and book != chapter else urlparse(url).netloc or "Your file")[:90],
                    "opening": opening, "when": f"{day:%b} {day.day}"})
        if len(out) == limit:
            break
    return out


def state(conn, uid=None):
    """Everything the home page needs, for one reader."""
    chosen = db.get_setting(conn, "last_reader")
    if uid is None and chosen and conn.execute("SELECT 1 FROM users WHERE user_id = ?", (chosen,)).fetchone():
        uid = int(chosen)
    if uid is None:
        row = conn.execute("""SELECT u.user_id FROM users u LEFT JOIN sessions s USING(user_id)
                              GROUP BY u.user_id ORDER BY MAX(s.started_at) DESC LIMIT 1""").fetchone()
        uid = row[0] if row else db.get_or_create_user(conn, os.getenv("USER", "Reader"))
    prefs = db.get_prefs(conn, uid)
    prefs["profile"] = prefs.get("profile") or "comfort"
    last = conn.execute("""SELECT device_label, glasses FROM sessions WHERE user_id = ?
                           AND device_label IS NOT NULL AND device_label != 'legacy-csv'
                           ORDER BY started_at DESC LIMIT 1""", (uid,)).fetchone() or ("", 0)
    known = [d for d in db.known_devices(conn, uid) if d not in ("legacy-csv", last[0])]
    title, _, opening = headings(TEST)
    return {"uid": uid, "prefs": prefs, "recent": recent(conn, uid),
            "test": {"test": True, "title": title, "opening": opening,
                     "book": "Test passage, three minutes, the same for every reader", "when": ""},
            "readers": [{"uid": u, "name": n} for u, n, _ in db.list_users(conn)],
            "devices": [d for d in [last[0]] + known if d], "glasses": bool(last[1]),
            "camera": db.get_setting(conn, "camera_name"),
            "track": not int(db.get_setting(conn, "last_no_camera", "0") or 0)}


# ---------------------------------------------------------------- what it can do
class Problem(Exception):
    """Something the reader can fix; the message is shown to them as written."""


class Home:
    def __init__(self):
        self.key = secrets.token_urlsafe(16)     # so other web pages cannot press our buttons
        self.run = {"phase": None}
        self.change = threading.Condition()
        self.saving = threading.Lock()           # two switches at once must not undo each other
        self.watchers, self.last_seen = 0, time.monotonic()

    def tell(self, **run):
        with self.change:
            self.run = run
            self.change.notify_all()

    # -- sessions
    def start(self, a):
        with self.change:
            if self.run["phase"]:
                raise Problem("A chapter is already open. Close it first.")
            cfg = self.setup(a)
            self.run = {"phase": "text", "title": cfg.pop("title"), "track": not cfg["no_camera"]}
            self.change.notify_all()
        threading.Thread(target=self.session, args=(cfg,), daemon=True).start()
        return {}

    def setup(self, a):
        """Check the page's answers and turn them into what record.py expects."""
        path, url = None, (a.get("url") or "").strip()
        if a.get("test"):
            path = TEST
        elif a.get("file"):
            path = os.path.join(TEXTS, os.path.basename(a["file"]))
            if not os.path.isfile(path):
                raise Problem("That file is no longer here. Choose it again.")
        elif url:
            url = url if re.match(r"https?://", url) else "https://" + url
            if not re.match(r"https?://[^\s/]+\.[^\s/]+", url):
                raise Problem("That doesn’t look like a link. It should look like example.com/chapter.")
        else:
            raise Problem("Paste a link or choose a file first.")
        heads = headings(path or os.path.join(TEXTS, slug(url) + ".txt"))
        name = heads[0] if a.get("test") else heads[1]
        return {"uid": int(a["uid"]), "kind": "file" if path else "url" if a.get("original") else "url_adaptive",
                "url": url, "file": path, "no_camera": bool(a.get("no_camera")), "camera": a.get("camera"),
                "device": a.get("device") or "unnamed", "glasses": int(bool(a.get("glasses"))),
                "test": bool(a.get("test")),
                "reuse": bool(a.get("reuse")) and not a.get("test"),   # a test always learns the eyes afresh
                "feeling": a.get("feeling"),
                "chapters": min(10, max(1, int(a.get("chapters") or 3))),
                "title": name or (os.path.basename(path) if path else urlparse(url).netloc)}

    def session(self, cfg):
        base, problem, saved = dict(self.run), None, None
        env = dict(os.environ, ADAPTIVE_SETUP=json.dumps(cfg), PYTHONUNBUFFERED="1")
        try:
            p = subprocess.Popen([sys.executable, os.path.join(REC, "record.py")], cwd=HERE, env=env,
                                 stdout=subprocess.PIPE, text=True, errors="replace")
            for line in p.stdout:                # record.py marks its progress with "@..."
                word, _, rest = line.strip().partition(" ")
                if word == "@phase":
                    self.tell(**{**base, "phase": rest})
                elif word == "@problem":
                    problem = rest
                elif word == "@saved":
                    saved = json.loads(rest)
                else:
                    print(line, end="", flush=True)
            if p.wait() != 0:
                problem = problem or ("The session stopped because of an error. The details are in the "
                                      "terminal window you started the app from.")
        except Exception as e:
            traceback.print_exc()
            problem = f"The session could not start: {e}"
        self.tell(phase=None, problem=problem, saved=saved)

    def rate(self, a):
        """How hard it felt, asked once on the finish screen. Changing the answer
        replaces it, so one session never has two."""
        conn, sid = db.connect(DB_PATH), int(a["sid"])
        value = min(5, max(1, int(a["value"])))
        conn.execute("DELETE FROM checks WHERE session_id = ? AND kind = 'self_report' "
                     "AND prompt = 'difficulty 1-5'", (sid,))
        last = conn.execute("SELECT MAX(word_index) FROM words WHERE session_id = ?", (sid,)).fetchone()[0]
        db.add_check(conn, sid, "self_report", "difficulty 1-5", str(value), word_start=0, word_end=last or 0)
        return {}

    # -- everything else on the page
    def upload(self, name, text):
        name = re.sub(r"[^\w.\- ]+", "_", os.path.basename(name)).strip(" .")
        if not re.search(r"\.(txt|md|html?)$", name, re.I):
            raise Problem("That file type can’t be opened yet. Try a .txt, .md or .html file.")
        if len(text.split()) < 20:
            raise Problem("There isn’t enough text in that file to read.")
        os.makedirs(TEXTS, exist_ok=True)
        path, n = os.path.join(TEXTS, name), 2
        while os.path.exists(path) and open(path, encoding="utf-8", errors="replace").read() != text:
            stem, ext = os.path.splitext(name)   # same name, different text: keep both
            path, n = os.path.join(TEXTS, f"{stem} {n}{ext}"), n + 1
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        _, chapter, opening = headings(path)
        return {"file": os.path.basename(path), "title": chapter or name, "opening": opening}

    def prefs(self, a):
        new = {k: a[k] for k, ok in (("profile", ("comfort", "focus", "skim")), ("theme", ("auto", "light", "dark")))
               if a.get(k) in ok}
        new.update({k: int(bool(a[k])) for k in ("questions", "rewards") if k in a})
        if a.get("goal") in ("short", "half", "all"):
            new["goal"] = a["goal"]
        if "treat" in a:
            new["treat"] = str(a["treat"]).strip()[:60]
        with self.saving:
            db.save_prefs(db.connect(DB_PATH), int(a["uid"]), new)
        return {}

    def reader(self, a):
        conn = db.connect(DB_PATH)
        uid = db.get_or_create_user(conn, a["name"].strip()[:40]) if a.get("name") else int(a["uid"])
        db.set_setting(conn, "last_reader", uid)
        return {**state(conn, uid), "run": self.run}

    def profile(self, a):
        from recorder import progress
        if not progress.build(int(a["uid"])):
            return {"message": "Nothing to show yet. Read something first."}
        return {"go": f"/profile?k={self.key}"}

    def sheets(self, a):
        from recorder import export_notes, notes_pdf
        conn, uid = db.connect(DB_PATH), int(a["uid"])
        made, pdfs, failed = export_notes.export_user(conn, uid), 0, 0
        for (sid,) in conn.execute("SELECT session_id FROM sessions WHERE user_id = ?", (uid,)).fetchall():
            try:
                pdfs += bool(notes_pdf.export_pdf(conn, sid))
            except Exception:
                traceback.print_exc()
                failed += 1
        if not (made or pdfs or failed):
            return {"message": "No notes yet. Highlight a sentence while you read and it will show up here."}
        subprocess.run(["open", os.path.join(REC, "notes")])
        return {"message": f"{pdfs} study sheets are ready. The folder is open."
                           + (f" {failed} could not be made; the terminal says why." if failed else "")}

    # -- find my fit (recorder/fit.py)
    def fit(self, a):
        """One round of six passages, or its answers. The reader decides what to do with the result."""
        from recorder import fit
        conn, uid = db.connect(DB_PATH), int(a["uid"])
        if a.get("trials"):
            fit.save(conn, uid, a["round"], a["trials"])
            return {"result": fit.result(conn, uid)}
        if a.get("use") in fit.LAYOUTS:
            prefs = db.get_prefs(conn, uid)
            typo = dict(prefs.get("typo") or {})
            typo["comfort"] = {k: v for k, v in fit.LAYOUTS[a["use"]].items() if k != "name"}
            db.save_prefs(conn, uid, {"typo": typo, "profile": "comfort"})
            return {}
        return {**fit.plan(conn, uid), "result": fit.result(conn, uid)}

    def refit(self, a):
        from recorder import personalize
        m = personalize.fit(int(a["uid"]), DB_PATH, verbose=False)
        return {"message": f"Updated. {m['weight_you']:.0%} of what the page expects to be hard now comes from the words you tapped."
                if m else "It takes 15 tapped words to learn from, so the general model stays in use."}

    # -- pages
    def page(self, name="home.html"):
        conn = db.connect(DB_PATH)
        s = {**state(conn), "run": self.run}
        theme = s["prefs"].get("theme")
        safe = lambda v: json.dumps(v).replace("<", "\\u003c")  # noqa: E731  -- data inside <script>
        with open(os.path.join(REC, name), encoding="utf-8") as fh:
            t = fh.read()
        for k, v in {"__THEME__": f' data-theme="{html.escape(theme)}"' if theme in ("light", "dark") else "",
                     "__TOKENS__": TOKENS, "__FILE__": ICONS["file"], "__KEY__": safe(self.key),
                     "__ICONS__": safe(ICONS), "__STATE__": safe(s)}.items():
            t = t.replace(k, v)
        return t


# ----------------------------------------------------------------------- server
def handler(home):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json", code=200):
            data = (json.dumps(body) if kind == "application/json" else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, key):
            """Only our own page, on this computer. Any website can aim a request at
            localhost, so the address and the secret key are both checked."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost") and secrets.compare_digest(key or "", home.key)

        def do_GET(self):
            u = urlparse(self.path)
            if not self.allowed(parse_qs(u.query).get("k", [""])[0]):
                return self.reply({"error": "Open this from the app."}, code=403)
            try:
                if u.path == "/":
                    return self.reply(home.page(), "text/html")
                if u.path == "/fit":
                    return self.reply(home.page("fit.html"), "text/html")
                if u.path == "/state":
                    return self.reply({**state(db.connect(DB_PATH)), "run": home.run})
                if u.path == "/cameras":        # a fresh process sees cameras plugged in since we started
                    out = subprocess.run([sys.executable, "-m", "recorder.cameras"], cwd=HERE,
                                         capture_output=True, text=True, timeout=20).stdout
                    return self.reply(json.loads(out or "[]"))
                if u.path == "/profile":
                    with open(os.path.join(REC, "progress.html"), encoding="utf-8") as fh:
                        return self.reply(fh.read().replace("__HOME__", f"/?k={home.key}"), "text/html")
                if u.path == "/events":
                    return self.events()
                self.reply({"error": "Not found"}, code=404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                traceback.print_exc()
                self.reply({"error": f"That didn’t work: {e}"}, code=500)

        def do_POST(self):
            u = urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if not self.allowed(self.headers.get("X-Key")):
                return self.reply({"error": "Open this from the app."}, code=403)
            if size > MAX_BODY:
                return self.reply({"error": "That file is too big. Try one chapter at a time."}, code=413)
            body = self.rfile.read(size).decode("utf-8", "replace")
            try:
                if u.path == "/upload":
                    return self.reply(home.upload(unquote(parse_qs(u.query).get("name", ["text.txt"])[0]), body))
                action = {"/start": home.start, "/prefs": home.prefs, "/reader": home.reader,
                          "/profile": home.profile, "/sheets": home.sheets, "/refit": home.refit,
                          "/rate": home.rate, "/fit": home.fit}.get(u.path)
                if not action:
                    return self.reply({"error": "Not found"}, code=404)
                self.reply(action(json.loads(body or "{}")))
            except Problem as e:
                self.reply({"error": str(e)}, code=400)
            except Exception as e:
                traceback.print_exc()
                self.reply({"error": f"That didn’t work: {e}"}, code=500)

        def events(self):
            """Hold the line open and send each change. When the window closes, writing
            fails, and that is how the app knows nobody is looking any more."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            home.watchers += 1
            sent = home.run
            try:
                while True:
                    with home.change:
                        home.change.wait_for(lambda: home.run is not sent, timeout=2)
                        now = home.run
                    self.wfile.write(b": still here\n\n" if now is sent else f"data: {json.dumps(now)}\n\n".encode())
                    self.wfile.flush()
                    sent = now
            except OSError:
                pass
            finally:
                home.watchers -= 1
                home.last_seen = time.monotonic()

    return Handler


def catch_up():
    """Readings from before the line rhythm was measured: work theirs out while nobody is waiting for it."""
    try:
        from recorder import rhythm
        conn = db.connect(DB_PATH)
        for uid, *_ in db.list_users(conn):
            rhythm.backfill(conn, uid)
    except Exception:
        traceback.print_exc()


def main():
    home = Home()
    threading.Thread(target=catch_up, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(home))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/?k={home.key}"
    window = scratch = None
    if os.environ.get("ADAPTIVE_NO_WINDOW"):     # for tests
        print(url, flush=True)
    elif os.path.exists(CHROME):
        scratch = tempfile.mkdtemp(prefix="adaptive-reading-")   # its own window, not a tab in yours
        window = subprocess.Popen([CHROME, f"--app={url}", f"--user-data-dir={scratch}", "--no-first-run",
                                   "--no-default-browser-check", "--window-size=1180,880"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("Adaptive Reading is open. Close its window to quit.")
    else:
        webbrowser.open(url)
        print("Adaptive Reading is open in your browser. Press Ctrl+C here to quit.")
    try:
        opened = False
        while True:                              # quit once the window has been closed for a few seconds
            time.sleep(1)
            opened = opened or home.watchers > 0
            quiet = home.watchers == 0 and time.monotonic() - home.last_seen > 6
            if opened and quiet and not home.run["phase"] and (window or os.environ.get("ADAPTIVE_NO_WINDOW")):
                break
    except KeyboardInterrupt:
        pass
    server.shutdown()
    if window:
        window.terminate()
        try:
            window.wait(5)
        except subprocess.TimeoutExpired:
            pass
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
