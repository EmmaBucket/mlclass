# Adaptive Reading

**An eye-tracking reading tool that adapts text to the person reading it, for anyone who finds long technical reading hard going.**

Point a webcam at yourself, open a textbook chapter, and the page rebuilds itself: cleaner typography, the hard words marked, a voice that reads along at *your* measured pace, highlights that become a study sheet, and a layout that quietly learns which words slow *you* down. Everything runs locally; nothing leaves your machine.

This started as a machine-learning course project (Math 408, CSU Channel Islands) and became a working tool I use for my own reading.

Repository: https://github.com/EmmaBucket/mlclass

---

## What it does

| While you read | What happens |
|---|---|
| **Adaptive page** | Any web chapter or local text file is rebuilt with accessibility-informed typography: measured line lengths (62 characters, not 38 by accident — see *lessons*), generous spacing, the author's own headings and bold preserved, code blocks and equations rendered properly (`\beta_0` → β₀, spoken as "beta zero"). |
| **Three reading modes** | *Comfort* (big and open, long paragraphs get breathing space, sooner where the text is hard), *Focus* (calm and dense), *Skim* (topic sentences stay sharp, the rest recedes). Your choice is remembered. |
| **Text controls** | Size, line spacing, line length, word and letter spacing — per mode, saved, restored, with a one-click reset. Light and dark themes with computed WCAG contrast (11:1 body text in both). |
| **Read-along** | The browser's own speech engine reads at the pace *your* eyes were measured to read, with karaoke highlighting, resume-where-you-stopped, and per-paragraph start buttons. Pauses when you look down at your notes; resumes when you look back. |
| **Highlight → note → study sheet** | Drag to highlight a sentence, tag it (question / definition / important / to-do), write a note whenever. At the end you get Markdown and a printable PDF that separates *what the text said* from *what you thought*. |
| **It shows what you skipped** | Scroll past a part without reading it, and the whole part gets a quiet colour with a label: *Skipped · why?* The words themselves don't change. One button takes you there, and the next one takes you back to the very line you came from. |
| **When your mind wanders** | Press **D**, tap the last word you remember, say whether it set you off, and park the thought for later. The camera helps by noting where your eyes stopped going line by line. It may *ask*, if you allow questions. It never dims or changes the page. |
| **Chapters flow** | The next chapters are pre-built; the voice rolls straight into the next one. |
| **Your reading profile** | Every session feeds a personal page: sessions, tired-vs-rested comparisons, which mode holds your attention, what you highlighted, and *exactly* what the system has learned about you and what it deliberately hasn't. |

Camera optional: a **just read** mode gives you the page, voice, and notes with no tracking at all.

## How it works

```
web page / text file
        │  extract prose, headings, emphasis, code, figures, TeX
        ▼
   adapt.py ──► self-contained HTML page (modes, controls, voice, notes, focus)
        │                        ▲
        │ opens in Chrome        │ per-reader difficulty model + preferences
        ▼                        │
   record.py ──► webcam ► MediaPipe iris ► follow-the-dot calibration ► gaze → word
        │  every frame: gaze, blink, lean-in, frown, presence, scroll, mode, notes
        ▼
   reading.db (SQLite, local) ──► personalize.py (refit after every session)
                               ──► progress.py  (your reading profile)
                               ──► notes_pdf.py (study sheets)
```

**The difficulty model.** Trained first on the [GECO corpus](https://expsy.ugent.be/downloads/geco/) (Ghent Eye-Tracking Corpus: 19 readers, 534,000 words, lab eye-tracker). A word's predicted difficulty comes from its length and corpus frequency — the two effects that replicate across every reader, including me. After 15 tapped words, a second model is fitted on *your* taps and blended with the population model using shrinkage (`weight = taps / (taps + 40)`), so it slides from "general reader" to "you" as evidence accumulates, and never jumps. The camera used to teach it too, and no longer does: with the recorded gaze moved 3 to 6 lines away, the model "learned" the same pattern, so it had not come from the words being read.

**The attention rule.** *Where* the eyes are on the screen is too coarse to tell reading from staring: the first version counted gaze on the text and called 83–100 % of every session distracted. What a webcam does see well is the *rhythm* of reading. The eyes creep to the right and jump back, line after line. `recorder/rhythm.py` adds up evidence for every half second outside such a line, takes it off for every half second inside one (a cumulative sum, [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100)), and says "stopped" when enough has piled up.

The control is the same recording **played backwards**, where every jump points the wrong way. In the six clear recordings of one reader the eyes were inside a line 57–81 % of the time forwards, and 2–13 % backwards. In five others the rhythm was not clear, and there the app says nothing. With 40 seconds of real not-reading put into real reading at 174 places, it noticed 82 % of them, 17 to 20 seconds after they began. It can't see a mind that wanders while the eyes keep going, and it can't tell a daydream from a hard sentence or a look at the keyboard.

## Lessons this project learned the hard way

These are the findings I'm proudest of, because each one was a confident-looking number that turned out to be wrong.

1. **The first model was cheating.** My original "reading breakdown" label was defined as *reading time > 2 SD*, and reading time was also an input feature. AUC 0.97 — and a one-line `if` statement reproduced the label 100 % of the time. A model that scored 0.999 on just the two columns the label was built from proved it. The honest replacement — predict dwell from **text alone**, evaluated on readers the model has never seen — scores **AUC 0.75–0.80**. A real 0.75 is worth more than a fake 0.97.

2. **Which words are hard is predictable; whether *you* are struggling right now is not.** Text features predict dwell at AUC 0.80. "Harder for this reader than the word usually is" sits at AUC 0.50 — chance — from text, from the crowd, and from recent behaviour. It *persists* across paragraphs (r = 0.25), so it can be measured and reacted to, but not forecast. That split is the architecture: **predict the text, measure the reader.**

3. **Personalising *which* words are hard barely helps; personalising *when to intervene* does.** Training on a reader's own first session vs. four strangers changed AUC from 0.679 to 0.685. Hard words are hard for everyone. What is personal is the threshold.

4. **A webcam resolves about a 21 × 11 grid.** Crossing a 13-inch screen moves the iris ~5 % of the eye's width; divided by jitter, that's ~70 × 80 px cells. Word-level gaze is physically out of reach on a laptop, line-level on a monitor. So the design deliberately does **not** run automatic typography experiments: the instrument cannot measure what a font change moves, and the natural "reading speed" reward is coupled to layout in a way that would push toward smaller text and longer lines. Instead, every setting you choose is kept, logged, and shown back to you.

5. **Comfort mode had been showing 38 characters per line for weeks.** `max-width: 34rem` measures against the page's base font, not the reading font. Line length is now set in `ch` and the defaults were measured on rendered lines.

6. **Bugs that don't crash are the dangerous ones.** A scrolling container the recorder couldn't see silently attributed every gaze to the wrong word for a whole session; a reused calibration from a different screen carried a "good" error number; a mouse-up handler turned every stray click into a permanent highlight. All three produced clean-looking data. The fix each time was a check that compares the data to something it must agree with — and now those checks run automatically.

## Evidence behind the design choices

The full list, with how strong each finding is and what the app does with it, is in [docs/EVIDENCE.md](docs/EVIDENCE.md). The findings that shaped the app most:

- **Read-aloud support** has the strongest evidence of anything in the app. For students with reading disabilities the average effect on comprehension is *d* = 0.35, 95% CI 0.14–0.56 ([Wood et al., 2018](https://pubmed.ncbi.nlm.nih.gov/28112580/)). For readers in general the gain appears only when the voice sets the pace (*g* = 0.41) and not when reading is self-paced (*g* = 0.06) ([Clinton-Lisell, 2023](https://files.eric.ed.gov/fulltext/EJ1403866.pdf)). Highlighting the spoken word added nothing measurable over the voice alone in 8–12-year-olds ([Keelor et al., 2023](https://pubmed.ncbi.nlm.nih.gov/37119436/)); it is kept because it holds your place.
- **Letter and word spacing** has mixed evidence. It helped in [Zorzi et al., 2012](https://pubmed.ncbi.nlm.nih.gov/22665803/) and, in 24 university students with dyslexia, improved accuracy ([Sjoblom et al., 2016](https://eric.ed.gov/?id=EJ1120026)), but wider letters *without* wider word gaps slowed children down ([Galliussi et al., 2020](https://pubmed.ncbi.nlm.nih.gov/32172467/)). So Comfort widens the word gaps by default, and the letter-spacing slider now widens them along with the letters.
- **Short lines** (2–3 words) made struggling high-school readers 27% faster in one study ([Schneps et al., 2013a](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0071161)); in a second, only some benefited and stronger decoders did better with long lines ([2013b](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0075634)). It is a switch to try, not a default.
- **ADHD: less eye movement, and short prompts.** Students with ADHD understood more when words appeared one at a time in one spot; readers without ADHD found that harder ([Moussaoui et al., 2025](https://doi.org/10.1017/s1355617725101628)). So it could only ever be a choice, and it is not built yet. Only the abstract was read.
- **Dyslexia fonts** (OpenDyslexic, Dyslexie) show no benefit: *g* = −0.04, 95% CI −0.15 to 0.07, across 15 studies of children ([Azzarello et al., 2026](https://strathprints.strath.ac.uk/97732/)) — so they are not offered. The stack tries Atkinson Hyperlegible, falls back to Verdana.
- **"Bionic" bolding of word beginnings** has no measured speed benefit ([Snell, 2024](https://pubmed.ncbi.nlm.nih.gov/38723450/)); an early Skim mode did exactly this and was replaced with topic-sentence emphasis.
- **Coloured overlays** for "scotopic sensitivity" are not supported by the ophthalmology literature; a warm off-white background is offered as a comfort preference, not a treatment.
- **Say it back, out loud.** Learners with dyslexia did worse than their peers when they had to *type* an answer from memory, and equally well when they *said* it ([Wilschut et al., 2024](https://escholarship.org/uc/item/57w2x9vr)). At section breaks the voice pauses, you say the gist aloud and tap how it went. No microphone is used.
- **A question when attention drifts.** Asking readers to explain the passage at that moment, then re-read, improved comprehension a week later (*d* = 0.35 and 0.31) but not immediately ([Mills et al., 2020](https://par.nsf.gov/servlets/purl/10284391)). That study used a research-grade eye tracker, so here a drift only ever *asks* — it never changes the page.
- **No single eye movement gives a wandering mind away.** Over 16 data sets, readers whose mind wandered skipped a few more words and looked at each word less often; blinks did not differ ([Mézière et al., 2025](https://doi.org/10.3758/s13421-025-01797-8)). Those are movements between words, which a webcam can't follow. So the app looks for something coarser (are the eyes going line by line at all?) and leaves the rest to the reader.
- **Webcam attention detection is weak, so treat it as a hint.** In one study webcam gaze detected off-task thought better than chance, but modestly ([Hutt et al.](https://learninganalytics.upenn.edu/ryanbaker/BRMWebcamGaze.pdf)). In 43 neurodivergent students, time spent looking at the text was *not* related to off-task thought ([Wong et al., 2023](https://learninganalytics.upenn.edu/ryanbaker/lak2023-65.pdf)). Both used broad regions of the page, not single words or lines.

## Setup (macOS)

```bash
# 1. environment (Python 3.10 in conda; the scripts re-launch themselves here automatically)
conda create -n mlclass python=3.10
conda activate mlclass
pip install -r requirements.txt

# 2. a natural voice (free): System Settings → Accessibility → Read & Speak →
#    System voice → Manage Voices… → download "Ava (Premium)" or "Zoe (Premium)"

# 3. Google Chrome installed (the page runs in it; the driver is fetched automatically)
```

The camera, MediaPipe face mesh, and macOS display/camera enumeration (via PyObjC) are macOS-only today. Everything else — page building, voice, notes, profile — is plain Python + a browser.

## Run

Double-click **`Read.command`**, or:

```bash
python app.py                # opens the home page in its own window
```

Paste a link, choose a file, or pick up at the chapter you reached last time. Choose how the page should look (each layout is shown in its own type), switch **Follow my eyes** on or off, and press **Start reading**. Everything else is remembered. Press **Finish** on the page when you are done.

Keys on the page: **M** highlight the sentence you're on · **1–4** tag it · **U** undo · **N** notes · **T** text settings · **F** / **Esc** spotlight one paragraph · **D** my mind wandered · **⌘/Alt →** next chapter · **?** help.

**My reading** shows what you marked, what stuck and how the pages adapt to you. **My notes** writes your highlights out as printable study sheets.

### It remembers what was hard

Tap any word for its syllables, its sound and its meaning (from the Mac's own dictionary, offline). You can write the meaning in your own words, and that version always comes first. From then on:

- the word gets a dotted underline in every chapter, once per paragraph, and is listed under **Words to know first** before the chapter starts;
- it fades after three sessions of reading past it without a tap, or as soon as you press **I know this one**;
- a part you marked "lost it" or "partly" carries a note the next time you open that text;
- after 15 tapped words, the word-difficulty model starts learning from them. Nothing else teaches it.

Taps are used because they are exact; the camera is off by about three lines of text, too coarse to say *which word* was hard. The author's text is never rewritten: in one study, readers with dyslexia found texts easier when they could [ask for a simpler word](https://www.changedyslexia.org/publications/pdfs/2013-W4A-DysWebxia%20More%20Accessible%20Text.pdf), while [automatic replacement did not improve readability](https://rd.springer.com/content/pdf/10.1007/978-3-642-40498-6_15.pdf).

In a simulation with pretend readers, learning the *pattern* (word length and rarity) improved the choice of words to mark by only 0 to 2 points. Remembering the exact words added up to 8 more for readers whose trouble is rare words, which the general model handles worst (46% to 55% overall). For the other two kinds of reader the general model was already good (82% and 94%), and remembering words did not improve it: by 100 taps it was 2 points lower. Whether any of this improves comprehension for real readers has not been tested.

### It learns your eyes from a dot you follow

Before reading with the camera on, a dot winds down the page along six lines, and you follow it with your eyes (about a minute). You set its speed while watching it, and choose between the full version and a short one (four lines, about 45 seconds on a large monitor at the usual speed, 35 a step faster). The app remembers both. It replaces nine dots that stood still. How it works, and why:

- **It glides.** The browser draws the dot as often as your screen can (60 to 144 times a second), while the camera is read separately and each picture is matched to where the dot was at that moment. In the first version one loop did both, so the dot could only move when the camera had a picture ready: 24 jumps a second of about 5 mm each on a large monitor, which the eyes see as a stutter. Now a step is under 1 mm.
- **It goes to and fro, and only as wide as the text.** There is no jump back to the left, and on a wide monitor you never have to follow it into the far corners. Because it moves both ways, the delay between eye and camera shows too, and is taken out.
- **Hundreds of measurements instead of nine.** One glance away used to spoil a ninth of everything. Now the app sees whether your eyes moved the way the dot did, and shows only the missed lines again, slower.
- **Up and down uses only what has a reason to know it:** how high the iris sits between the corners of the eye, and how far the lids are open. The turn of the head helps for left and right, but it drifts a different way every time the dot goes down. With it, a line kept out of the learning was 194, 103 and 80 px off in the three real calibrations so far. Without it: 149, 52 and 72 px.
- **The iris is measured against the corners of the eye, not the eyelids.** The upper lid travels down with the eye, so the two movements cancelled each other out. In one real session left and right was nearly perfect (r = −.99) while the top and the middle of the screen looked the same.
- **An honest error.** Six still dots (four in the short version) measure how far off it is. Each is judged by what was learned from everything except that dot. The old number came from the same nine dots it was fitted to.
- **A result in words**: "left and right about a word off, up and down about 3 lines off", what the app can do with that, and what would help (light, distance, a turned head), each only if it was measured.
- **Next time on the same screen: a quick check of 15 to 20 seconds** that moves the earlier result to today's seat.

**On real eyes, three times so far** (one reader, glasses, a 27-inch class monitor; the third with the gliding dot). Worked out again with today's method, the app was 96, 139 and 87 px off across, and 99, 72 and 86 px up and down, on dots it had not seen: about one to one and a half words, and one and a half to two lines. The measurements were chosen with these three recordings in hand, so the next one is the fair test. In the two longer readings (28 minutes in all) the measured height went down with the reader on 37 of the 38 longer stretches where the page stood still (average r = .62 and .68). The nod of the head is not used: it follows the dot, but it does not follow reading. Leaving out a third to half of the lines of these recordings changed little (on average 83 px up and down with all of them, 84 with four). The short version itself has not been tried on real eyes yet.

**On pretend readers**, 40 to 48 per number, with a face model whose landmarks wander more and more. Typical miss up and down, in pixels on a laptop (a line of text is about 50):

| How shaky the picture is | Nine dots, really | Full, really | Full, what it reports | Short, really |
|---|---|---|---|---|
| steady | 35 | 31 | 28 | 27 |
| a little | 87 | 54 | 57 | 59 |
| more | 166 | 90 | 101 | 95 |
| a lot | 270 | 142 | 177 | 161 |
| very | 294 | 184 | 214 | 201 |

On a large monitor the picture is the same (43 to 310 px with nine dots, 25 to 182 px with the moving one). So it is better at every level, but on a shaky picture still lines off, and it says so. The nine dots flattered themselves: with a very shaky picture they reported 165 px for both directions together, while up and down alone was really 294.

One idea did not work: repairing the line afterwards from the order of reading. On pretend readers with a steady picture it found the right line 99% of the time. On the one real session where the truth is known, real eyes did no better (40% right) than eyes taken from another moment (40 to 45%), so it is not in the app.

### The voice, the mark and the page stay together

- **No holes between paragraphs.** The next paragraph is handed to the voice while the current one is still being read. The silence in between went from about 1.1 to about 0.7 seconds, the same as between two sentences.
- **One soft mark glides from word to word.** Before, every word flipped to dark on bright yellow and back, about three times a second.
- **The page rolls slowly**, a few lines at a time when the voice starts a new line, instead of jumping nearly half a screen. If you scroll yourself, it lets go.
- **The voice menu says what is really installed.** If your chosen voice is missing on this Mac, it tells you which one reads instead and how to get a natural one, free. The voices come from macOS and work offline; your text is not sent anywhere.

### It follows your eyes by the voice

While the voice reads, the app knows exactly where on the page you should be. So instead of asking "which pixel are you looking at?" (which needs a calibration, and is only as good as that calibration), it asks "are your eyes moving with the text?". That needs no dots, and works wherever the camera is, as long as it can see your eyes.

Tested on one real session (one reader, bright room, glasses, dots off by 265 px): over 20-second stretches it told real following from mismatched eyes and voice 99% of the time (AUC). Calibrating from the voice also cut the sideways error from 285 to 151 px on words it had not learned from yet. That is still not word-level, and reading **without** the voice has not been tested this way.

What the page does with it:

- a part the voice read while your eyes were elsewhere gets the quiet colour described below, with the label *Eyes elsewhere · why?*;
- before the chapter ends, those parts are offered once more. Each says why it is there ("It got about 2 seconds of your time. At your pace it takes about 20 seconds"), what it says (the sentence that carries most of the words this text keeps coming back to, in the author's own words), and can be read to you on its own. This is worked out on your computer: nothing is sent anywhere, and nothing is made up;
- changing the mode, the text size or a panel keeps the line you are reading where it was. Before, switching from Comfort to Focus moved one reader 17 paragraphs ahead, and the app then called those "missed";
- the next time you open the text, a note sits above the parts where your eyes wandered off.

### It shows what you skipped

The app knows how long every part was on your screen, and how long it takes at your own pace. If you scroll past a part that got less than a quarter of the time your other parts usually get, the whole part is coloured, about four seconds after the page comes to rest.

- **The part, not the words.** Only the background changes. Nothing turns bold, nothing moves, nothing is dimmed.
- **There and back.** A button says "You skipped 4 paragraphs" and takes you there. It then turns into "Back to where you were". Once you are back at that line, with the button or by simply reading on, the sentence lights up for five seconds. One tap on "On purpose" clears the colour instead.
- **The label says why**: how long the part was on your screen, how long it takes you, and the sentence that says most of it. You can have it read to you, or answer "I did read it" or "I skipped it on purpose" (or "I was listening", if the voice read it while you looked elsewhere). Once you have read it, the colour goes.
- **It can be switched off** with "Show me what I skipped" under **Aa**. Skim mode marks nothing, because there skipping is the point.

Tried on two real readings, one of them at two screen sizes: of 227 parts one was coloured, a newsletter box that really had been passed over. To imitate skips, pieces were cut out of the recordings. A skip of one and a half screens or more was noticed 90 to 100% of the time, a whole screen 69 to 81%, half a screen 23 to 44%, and a few lines 10 to 19%. The rule is careful on purpose: a mark in the wrong place is worse than none. A far jump only counts after 12 seconds of reading there, so that looking how a text ends marks nothing. Whether the colour makes people go back and read has not been tested.

### When your mind wanders

A recording can show *that* your eyes left the lines and about where. It can't know which word set off a daydream. You can, so there is a button for it.

- **Press D** or **Daydream**. Tap the last word you remember, and say whether it set you off. You can park the thought, with the moment it gets its turn ("call the bank tomorrow at 10"). It waits for you on the home page, and the page takes you back to the start of that sentence.
- **Where your focus went**, in your reading profile, shows every half minute of your last readings, the places where your eyes left the lines, the daydreams you caught, and what you skipped and have not read since. Recordings without a clear rhythm are left out.
- **It waits for eight daydreams** before it says anything about how often a word was the cause. With fewer, it would be a coin toss.

### Every word looks the same

Comfort used to make the words the model expected to be hard bold and tinted. It made the rest look skippable, so that is gone. [Yeari et al. (2017)](https://doi.org/10.1111/1467-9817.12072) found that highlighting some information cuts re-reading of the rest, and bolding parts of words did not speed up reading in [Snell (2024)](https://doi.org/10.1016/j.actpsy.2024.104304) or change eye movements in [Beelders (2025)](https://doi.org/10.3390/jemr18050049). The model now decides how soon a long paragraph gets a breathing space. That last part is a design choice; no study was found that tests it.

### Questions and rewards are your choice

Both are off until you switch them on, on the home page or under **Aa**. With both off, nothing is added to the text.

- **Ask me how it's going**: after each part of about 300 words, one line at the bottom of the window asks "Easy, okay or hard?". The voice keeps going and the line leaves by itself. Now and then a "say it back" card asks for the gist.
- **Reward my progress**: a dot fills in for each part you really read, and a treat you picked waits at the goal you set. Rushing past text doesn't count. Nothing is ever taken away, there are no streaks, and the camera has no say in it. The parts start short and grow a little with every goal you reach.

### Pictures stay as their author made them

A picture keeps the width it had on the original page, in every mode, text size and theme. Portraits, icons and covers of other articles are left out: one blog post had 25 of those and not a single figure of its own.

### Tables stay tables

Tables on a web page used to be dropped without a word; now their rows and columns are kept, and so are small headings and lists of definitions. A table looks the same in every mode and is skipped when the page is read aloud. Its words can be tapped and highlighted like any other. Menus, info boxes and pages that only use a table for their layout are not turned into tables. Markdown files can contain tables too. A link is fetched fresh each time it is opened, so older texts get their tables the next time.

### What the page took from your reading

Press **?** on the page for a list of what came from you, and what each thing changed in this text: your layout, your pace, the words you tapped, the parts that slipped away last time. The word model is compared with an average reader's on the same text, so "learned from you" never sounds like more than it did. On all 17 texts tried so far it changed nothing: longer and rarer words are harder for everyone, in the same order. What does change the page is what you set, what you tap, and how fast you read.

### Comfort learns what suits you

- **Find my fit** (three minutes, no camera): six short texts in three spacings, timed, with one question each. It says "too close to call" when it is. In simulation one round picks the true best about half the time (guessing gets a third), so a second round on another day is worth it.
- **More space**: when you call a part hard, the app offers more space or a slower voice. Your choice is remembered, can be undone, and always loses to your own settings under **Aa**.
- **Your face as a clue**: the camera's numbers for each part (frown, blinks, leaning in) are saved next to your answer. They change nothing until a model trained on *your* answers beats the text and your taps on readings it has never seen. **My reading** shows how far along that is.

### Testing with other people

1. Click the name at the top right and choose **Add a reader…**. A nickname or initials is enough. The box lists what the camera saves, so each person can be told before they agree.
2. The three-minute **test passage** is already selected. It is an original text and looks the same for everyone, with no words marked: data from a page the model had already marked would teach it its own guesses.
3. After reading, they tap any word that slowed them down. That gives an exact answer for every word in the passage, from every reader.
4. The moving dot is always done in full for a test. The finish screen says what the camera could follow, asks how hard the text felt, and offers **Next person**.

Two cautions. Readings from before version 32 carry a calibration error that was measured on the same dots it was fitted to, so it is too low; do not compare it with newer ones. And if the data is for coursework or research, ask first whether your institution needs to approve collecting it.

## Data and privacy

All data lives in **`recorder/reading.db`** on your machine — one SQLite file with your sessions, per-frame gaze samples, highlights, notes, and preferences. Nothing is uploaded anywhere. (Selenium, which opens the browser, would report anonymous usage statistics to an outside service; the app switches that off.) No video is ever stored: the camera frames are reduced to a few numbers per frame (iris position, eyelid opening, head direction, distance, brow) and discarded. The same numbers are kept from the moving dot, so a better method can be tested on them later.

This repository contains **code only**. The database, session screenshots, exported notes, and downloaded chapter text are excluded (see `.gitignore`).

## Limitations, honestly

- **n = 1.** The personal model, the attention rule, and every "my data shows" statement in the profile page are one reader's data. The population model is 19 bilingual adults reading one Agatha Christie novel, which is a proxy for reading difficulty rather than a clinical reading-difference dataset.
- **Comprehension is not yet measured.** Dwell time is a proxy. The say-it-back ratings are a first step, but they are self-ratings, not test scores; until they accumulate, "faster" cannot be distinguished from "skimmed."
- **Most of the reading research is on children.** Only a few of the studies above tested adults or university students.
- **Struggle detection is not trained yet.** It needs about 40 usable answers (roughly ten readings) before it can even be tested, and the facial research suggests a modest result.
- **Small skips go unseen.** A few lines left out on a screen that doesn't scroll look the same as lines that were read.
- **Webcam precision** limits gaze to line-level at best (see lesson 4). Blink rate, presence, lean-in, and frown are calibration-free and comparable across sessions; anything word-level needs calibration under ~60 px.
- **The reading-mode comparison in the profile is not an experiment.** You choose when to switch modes, so a mode used for hard passages will look slower even if it helps.

## Project structure

```
recorder/
  home.html        the home page (served by app.py to this computer only)
  theme.py         colours, type and icons shared by every screen
  record.py        capture loop, calibration, page bridge
  dots.py          the moving dot: where it goes, whether it was followed, what was off
  dots.html        the page that draws it, as smoothly as the screen can
  screens.py       draws the camera check
  cameras.py       which cameras are connected right now
  passages/        the test passage every tester reads
  adapt.py         builds the adaptive page (typography, modes, voice, notes, TeX → Unicode)
  features.py      iris → gaze, blink (EAR), lean-in, frown from MediaPipe landmarks
  calibrate.py     iris → screen: learned from the dot, tested on dots it has not seen
  db.py            SQLite schema (users, sessions, samples, words, events, notes, checks, settings)
  personalize.py   per-reader difficulty model from tapped words, with shrinkage toward the GECO prior
  follow.py        are the eyes with the voice? needs no dots
  rhythm.py        are the eyes going line by line, and where did they stop? needs no dots
  focus.py         the part of your profile about focus, daydreams and skipped parts
  struggle.py      which parts were hard work, and whether the face may help to tell
  fit.py, fit.html Find my fit: a short test of three spacings
  words.py         the word memory: meanings, what needed help, when to let a word go
  progress.py      your reading profile (HTML)
  notes_pdf.py     printable study sheets (Chrome print-to-PDF)
  export_notes.py  Markdown export
  import_csv.py    migrates the early CSV recordings into the database
app.py             the app: a small local server behind the home page
diagnostics/       the analyses behind the lessons above (label-leak check, honest baseline,
                   personalisation test, granularity test, first validation on my own sessions)
Notebooks/         the original coursework (MLP and LSTM on GECO)
Read.command       double-click launcher
requirements.txt
```

## Acknowledgements

- **GECO** — Cop, U., Dirix, N., Drieghe, D., & Duyck, W. (2017). *Presenting GECO: An eyetracking corpus of monolingual and bilingual sentence reading.* Behavior Research Methods, 49, 602–615.
- **MediaPipe** face mesh for iris landmarks; **Selenium** for the page bridge.
- Reading material used during development: Daniel Nettle, *From Questions to Knowledge: Data Analysis for Psychology and Behavioural Science using R* (bookdown.org).
- Built with AI-assisted pair programming (Claude Code) for implementation, debugging, and the adversarial review of the analyses. The design decisions, the target definitions, and the reading experience are mine — and so are the lessons.

*If you read differently, you should be able to read anyway.*
