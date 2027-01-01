# What the research says, and what this app does with it

How to read this page: **Strong** = several studies or a meta-analysis agree. **Some** = one or a few good studies. **Weak** = small, mixed, or not measured on reading. Most papers were read as abstracts only (the full texts sit behind paywalls), so check the paper before you quote a number from here.

## 1. The layout

| Question | What was found | Strength | What the app does |
|---|---|---|---|
| Text size | Sizes 10 to 26 were compared on screen. Bigger was easier, and understanding was better at 18 and 26 ([Rello et al., 2016](https://doi.org/10.1145/2858036.2858204)) | Some | 19 px in Focus and Skim, 22 px in Comfort, up to 30 |
| Line spacing | Very tight (0.8) and very wide (1.8) looked slightly worse, but the effect was marginal (same study) | Weak | 1.65 to 1.9, adjustable |
| Which font | The same person read up to 35% faster in their best font than in their worst, with no loss of understanding, and no font won for everyone ([Wallace et al., 2022](https://doi.org/10.1145/3502222)). Children understood more in their own best font, but only 58% had a stable best one ([Sheppard et al., 2023](https://doi.org/10.3390/educsci13090864)) | Some | One clear font per layout. A personal font test is not built yet |
| "Dyslexia fonts" | No faster and no more accurate ([Kuster et al., 2017](https://doi.org/10.1007/s11881-017-0154-6); [Galliussi et al., 2020](https://doi.org/10.1007/s11881-020-00194-x)) | Strong | Not offered |
| Letter and word spacing | Wider letters *without* wider word gaps slow reading down (Galliussi). Wide letters also slow fast readers ([Korinth et al., 2020](https://doi.org/10.3389/fpsyg.2020.00444)) | Some | Word gaps always grow with letter gaps; never forced on anyone |
| Line length | About 55 characters *felt* easiest, but what people found easy did not match how well they read ([Dyson & Kipping, 1998](https://openalex.org/works?search=The%20Effects%20of%20Line%20Length%20and%20Method%20of%20Movement%20on%20Patterns%20of%20Reading%20from%20Screen)) | Some | 56 to 62 characters, plus a short-lines switch |
| Alignment | Accessibility rules say not to justify text ([WCAG 1.4.8](https://www.w3.org/WAI/WCAG22/Understanding/visual-presentation)). I found no strong experiment on this for English | Weak | Left-aligned, no hyphenation |
| Headings | Texts with headings were understood better ([Prinz-Weiß et al., 2023](https://doi.org/10.1002/acp.4076)) | Some | Headings are always kept |
| Dark or light | Dark text on a light page was read better by young and older adults ([Piepenbrock et al., 2013](https://doi.org/10.1080/00140139.2013.790485)). One small study found the opposite ([Muhamad et al., 2024](https://doi.org/10.31584/jhsmr.20241095)) | Some | Light by default (follows the Mac), dark is a choice |
| Coloured overlays | No reliable evidence ([Suttle et al., 2018](https://doi.org/10.1111/cxo.12676)) | Strong | Not offered |
| Colour gradients along the line | Slower and rated harder in some beginning readers ([Koornneef et al., 2022](https://doi.org/10.1016/j.chbr.2022.100197)) | Some | Not offered |

**The main lesson: people differ, so a fixed "best layout" does not exist.** Three spacing themes, from tight to airy, came out of studies with hundreds of readers, about half of them with dyslexia ([Cai et al., 2023](https://doi.org/10.48550/arxiv.2303.04221)). *Find my fit* uses the same idea with its own three settings.

## 2. Accessibility

Checked in the browser on every screen of the app, in light and dark (reading page, home, Find my fit, profile):

- Contrast: at least 4.5:1 for normal text ([WCAG 1.4.3](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html)). The text you read is always above 7:1, the stricter level ([1.4.6](https://www.w3.org/WAI/WCAG22/Understanding/contrast-enhanced.html)), except the words Skim dims on purpose.
- Every button is at least 24 by 24 pixels ([2.5.8](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html)) and has a name a screen reader can say.
- Line, letter and word spacing can go past the values in [1.4.12](https://www.w3.org/WAI/WCAG22/Understanding/text-spacing) without breaking the page.
- Moving parts stay still if the Mac is set to reduce motion.

This was an automatic check. Nobody has tried the app with a screen reader yet.

## 3. Rewards

| Finding | Strength | What the app does |
|---|---|---|
| Rewards you *expect for doing* a task lower interest in it afterwards (*d* = −0.36 to −0.40). Being told how you are doing raises it (*d* = 0.31 to 0.33). 128 studies ([Deci et al., 1999](https://doi.org/10.1037/0033-2909.125.6.627)) | Strong, though others dispute how general it is | The dots say what you did. No points, badges or streaks |
| Token systems change behaviour in class (0.82), a little less for schoolwork than for behaviour. Children only, single-case studies ([Soares et al., 2016](https://doi.org/10.17105/spr45-4.379-399)) | Some | A dot for every part really read |
| Rewards felt *right away* predict who keeps going; later rewards do not ([Woolley & Fishbach, 2016](https://doi.org/10.1177/0146167216676480)) | Some | The dot fills the moment a part is done |
| Close, small goals built skill and interest in children who disliked the subject; far goals did nothing ([Bandura & Schunk, 1981](https://doi.org/10.1037/0022-3514.41.3.586)) | Some | Parts of about 250 words; you choose the goal |
| Goals about *doing a task* helped college students; goals about grades did not clearly help ([Clark et al., 2019](https://doi.org/10.1162/rest_a_00864)) | Some | The goal is an amount of reading, never a score |
| Slowly stretching the step taught faster than rewarding at random, with and without ADHD ([De Meyer et al., 2019](https://doi.org/10.1007/s10802-019-00572-z)) | Some | Parts grow by 50 words for each goal reached, up to 600 |
| Game elements work best in the first week (1.57) and fade over 20 weeks (0.30) ([Kim & Castelli, 2021](https://doi.org/10.3390/ijerph18073550)) | Some | Expect the same here |
| Having a choice raises motivation and effort, 41 studies ([Patall et al., 2008](https://doi.org/10.1037/0033-2909.134.2.270)) | Strong | Off until you turn it on; you pick the goal and the treat |
| Short memory questions during a lecture cut mind wandering and improved learning ([Szpunar et al., 2013](https://doi.org/10.1073/pnas.1221764110)) | Some | "Say it back", also a choice |

## 4. Can a face show that reading is hard?

Partly, and not well enough to trust alone.

- **There is no face that means "struggling."** The same movement means different things in different people and moments ([Barrett et al., 2019](https://doi.org/10.1177/1529100619832930)). *Strong.*
- **Confusion can be told from neutral by trained people looking at faces; boredom cannot** ([McDaniel et al., 2007](https://openalex.org/works?search=Facial%20Features%20for%20Affective%20State%20Detection%20in%20Learning%20Environments)). *Some.*
- **Computers do a little better than chance on new people.** Mind wandering from video: F1 .48 in the lab and .41 in class ([Bosch & D'Mello, 2019](https://doi.org/10.1109/taffc.2019.2908837)); trained in the lab and tested at home, .35 ([Bühler et al., 2024](https://doi.org/10.1007/s40593-024-00412-2)). *Strong that it is weak.*
- **A little data from the person helps a lot.** Sixty seconds of someone's own data raised engagement detection by .08 AUC ([Sümer et al., 2021](https://doi.org/10.1109/taffc.2021.3127692)). *Some.*
- **Blinks carry something.** People blink at punctuation and more at rare or surprising words ([Cornelis et al., 2025](https://doi.org/10.1038/s41598-025-04839-y), on GECO, the corpus this project started from). *Some.*
- **Public training sets don't fit.** [DAiSEE](https://doi.org/10.48550/arxiv.1609.01885) has confusion labels, but they are what other people saw in a video, not what the person felt, and nobody in it is reading a text.

So the training data that fits is the reader's own: their numbers, next to their own answer to "How was that part?". `recorder/struggle.py` collects it and only lets the face have a say once it beats the text and the taps on readings the model has never seen. In simulation that gate opened by mistake 0 to 5% of the time. With a clear link between face and difficulty it opened 60% of the time after 80 usable answers, and 93% after 160.

## 5. Following the eyes with a webcam

| Question | What was found | Strength | What the app does |
|---|---|---|---|
| How should the eyes be calibrated? | Following a moving target works, is less tiring, and shows by itself when someone was not looking ([Pfeuffer et al., 2013](https://doi.org/10.1145/2501988.2501998)). A better mapping made such calibrations over 30% more accurate ([Hassoumi et al., 2019](https://doi.org/10.1371/journal.pone.0213675)). Both used proper eye trackers | Some | A dot that glides along six lines, or four in the short version, at a speed the reader picks; lines that were not followed are shown again |
| How exact can a webcam be? | About 1.4° in a controlled lab, close to a lab eye tracker ([Kaduk et al., 2023](https://doi.org/10.3758/s13428-023-02237-8)). That is still more than one line of text | Some | Used to tell which part is being read. Single words come from taps |
| Can the lines of the text correct the up-and-down error? | Yes, for lab recordings, by lining the gaze up with the text ([Carr et al., 2021](https://doi.org/10.3758/s13428-021-01554-0)) | Some | Tried on one real webcam session: no better than chance. Not used |

## 6. Skipped parts, and minds that wander

| Question | What was found | Strength | What the app does |
|---|---|---|---|
| What sets a daydream off? | 88 people read a text and watched a film, 20 minutes each, and reported 949 moments of zoning out. Over 70% of the *memories* that came up were set off by something in the text or film, but only about 30% of the thoughts about plans or about oneself ([Faber & D'Mello, 2018](https://doi.org/10.1186/s41235-018-0129-0)) | Some | Asks which word it was, because a recording can't know |
| Do the eyes give it away? | Barely. 16 data sets: more words skipped (*d* = −0.24, 95% CI −0.40 to −0.07) and fewer looks at each word (*d* = 0.90, 0.30 to 1.50), from seven and four data sets. Blinks did not differ (*d* = 0.01, −0.21 to 0.23), although one well-known study of 15 students had found that they did ([Mézière et al., 2025](https://doi.org/10.3758/s13421-025-01797-8)) | Some | Doesn't use blinks. Looks for something coarser: do the eyes go line by line at all? |
| Does a thought go away if it is planned? | Unfinished goals kept coming up while people read something else. Making a specific plan for them stopped that ([Masicampo & Baumeister, 2011](https://doi.org/10.1037/a0024192)) | Some | "Park it here, and say when it gets its turn" |
| Does reading it all again help? | In two experiments minds wandered *more* the second time, and comprehension was no better ([Phillips et al., 2016](https://vivo.colorado.edu/display/pubid_151704)) | Some | Offers the skipped part, never the whole text again |
| Does a mark help to find the place again? | Readers found it in 1.2 to 1.3 seconds with a mark and 2.4 without ([EyeBookmark, 2015](https://hcil.snu.ac.kr/research/eyebookmark)). Nine readers | Weak | "Back to where you were" shows the sentence for five seconds |
| Which background is easy to read on? | Of ten colours peach, orange and yellow did best, for people with and without dyslexia, 341 in all ([Rello & Bigham, 2017](https://doi.org/10.1145/3132525.3132546)) | Some | The colour of a skipped part is a pale peach. It is there to be seen, not as a treatment |

No study was found that tests what this app does with a skipped part: colouring it. That is a design choice, and it has a switch.

## 7. What nobody has shown

No study here tested this app. Whether it helps someone *understand* more is still an open question, and the honest way to answer it is to have people read with and without it.
