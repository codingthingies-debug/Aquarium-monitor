# Weekly log

Fish Health Tracker, 14 August – 16 December 2026.

> **How this log was made.** It's written up from the code itself: its comments, the settings that
> were tuned, and the problems they record. The order follows what the code shows was built on top
> of what; the week each piece landed in is approximate, except the last one, logged as it happened.

Each week: what was done, what went wrong, and what changed because of it. Numbers like
`MIN_AREA = 35` are the settings near the top of the matching file in `src/`.

---

## Week 1 · 14–20 Aug — first look through the webcam

- The goal from day one: catch a sick fish early from how it moves, not just watch the tank. Before
  anything about health, needed a tracker that can actually tell a fish from everything else in frame.
- Webcam read with OpenCV; first motion detection by subtracting a running average of the picture.
- It "worked" for a few seconds at a time: the water surface rippling, the filter outflow and the
  plants swaying all counted as fish.
- Learned it has to run from a terminal, not inside Jupyter: the window and the keys freeze there.

**Next:** a background model that copes with water that is never still.

## Week 2 · 21–27 Aug — a background that understands water, and a camera that behaves

- Swapped the running average for OpenCV's MOG2 background model (`BG_HISTORY = 300` frames,
  `BG_VAR_THRESHOLD = 40`). It copes with surface ripples far better.
- `CAP_PROP_FPS` can't be trusted — the webcam reports one rate while delivering another — so the
  real frame rate is measured during a warm-up (`CAMERA_WARMUP = 30` frames thrown away while
  auto-exposure settles) instead of taken at face value.
- Bumping the desk made the whole picture "move" at once. Measured: normally 2–3% of the frame
  moves; over 6% means the camera moved or the exposure changed (`SHAKE_FRACTION = 0.06`). Those
  frames are skipped while the background relearns quickly for `SHAKE_SETTLE = 15` frames.
- 1080p was too slow to keep up live: frames are shrunk to `PROCESS_WIDTH = 960` for processing, and
  the window only refreshes `DISPLAY_FPS = 15` times a second.

## Week 3 · 28 Aug – 3 Sep — the colour filter

- Measured the tank's own colours in HSV rather than guessing: plants sit at hue 33–92 under this
  light. Built a plant-colour mask from that (`PLANT_HUE_LO/HI`, `PLANT_MIN_SAT = 55`).
- Colour gate: a blob more than half plant-coloured is a leaf (`FISH_MAX_GREEN_FRAC = 0.50`).
- Bug: a dark tetra swimming in front of a leaf was thrown out, since its edges pick up the leaf's
  green. Fix: if enough of a blob is clearly darker than the background behind it, it's a dark fish
  regardless of colour (`FISH_MIN_DARK = 0.40`, using the same `TETRA_DARK_DELTA = 35` the species
  rule uses later).
- Hue-wrap bug: a fish with an orange fin and a blue body averaged to hue ~60 — "green". The
  mean-hue check now only applies to blobs that really have green in them to start with
  (`PLANT_HUE_MIN_GREEN = 0.25`).

## Week 4 · 4–10 Sep — the shape filter

- Fish are compact-ish, plants are stringy and ragged: measured solidity, extent, circularity and
  aspect ratio of each blob (`MIN_SOLIDITY = 0.50`, `MIN_EXTENT = 0.25`, `MIN_CIRCULARITY = 0.20`,
  `MAX_ASPECT = 5.0`).
- Debug overlay (key `d`) drawing *why* each blob was rejected, next to the motion mask.

## Week 5 · 11–17 Sep — plants that sway

- Chronic-motion map: a slowly built map of how often each pixel moves. A pixel that moves most of
  the time is a swaying plant or the filter's jet, not fish (`CHRONIC_ALPHA = 0.02`,
  `CHRONIC_CUTOFF = 0.45`).
- Plant zones: a track that wiggles a lot but goes nowhere, sitting on green, is a leaf. Its spot is
  ignored for a while (`ZONE_MAX_DRIFT = 12` px, `ZONE_MIN_PATH = 60` px, `ZONE_TTL = 400` frames).
  Key `p` turns the whole filter off, to compare.

## Week 6 · 18–24 Sep — following each fish

- Gave every fish an ID: predict where it should be from its speed, then pair the closest
  detections first (`MATCH_RADIUS = 60` px, growing while a fish is missing).
- A fish can vanish for `MAX_MISSED = 30` frames (behind a plant, or keeping still) and keep its ID.
- A blob only counts once it's been seen for `MIN_HITS = 4` frames, which removed most one-frame
  flickers from the count. Trails drawn behind each fish (`TRAIL_LEN = 60`).

## Week 7 · 25 Sep – 1 Oct — telling the fish apart

- Black emperor tetras: the body reads clearly darker than the water behind it
  (`TETRA_DARK_DELTA = 35`, `TETRA_MIN_DARK = 0.30`).
- Harlequin rasboras read pink/magenta on camera under this light, not red (hue wrapping from 122
  through 179 to 20). A second, lighting-proof test for the same thing: redder than the water
  behind it in Lab a* (`RASBORA_MIN_REDDER = 5.0`), which survives a white-balance shift the pink
  test alone wouldn't.
- Silvery fish (neither dark nor pink) are split by size: black neon tetra vs guppy, measured
  against the rasboras swimming *right now* — the "ruler" — rather than fixed pixels, so it still
  works if the camera moves (`RULER_DEFAULT = 29` px until enough rasboras are measured,
  `GUPPY_MIN_REL = 1.10`). A little pink/orange also says guppy — a tail (`GUPPY_TAIL_FRAC = 0.05`).
  Known weakness: a fish near the back glass looks smaller, so the two mix up there.
- Each fish's label is a vote over its last 30 frames (`SPECIES_VOTES`), so one blurry frame
  doesn't change it.

## Week 8 · 2–8 Oct — corydoras, and making the camera reliable

- Corydoras: anything whose track stays below a line near the bottom (`BOTTOM_LINE = 0.80` of the
  height; click the window to move it). Bottom blobs need `CORY_MIN_HITS = 15` frames and
  `CORY_MIN_TRAVEL = 10` px of real travel, so a flickering rock or leaf never becomes "corydoras".
- Unplugging the camera or the laptop sleeping used to end the run outright: it now retries
  (`CAMERA_RETRY_READS = 20` failed reads before reopening the camera) and gives up after
  `CAMERA_GIVE_UP = 60` seconds.
- `--save` writes the annotated video; live, frames are repeated or skipped so it plays back in
  real time. Ctrl-C now finishes the run properly so the video and stats are still written out.

## Week 9 · 9–15 Oct — snails

- Snails crawl too slowly for the fish background (which forgets in ~10 s): they melt into it.
- A second, much slower background model that remembers ~100 s, run every 5th frame
  (`SLOW_BG_HISTORY = 3000` frames, `SLOW_EVERY = 5`).
- Snails must be roundish (`SNAIL_MAX_ASPECT = 2.0`), stand out in colour from the water
  (`SNAIL_MIN_CONTRAST = 16`), be seen for `SNAIL_MIN_SECONDS = 10` s and move slower than
  `SNAIL_MAX_SPEED = 6` px/s — anything faster was a fish that paused.
- Ghost check: when something that sat still leaves, the old (slow) background still shows it. A
  real object has its edges in the frame *now*; a ghost only in the background (compared via Canny
  edges). A snail that stops is followed afterwards by matching its last snapshot.

## Week 10 · 16–22 Oct — snapshots, a verifier, and shrimp-or-fish

- Every tracked thing gets a zoomed-in 224×224 snapshot every few seconds
  (`RECHECK_SECONDS = 5`), saved by verdict with an `index.csv`. A verifier model (once trained)
  classifies each one in a background thread (a `queue.Queue`), so tracking never waits on it.
- A live camera writes about 15 GB of snapshots a day: saving stops below `SNAPSHOT_MIN_FREE_GB = 2`
  of free disk, though the model keeps running either way.
- Tried letting "plant"/"background" verdicts hide a tracked thing outright. On test recordings it
  hid more blurry real fish than glare, so it's off (`VERIFY_CAN_HIDE = False`) until retraining
  with corrections scores better; hiding something now needs a much surer model
  (`REJECT_MIN_CONF = 0.85`) on at least `REJECT_MIN_VOTES = 2` separate snapshots.
- A cherry shrimp is the size of a young black neon and grazes in the same spots — no colour or
  size rule can split them. Anything small is snapshotted the moment it's confirmed: a quick burst
  (`SUSPECT_BURST = 3`, `SUSPECT_BURST_GAP = 0.25` s) plus a tighter zoomed crop, and the model —
  not a rule — decides. Shrimp needs `SHRIMP_MIN_VOTES = 2` sure looks beating fish by
  `SHRIMP_MARGIN = 1.25`×; one sure look is often a leaf or a rock.
- Crash fix: looping over a fish's verdicts while the model thread was appending to them raised
  `RuntimeError`. They're now copied via `tuple()` in one atomic step first.

## Week 11 · 23–29 Oct — fish that stop, and fish that never moved

- Plecos and corydoras sit for minutes, and motion can't see them. A fish that slows to a stop
  (`STILL_ADOPT_SPEED = 1.5` px/frame) is handed to a layer that follows it by how it *looks*
  (template matching) instead of how it moves, once it's rested `STILL_MIN_REST = 3` s — since
  everything pauses for a moment.
- Separately: a pleco that was already still when the tracker started was never found at all. The
  tank is now searched every `STILL_SCAN_EVERY = 15` frames for compact shapes that stand out from
  their surroundings — using MSER (`STILL_MSER_DELTA = 5`) rather than a brightness threshold,
  since this tank's uneven light and bright back wall flood a plain threshold. Grey corydoras on
  bluish water barely differ in brightness but stand out once the Lab b* (blue–yellow) channel is
  stretched (`STILL_COLOR_GAIN = 4`).
- A still candidate is only believed once the pleco/corydoras model (not built until Week 17) agrees
  on at least `KIND_MIN_VOTES = 2` snapshots, beating the runner-up by `KIND_MARGIN = 1.25`×.

## Week 12 · 30 Oct – 5 Nov — a labelling tool, and borrowing photos from iNaturalist

- `label`: pick a few of your own screenshots, type which species is in each, and it's turned into
  20 filtered/cropped variations (mirror, two rotations, bright/dark, high/low contrast, saturated/
  faded, grayscale, blur, sharpen, noise, blue-water tint, green-water tint, four crops) saved under
  `data/screenshots/fish_dataset/` with a `labels.csv` — a small, hand-made seed dataset.
- `fetch-inat`: Creative Commons iNaturalist photos per species (research-grade by default), with
  full attribution — licence, photographer credit, the original observation link — written to its
  own CSV so nothing used later is uncredited.
- `fetch-pleco`: a second, separate downloader, just for the pleco / corydoras / other-fish split
  `train-bottom` needs later. Kept apart from `fetch-inat` so running one never overwrites the
  other's attribution file.

## Week 13 · 6–12 Nov — borrowing video from Wikimedia Commons

- `fetch-wiki`: a short list of freely licensed freshwater aquarium clips (guppies, shrimp, other
  community tank footage), downloaded with attribution (licence, artist, source page).
- Commons rate-limits hard: added a retry with backoff on a 429 (wait 0, 30, 60, 120, then 240 s)
  rather than giving up on the first one.
- `moving_crops()`: a throwaway MOG2 background model per clip, the same trick as the live
  tracker's, harvests crops of whatever moves in it — turning someone else's footage into training
  crops without hand-labelling it frame by frame.

## Week 14 · 13–19 Nov — a species dataset that doesn't leak

- `build-species`: turns the tracker's own snapshot log plus the labelled screenshots into a
  train/val/test species dataset.
- The tracker's own labels are rules, not ground truth, so only the trustworthy ones are kept: one
  label per *track* (not per snapshot), by majority vote, kept only if at least `--min-agree`
  (80%) of its snapshots agree; only tracks that actually swam (minimum hits and travel); no
  snapshot the verifier called background, plant, shrimp or snail.
- Splitting happens *before* augmenting, by time block (`--block-frames = 3600`), so the same fish
  — or a mirrored copy of the same picture — never ends up in both train and test. Only train gets
  the 20 augmented variations; val and test stay as plain originals, so a score means something.
- Byte-identical snapshots deduplicated by MD5; capped at 1,000 source images per species
  (`--per-species`) so one unusually active fish can't dominate the dataset.

## Week 15 · 20–26 Nov — hand-correcting the tracker's guesses

- `review`: a small tkinter window, one tracked fish at a time, its snapshots next to the label the
  tracker gave it. Confirm it, pick another species, mark it "not a fish", skip it, or undo.
- Test-set fish are shown first, then val, then train — a hand-checked test set is what makes every
  accuracy number afterwards mean something, rather than just measuring how well a model learned
  to copy the tracker's own rules.
- Every answer is saved immediately (`species_corrections.csv`, written via a temp file + atomic
  `os.replace`, so closing the window mid-save never leaves a half-written file) and overrides the
  tracker's label for that fish from then on.

## Week 16 · 27 Nov – 3 Dec — teaching a model to tell fish from everything else

- `train-verifier`: CLIP (ViT-B/32) turns each crop into an embedding; a logistic regression on top
  learns fish / shrimp / snail / plant / background from iNaturalist photos, Wikimedia crops, and
  your own tank's snapshots.
- Checked a zero-shot CLIP baseline (plain text prompts, no training at all) against the trained
  model on the tank's hand-labelled test snapshots, to make sure training was actually earning its
  keep over just guessing from a text description.
- The score that matters is on your own tank's hand-labelled snapshots, held out and never trained
  on — not the held-out internet photos, which look nothing like a blurry zoomed crop of your own
  water.

## Week 17 · 4–10 Dec — a species model, a pleco/corydoras model, and the README's charts

- `train-species`: the same CLIP-embedding recipe, trained on `build-species`'s train split.
  Fish checked in `review` count 3× in training (`CHECKED_WEIGHT`) and get their own, more honest
  accuracy number, kept separate from the score that only measures agreement with the tracker's
  own (sometimes wrong) labels.
- `train-bottom`: pleco / corydoras / other-fish / not-a-fish, for the still-fish layer. There's no
  real snapshot of an actual pleco in this tank yet, so held-out iNaturalist photos are pasted into
  a picture of the tank's own empty background, at a believable size, feathered at the edges, and
  cropped like a real snapshot (`in_the_tank()`) — the nearest thing to the real thing until there's
  real data to train on.
- `figures`: hand-rolled SVG bar and line charts (no plotting library, so they render anywhere) for
  the README — dataset size per species, the species model's test recall, swim speed per species,
  and whole-tank activity over time — styled to work in both light and dark mode.

## Week 18 · 11–14 Dec — the health screen

- `health`: reads back what `track` already logged and flags three things, each against a species'
  *own* normal in this tank, not a fixed number: **lethargic** (moving far less than others of its
  species), **hanging at top** (near the surface and barely moving — often low oxygen or gill
  trouble), and **low tank activity** (a 10-minute stretch where the whole tank moves much less
  than usual — water quality, temperature, or simply the lights going off).
- Said plainly in the report itself: this is a *screen*, not a diagnosis. It hasn't been validated
  on fish known to be sick, and ordinary tracker mistakes (an ID swap, a plant counted as a fish)
  produce flags too.
- Speed is measured in body lengths per second between consecutive snapshots, so a fish near the
  glass and one out in open water compare fairly.

## Week 19 · 15–16 Dec — a bug, and splitting the file

- **Bug found:** the health screen only ever excluded plecos from being judged, not corydoras. A
  perfectly healthy corydoras resting or grazing slowly along the bottom — completely normal for
  it — could get flagged "lethargic" against its own species' baseline.
- **Fix:** one exclusion set, `HEALTH_EXCLUDE = {"corydoras", "pleco"}`, checked both where tracks
  are filtered into the judged set *and* in the table of per-species normal speeds — so neither
  species is ever judged, and neither is ever used to set anyone else's baseline either.
- Tested against a synthetic log: three ordinary tetras, one genuinely lethargic tetra, and three
  corydoras (one of them completely motionless). Result: the lethargic tetra was flagged, none of
  the three corydoras were — including the one that never moved at all.
- Split the single ~4,000-line file into one file per part (`paths`, `tracker`, `verifier`,
  `labelling`, `species_dataset`, `health`, `review`, `train_verifier`, `train_species`,
  `train_bottom`, `figures`, `fetch_inat`, `fetch_pleco`, `fetch_wiki`, `embedded_models`, plus a
  shared `lazy.py` and the `fish_health_tracker.py` entry point), inside `src/` — the layout the
  path logic already expected. An automated pass worked out exactly which names each file needed
  from which other file; `pyflakes` came back clean on all seventeen; and the same synthetic log
  produced a byte-for-byte identical `health_report.md`, `health_tracks.csv` and
  `health_windows.csv` before and after the split.
- `README.md` and this log written up.
