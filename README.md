# Fish Health Tracker

**A camera-based health and wellness monitor for a home aquarium.** It finds and follows every fish,
works out what species each one is, and screens their behaviour for early warning signs of
illness: lethargy, hanging at the surface, and the whole tank slowing down.

Everything was built and trained on my own planted freshwater tank.

![Live tracking on my tank: each fish gets an ID, a species label and a trail](docs/media/tracker_demo.gif)

| | |
|---|---|
| **Recorded** | 4 h 26 min live (272,330 frames), plus two recorded clips |
| **Snapshots logged** | 183,650 zoomed-in crops of tracked animals |
| **Verifier** (fish / shrimp / snail / plant / background) | **96.8%** on 95 hand-labelled tank snapshots |
| **Species model** (5 tank species) | **74%** test, 69% validation, scored against the tracker's own labels (see [results](#results)) |
| **Health screen** | 298 fish judged on the live recording; 0 flagged |

---

## Why

Fish hide illness well. By the time spots or torn fins are visible, a disease has often spread
through the tank. Behaviour changes first: a sick fish swims less, rests on the bottom or hangs at
the surface, and a tank with bad water slows down as a whole. A camera can watch around the clock
in a way an owner can't. This project tests how far a home webcam and modest machine learning can
get towards that.

## How it works

```
 webcam / video
      │
      ▼
 fish_tracker.py ── motion + plant/shape filters ──► tracked fish, each with an ID and trail
      │                 species rules (colour, size, position)
      │ every few seconds: 224×224 zoomed snapshot of each fish
      ▼
 verifier.py ── CLIP features + logistic regression ──► fish / shrimp / snail / plant / background
      │
      ├──► build_species_dataset.py + Data.py ──► species dataset (time-split, 20× augmented)
      │          └──► train_species.py ──► models/species.pkl
      │          └──► review_species.py (hand-correct labels) ──► rebuild & retrain
      │
      └──► health_monitor.py ──► results/health_report.md (flags + whole-tank activity)
```

Full details, design reasons and evaluation are in **[docs/methods.md](docs/methods.md)**.

## How I used my tank to train it

My tank holds harlequin rasboras, black emperor tetras, black neon tetras, guppies and corydoras,
plus cherry shrimp and snails, among live plants under a bluish light. Internet photos alone
weren't good enough (see the [weekly log](docs/weekly_log.md)), so the tank itself became the
training data:

1. **Tuning the tracker to the tank.** The species rules were measured on my fish under my light.
   Rasboras read pink/magenta on camera rather than red. Emperor tetras are darker than the water
   behind them. Corydoras stay on the bottom.
2. **Recording.** Two clips, then a 4.5-hour live recording on the evening of Oct 8. Every few
   seconds the tracker saved a zoomed-in snapshot of each fish and logged its species guess,
   position and movement.
3. **Hand labelling.** I labelled ~250 tank snapshots as fish / shrimp / snail / plant / background:
   ~150 to train the verifier (counted 3×) and 95 kept apart purely for testing.
4. **Turning the recording into a species dataset.** For each tracked fish the tracker's guesses
   were combined into one label by majority vote, and only confident, real swimmers were kept.
   The data was split by time so the same fish never appears in both training and testing.
   Each training snapshot became 20 realistic variations (murky water, lighting, blur, crops).
5. **Using the tank's own behaviour as the health baseline.** "Normal" swimming speed is measured
   per species from my fish, and each fish is compared against its own species.

## Results

<img src="results/figures/dataset_by_species.svg" alt="Real snapshots per species in the dataset" width="720">

<img src="results/figures/species_test_recall.svg" alt="Share of each species identified correctly on held-out test snapshots" width="720">

**Species model:** 74% on the test set, 69% on validation (full report:
[results/species_training.txt](results/species_training.txt)). Corydoras (81%) and rasboras (78%)
are recognised best. Tetras (42%, only 33 test images) and guppies are hardest.

An honest note on what that number means: the test labels come from the tracker's rules, so the
score measures *agreement with the tracker*, not ground truth. Black neon vs guppy is decided by
size, and corydoras by position, so some "errors" are the tracker's. Scores also moved between 62%
and 74% across different leak-free splits of the same data. A hand-checked test set
(`src/review_species.py`) is the next step towards a real accuracy figure.

**Verifier:** 96.8% on 95 hand-labelled snapshots of my tank, against 53.7% for CLIP with no
training ([log](results/verifier_training.log)).

### Health screen

<img src="results/figures/swim_speed_by_species.svg" alt="Median swimming speed per species" width="720">

<img src="results/figures/tank_activity.svg" alt="Whole-tank activity across the 4.5-hour recording" width="720">

Over the 4.5-hour recording, 298 fish were tracked long enough to judge. **None were flagged**: the
slowest moved at 32% of its species' normal speed, just above the 25% lethargy line. Whole-tank
activity stayed between ~70% and ~120% of usual. Full report:
[results/health_report.md](results/health_report.md).

> **This is a screen, not a diagnosis.** No sick fish were seen while recording, so the warning
> rules have not been validated on real illness. Unit tests confirm that a synthetic sluggish fish
> and a synthetic surface-hanging fish *are* flagged, and healthy ones are not.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/fish_tracker.py                 # live webcam (q quit, d debug, p plant filter, b reset)
python src/fish_tracker.py tank.mp4 --save out.mp4 --headless

python src/fetch_pleco.py && python src/train_bottom.py   # pleco/corydoras model -> models/bottom.pkl
python src/health_monitor.py               # health screen -> results/health_report.md
python src/build_species_dataset.py        # species dataset -> data/species/  (~1 min)
python src/review_species.py               # hand-check species labels (keys 1-5, Enter, x, u, q)
python src/train_species.py                # -> models/species.pkl + results/species_training.txt
python src/make_figures.py                 # README charts
python -m unittest discover tests          # tests
```

The CLIP model weights (~600 MB) download automatically on first use. To retrain the verifier,
fetch its internet data first with `python src/fetch_inat.py` and `python src/fetch_wiki.py`.

Everything above is also available from one file, `src/fish_health_tracker.py`, which can run on its
own: copy it anywhere and it keeps its files in a `fish_health_tracker_files/` folder beside it. It
holds the verifier and pleco / corydoras models, though it still needs the Python libraries above.
Its parts are headed `FISH HEALTH TRACKER | PART nn`, and each command starts from an `fht_` function.
`python src/fish_health_tracker.py` runs the tracker, and `python src/fish_health_tracker.py help`
lists the parts and commands (`health`, `train-bottom`, ...).

## Repository layout

```
src/
  fish_health_tracker.py   the whole project in one file (everything below, as parts)
  fish_tracker.py          live tracker: detection, tracking, species rules, snapshots
  verifier.py              snapshot classifier (fish / shrimp / snail / plant / background)
  train_verifier.py        trains models/verifier.pkl
  Data.py                  20-variation image augmentation; labels screenshots
  build_species_dataset.py tracker log + screenshots -> leak-free species dataset
  review_species.py        GUI for hand-correcting species labels
  train_species.py         trains models/species.pkl
  fetch_pleco.py, train_bottom.py   pleco / corydoras / other fish / not a fish -> models/bottom.pkl
  health_monitor.py        behavioural health screen
  make_figures.py          README charts
  fetch_inat.py, fetch_wiki.py   download Creative Commons training data
  paths.py                 all file locations
models/                    verifier.pkl, species.pkl, bottom.pkl
data/                      tracker log, snapshots, labels (see data/README.md)
results/                   reports, metrics, figures
docs/                      methods.md, weekly_log.md, media/
tests/                     test_pipeline.py
```

## Resting fish and possible shrimp

**Possible shrimp.** Anything small gets three quick snapshots as soon as it's seen, each with an
extra tighter crop, including on the bottom. It takes two confident looks to be called a shrimp. The
tight crops go to `data/snapshots/shrimp_check/<verdict>/`, and the latest show along the bottom right
of the window. Zooming is digital, so it can't add detail the camera didn't capture.

**Resting fish.** Motion can't see a fish that isn't moving, so `StillTracker` follows these by how they look:

- A fish that slows to a stop is handed over from the motion layer, and counted once it has stayed
  put for 3 s and the model confirms it. If it moves off, the motion layer takes it back.
- A fish that never moved is found by shape (MSER, on brightness and on blue-yellow for grey corydoras),
  and believed only when snapshots from `models/bottom.pkl` agree. It shows as `pleco?` until it's seen moving.

Resting fish are logged to `data/snapshots/still_check/`, not `index.csv`, so the health screen ignores
them: a pleco is meant to sit still. Plecos aren't in its species list either.

**How far to trust it.** `models/bottom.pkl` has never seen a real pleco from this tank. On held-out
internet photos pasted into a picture of the empty tank it named 66% of plecos and 51% of corydoras
([metrics](results/bottom_metrics.json)). To improve it, sort snapshots into
`data/own/corrected/{pleco,corydoras,other_fish,not_fish}/` and rerun `src/train_bottom.py`.

## What I tried that didn't work

- **Motion rules alone** (before September): swaying plants really do move, so every rule that rejected a
  plant also lost some fish.
- **A YOLO detector trained on internet photos** (September, mAP50 0.57): not reliable enough on
  my tank, and it couldn't name species without species-labelled data.
- What worked better was combining the two: motion tracking to find candidates, and a classifier
  trained partly on my own tank to check them.

## Next steps

- Hand-check ~400 test fish and report true species accuracy.
- Record across full days to learn normal activity with lights on and off.
- Log water tests alongside recordings and see whether activity tracks water quality.
- Try a symptom classifier (e.g. white spot, fin rot) if a suitable labelled dataset exists.
- Feed the species model back into the live tracker.

## Acknowledgements

- Training photos: iNaturalist contributors (Creative Commons); videos: Wikimedia Commons. Per-file
  credits are in `data/*_attribution.csv`.
- Image features: [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B/32, LAION-2B weights.
- Libraries: OpenCV, PyTorch, scikit-learn, Pillow, NumPy.
- Parts of the code were written with the help of an AI coding assistant (Claude, by Anthropic).
