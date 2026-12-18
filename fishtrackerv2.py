"""
Fish Health Tracker: the whole project in one file, which runs by itself. Copy it anywhere.

    python fish_health_tracker.py                     # live webcam (same as "track")
    python fish_health_tracker.py tank.mov --save out.mp4 --headless
    python fish_health_tracker.py <command> [options]

    pip install numpy opencv-python pillow scikit-learn requests torch torchvision open_clip_torch

The file is split into parts, each headed "FISH HEALTH TRACKER | PART nn"; search for that to jump
to one. Each part with a command starts from its fht_ function and can run on its own:

    part  command         function            what it does
    01                                        where files live
    02    track           fht_track           live tracker: detection, tracking, species rules, snapshots
    03                                        snapshot verifier, used by track
    04    label           fht_label           turn screenshots into 20 labelled variations
    05    build-species   fht_build_species   tracker log + screenshots -> leak-free species dataset
    06    health          fht_health          behavioural health screen -> results/health_report.md
    07    review          fht_review          GUI for hand-correcting species labels
    08    train-verifier  fht_train_verifier  fish / shrimp / snail / plant / background -> models/verifier.pkl
    09    train-species   fht_train_species   species classifier -> models/species.pkl
    10    train-bottom    fht_train_bottom    pleco / corydoras / other fish / not a fish -> models/bottom.pkl
    11    figures         fht_figures         README charts
    12    fetch-inat      fht_fetch_inat      download Creative Commons iNaturalist photos (args: photos per taxon, taxa)
    13    fetch-pleco     fht_fetch_pleco     download photos for train-bottom (arg: photos per taxon)
    14    fetch-wiki      fht_fetch_wiki      download freely licensed Wikimedia videos
    15                                        the verifier and pleco / corydoras models, stored in this file
    16                                        picks the part to run

Kept in the project's src/ folder it uses the project's data/, models/ and results/. Anywhere else it
makes a fish_health_tracker_files/ folder beside itself. The other commands work on what the tracker
records, or on downloads, so a fresh copy has to run those first. The verifier also downloads the CLIP
weights (~600 MB) the first time it runs, and tracks without them until then.
"""

import argparse
import base64
import csv
import glob
import hashlib
import importlib
import json
import math
import os
import pickle
import random
import re
import shutil
import signal
import statistics
import sys
import time
import zlib
from array import array
from collections import Counter, defaultdict, deque
from html import escape

class _Lazy:
    """Imports on first use, so the live tracker doesn't load the training and window libraries."""

    def __init__(self, module, name=None):
        self._module, self._name = module, name

    def _get(self):
        found = importlib.import_module(self._module)
        return getattr(found, self._name) if self._name else found

    def __getattr__(self, attr):
        return getattr(self._get(), attr)

    def __call__(self, *args, **kwargs):
        return self._get()(*args, **kwargs)


cv2 = _Lazy("cv2")
np = _Lazy("numpy")
requests = _Lazy("requests")
tk = _Lazy("tkinter")
filedialog = _Lazy("tkinter.filedialog")
simpledialog = _Lazy("tkinter.simpledialog")
Image = _Lazy("PIL.Image")
ImageEnhance = _Lazy("PIL.ImageEnhance")
ImageFilter = _Lazy("PIL.ImageFilter")
ImageOps = _Lazy("PIL.ImageOps")
ImageTk = _Lazy("PIL.ImageTk")
LogisticRegression = _Lazy("sklearn.linear_model", "LogisticRegression")
accuracy_score = _Lazy("sklearn.metrics", "accuracy_score")
classification_report = _Lazy("sklearn.metrics", "classification_report")
confusion_matrix = _Lazy("sklearn.metrics", "confusion_matrix")


# ==========================================================================================
# FISH HEALTH TRACKER | PART 01 of 16 | PATHS
# ==========================================================================================
# Where everything lives. Inside the project (in src/) that's the project's own folders. Anywhere else this
# file keeps its things in a folder beside itself, so it can run alone.

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC) if os.path.basename(SRC) == "src" else os.path.join(SRC, "fish_health_tracker_files")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")

SNAPSHOTS = os.path.join(DATA, "snapshots")                   # the tracker writes here
SCREENSHOTS = os.path.join(DATA, "screenshots", "fish_dataset")  # the label command writes here
SPECIES_DATA = os.path.join(DATA, "species")                  # build-species writes here
CORRECTIONS = os.path.join(DATA, "species_corrections.csv")   # review writes here


# ==========================================================================================
# FISH HEALTH TRACKER | PART 02 of 16 | LIVE TRACKER (track)
# ==========================================================================================
# Fish tracker - run from a terminal (or VS Code's terminal), NOT inside Jupyter:
#
#     python fish_health_tracker.py track                 # live webcam (camera 0)
#     python fish_health_tracker.py track 1               # a different camera
#     python fish_health_tracker.py track tank.mov        # a recorded video
#     python fish_health_tracker.py track tank.mov --save out.mp4 --headless
#
# Besides swimming fish it follows snails, resting plecos and corydoras (see STILL FISH below), and
# takes zoomed-in looks at anything that might be a shrimp (data/snapshots/shrimp_check/).
#
# Keys: q quit | d debug overlay | p plant filter | b reset background
# Mouse: click the tank to move the corydoras bottom line there

# ==========================
# SETTINGS  (tune these)
# All pixel sizes are at PROCESS_WIDTH, not the camera's full resolution.
# ==========================

MAX_FISH = 80                # max detections per frame (IDs themselves are unlimited)

# --- camera ---
CAMERA_WARMUP      = 30      # frames to throw away while auto-exposure settles
PROCESS_WIDTH      = 960     # frames are shrunk to this width (1080p is too slow for live)
DISPLAY_MAX_WIDTH  = 1600    # shrink the side-by-side window to fit the screen
DISPLAY_FPS        = 15      # live window refresh: each one costs ~15 ms waiting on the screen,
                             # which is time the tracker needs to keep up with the camera
CAMERA_RETRY_READS = 20      # failed reads in a row (~1 s) before reopening the camera
CAMERA_GIVE_UP     = 60      # seconds to keep trying to get a lost camera back

# --- motion / background (MOG2 copes with surface ripples far better than a plain average) ---
BG_HISTORY         = 300     # frames of history the background model remembers
BG_VAR_THRESHOLD   = 40      # motion sensitivity: lower = more sensitive, more ripple noise
SHAKE_FRACTION     = 0.06    # if >6% of the frame "moves" at once (normal is 2-3%), the camera moved / exposure changed
SHAKE_SETTLE       = 15      # keep ignoring motion this many frames after a bump while the background relearns
SHAKE_LEARN_RATE   = 0.2     # relearn the background fast while that's happening
WARMUP_FRAMES      = 60      # frames before plant suppression kicks in

# --- size gate ---
MIN_AREA           = 35
MAX_AREA           = 2500
MIN_W              = 5
MIN_H              = 3

# --- COLOR: what counts as "plant" ---
PLANT_HUE_LO       = 33      # OpenCV hue (0-179). 33-92 ~ green -> teal (your water is ~105-115)
PLANT_HUE_HI       = 92
PLANT_MIN_SAT      = 55      # below this it's washed out / not foliage
PLANT_MIN_VAL      = 25

# --- COLOR: what a fish is allowed to be ---
FISH_MAX_GREEN_FRAC= 0.50    # reject blob if >50% of its pixels are plant-colored
FISH_MIN_DARK      = 0.40    # ... unless this much of it is darker than the background: a dark fish
                             # swimming in front of a leaf picks up the leaf's green at its edges
PLANT_HUE_MIN_GREEN= 0.25    # mean-hue check only applies to blobs with at least this much real green.
                             # Hue wraps, so orange fin (~10) + blue body (~110) averages to "green" (~60).

# --- SHAPE: fish are compact-ish blobs, plants are stringy/ragged ---
MIN_SOLIDITY       = 0.50    # area / convex-hull area
MIN_EXTENT         = 0.25    # area / bounding-box area
MIN_CIRCULARITY    = 0.20    # 4*pi*A / P^2  (leaves & strands score very low)
MAX_ASPECT         = 5.00    # longer than this = leaf / stem / reflection streak

# --- PLANT SUPPRESSION: things that wiggle but never travel ---
CHRONIC_ALPHA      = 0.02    # how fast the "always moving here" map builds
CHRONIC_CUTOFF     = 0.45    # pixel moves this often -> it's a swaying plant
ZONE_MIN_TRACK_LEN = 30      # frames of history before judging a track
ZONE_MAX_DRIFT     = 12      # net displacement (px) under this = anchored = plant
ZONE_MIN_PATH      = 60      # but it must have wiggled a lot to qualify
ZONE_MIN_GREEN     = 0.25    # and actually sit on plants (hovering fish in open water don't count)
ZONE_RADIUS        = 22
ZONE_TTL           = 400     # frames a plant zone stays alive

# --- tracking ---
MATCH_RADIUS       = 60      # how far (px) a fish can move between frames (grows while it's lost)
TRAIL_LEN          = 60
MAX_MISSED         = 30      # frames a fish can vanish (behind a plant, still) and keep its ID
MIN_HITS           = 4       # frames a blob must be seen before it counts as a fish

# --- SPECIES (measured on your tank under its bluish light) ---
# Black emperor tetra: body clearly darker than the water behind it.
# Red (harlequin) rasbora: reads pink/magenta on camera (hue ~125-175), not red.
# Corydoras: anything whose track stays below the bottom line (click the window to move it).
# Silvery fish (neither dark nor pink) are split by SIZE: black neon tetra vs guppy.
#   Size is measured against the rasboras swimming right now, so it still works if the camera moves.
#   On your tank the two overlap a lot (a fish near the back glass looks smaller), so expect some mix-ups.
TETRA_DARK_DELTA   = 35      # pixel counts as "dark" if this much darker than the background there
TETRA_MIN_DARK     = 0.30    # fraction of dark pixels to call it a tetra
RASBORA_HUE_LO     = 122     # pink/magenta ... wraps through 179 ...
RASBORA_HUE_HI     = 20      # ... to orange-red
RASBORA_MIN_SAT    = 25
RASBORA_MIN_VAL    = 90
RASBORA_MIN_PINK   = 0.25    # fraction of pink pixels to call it a rasbora
RASBORA_MIN_REDDER = 5.0     # ... or this much redder (Lab a*) than the water behind it.
                             # Survives room light / white-balance changes that wash the pink out.
GUPPY_MIN_REL      = 1.10    # silvery fish at least 1.1x a rasbora's length -> guppy, else black neon
GUPPY_TAIL_FRAC    = 0.05    # a little pink/orange (a guppy tail) also says guppy
TINY_REL           = 0.55    # silvery blobs under 0.55x a rasbora are ripple/reflection bits -> "fish"
RULER_DEFAULT      = 29      # rasbora body length (px) until enough rasboras have been measured
BOTTOM_LINE        = 0.80    # fraction of frame height; below this = corydoras
SPECIES_VOTES      = 30      # recent frames each fish's label is voted over
CORY_MIN_HITS      = 15      # bottom blobs must be seen this long (rocks/leaves flicker, corys persist)
CORY_MIN_TRAVEL    = 10      # and must have actually moved this many px

# --- SLOW MOVERS (snails): a second, much slower background model ---
# The fish background forgets in ~10 s, so a crawling snail melts into it. This one remembers
# ~100 s: anything that arrived in the last minute or two stands out, however slowly it came.
SLOW_BG_HISTORY    = 3000    # frames (~100 s at 30 fps)
SLOW_VAR_THRESHOLD = 40
SLOW_EVERY         = 5       # run the slow layer every Nth frame (snails don't need 30 fps)
SLOW_WARMUP        = 150     # frames before the slow layer reports anything
SNAIL_MIN_AREA     = 25
SNAIL_MAX_AREA     = 1500
SNAIL_MAX_ASPECT   = 2.0     # snails are roundish; fish seen side-on are ~2.2+
SNAIL_MIN_SOLIDITY = 0.70
SNAIL_MAX_GREEN    = 0.50    # not a leaf that settled somewhere new
SNAIL_MATCH        = 20      # px a snail can move between slow steps
SNAIL_MAX_FAST     = 0.70    # at most this much of it may look "moving" to the fast fish layer
SNAIL_MAX_CHRONIC  = 0.20    # stay out of spots that flicker all the time (ripples, swaying leaves)
SNAIL_MIN_CONTRAST = 16      # colour difference: a shell stands out from the water around it; empty glass doesn't
SNAIL_MIN_HIT_RATE = 0.50    # found in at least half the slow steps while being confirmed
SNAIL_MIN_SECONDS  = 10      # must be seen this long before it counts ...
SNAIL_MAX_SPEED    = 6       # ... and move slower than this (px/s); faster = it was a fish
SNAIL_MAX_MISSED   = 15      # seconds a snail can be hidden (fish in front) before it's dropped
SNAIL_TEMPLATE     = 0.70    # still-snail check: how closely it must match its last snapshot
SNAIL_SEARCH       = 12      # px around its last spot to look for it

# --- SNAPSHOT CHECK: zoomed-in crops classified fish / shrimp / snail / plant / background ---
# Model: PART 03 + models/verifier.pkl (built by the train-verifier command).
SNAPSHOT_DIR       = SNAPSHOTS
RECHECK_SECONDS    = 5       # re-snapshot each tracked thing this often
SNAPSHOT_MIN_FREE_GB = 2     # stop saving snapshots below this much free disk (the model still runs)
VERIFY_VOTES       = 5       # verdicts kept per thing; the confident majority wins
VERIFY_MIN_CONF    = 0.60    # ignore verdicts the model isn't sure about
VERIFY_CAN_HIDE    = False   # let plant/background verdicts hide a tracked thing. OFF for now: tested on
                             # your recordings it hid more blurry real fish than glare. Turn on once
                             # retraining with your corrections (see README.md) scores well.
REJECT_MIN_CONF    = 0.85    # hiding a tracked thing as plant/background needs a much surer model ...
REJECT_MIN_VOTES   = 2       # ... on at least this many separate snapshots. Fish in front of the
                             # heater/tubes can look like "equipment"; losing a real fish is worse
                             # than keeping a bit of glare.

# --- SMALL THINGS: shrimp or fish? ---
# A cherry shrimp is the size of a young black neon and grazes in the same places, so no colour
# or size rule can separate them - and small blobs are exactly where the rules go wrong anyway.
# So anything small is zoomed in on immediately and handed to the snapshot model, which decides
# from the crop itself. Snapshots stay the same shape the model was trained on (SNAP_PAD /
# SNAP_MIN); "zoomed in" comes from cropping tight around the blob in the FULL-resolution frame.
SMALL_REL          = 0.85    # body length under this x a rasbora counts as small
SMALL_MAX_AREA     = 400     # ... or any blob under this area (px^2), whatever the ruler says
SMALL_RECHECK      = 1.0     # seconds between snapshots of a small thing (vs RECHECK_SECONDS)
SMALL_VOTES        = 9       # verdicts kept for small things: one blurry crop shouldn't decide
SHRIMP_MARGIN      = 1.25    # shrimp when its summed confidence beats fish's by this much
SHRIMP_MIN_VOTES   = 2       # ... on at least this many snapshots: one sure look is often a leaf or a rock
SUSPECT_BURST      = 3       # a possible shrimp gets this many quick snapshots as soon as it's seen ...
SUSPECT_BURST_GAP  = 0.25    # ... this many seconds apart, before settling down to SMALL_RECHECK
ZOOM_PAD           = 0.2     # the extra tight crop of a possible shrimp, as well as the normal one
ZOOM_MIN           = 32      # px in the full-resolution frame. Can't add detail the camera didn't capture.
ZOOM_TILES         = 4       # latest zoomed-in looks shown on screen
ZOOM_TILE_SIZE     = 96

# --- STILL FISH: plecos and corydoras that sit for minutes, which motion can't see ---
# A fish that stops is followed by how it looks instead (handed over from the fish layer). One that
# never moved is found by standing out from its surroundings, and only believed once the snapshots
# say it's a pleco or a corydoras (models/bottom.pkl, built by train-bottom).
STILL_ADOPT_AFTER  = 15      # frames a fish has gone undetected before checking if it just stopped
STILL_ADOPT_HITS   = 15      # only fish seen this many frames ...
STILL_ADOPT_ROAM   = 15      # ... that have roamed this far (px): swaying leaves don't
STILL_ADOPT_SPEED  = 1.5     # px/frame when last seen: a fish that slowed to a stop, not one that shot behind a plant
STILL_ADOPT_WINDOW = 30      # detections that speed is measured over
STILL_MIN_REST     = 3       # seconds it must stay put before it's counted: everything pauses for a moment
STILL_EARLY_LOST   = 0.5     # seconds it may go missing before then
STILL_FIRST_LOOKS  = 2       # snapshots taken quickly at first, so the model can confirm it ...
STILL_FIRST_GAP    = 1.5     # ... this many seconds apart
STILL_ADOPT_DIFF   = 10      # brightness difference from the background: is something still there?
STILL_MAX_GREEN    = 0.50    # not a leaf
STILL_EVERY        = 3       # look for each resting fish every Nth frame
STILL_TEMPLATE     = 0.65    # how closely it must match its last snapshot
STILL_SEARCH       = 12      # px around its last spot to look for it
STILL_MIN_CONTRAST = 10      # colour difference from its surroundings. Lower than a snail's: corys are grey
STILL_MAX_HIDDEN   = 15      # seconds it may be hidden (a fish in front) before it's dropped
STILL_SHOWN_GAP    = 5       # frames since last found before it stops being drawn
STILL_RECHECK      = 20      # seconds between snapshots of a resting fish (they all look the same)
STILL_MOVED        = 3       # px it must shift before a found-while-still fish loses its "?"
STILL_SCAN_EVERY   = 15      # frames between searches for fish that never moved
STILL_SCAN_CONTRAST= 14      # colour difference from its surroundings. Half your corys measure 32, the faintest 10% 14
STILL_MSER_DELTA   = 5       # MSER finds shapes that keep their outline as brightness changes, so the
STILL_MSER_VARIATION = 1.0   # tank's uneven light and the bright wall don't flood it the way a threshold does
STILL_COLOR_GAIN   = 4       # how far Lab b* is stretched before searching it for grey fish
STILL_MIN_AREA     = 100
STILL_MAX_AREA     = 2500
STILL_MAX_ASPECT   = 4.0     # corys side-on and plecos are longer than the snail layer allows
STILL_MIN_SOLIDITY = 0.50
STILL_MATCH        = 8       # px a candidate may shift between searches and still be the same thing
STILL_CONFIRM      = 4       # searches a candidate must survive before it's worth a snapshot
STILL_MAX_LOST     = 3       # searches it may be missing from before it's dropped
STILL_MAX_CANDIDATES = 12    # snapshots aren't free
STILL_CHECK_EVERY  = 5       # seconds between snapshots of a candidate
STILL_BLOCK        = 300     # seconds to ignore a spot the snapshots say is not a fish
TANK_PAD           = 30      # px around where fish have swum: nothing above the water is a fish
KIND_MIN_CONF      = 0.60    # ignore pleco/corydoras/other verdicts the model isn't sure about
KIND_MIN_VOTES     = 2       # snapshots that must agree
KIND_MARGIN        = 1.25    # summed confidence over the runner-up

SPECIES_COLORS = {
    "shrimp":    (120, 120, 255),    # salmon
    "snail":     (80, 200, 120),     # green
    "tetra":     (255, 200, 60),     # BGR: light blue
    "rasbora":   (180, 90, 255),     # pink
    "corydoras": (60, 220, 255),     # yellow
    "pleco":     (200, 90, 150),     # purple
    "black neon": (255, 255, 255),   # white
    "guppy":     (40, 150, 255),     # orange
    "fish":      (200, 200, 200),    # grey: didn't match any rule
}


# ==========================
# HELPERS
# ==========================

def shape_ok(contour, area, w, h):
    """Return (passed, metrics). Rejects stringy / ragged plant contours."""

    hull      = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity  = area / hull_area if hull_area > 0 else 0.0

    perimeter   = cv2.arcLength(contour, True)
    circularity = (4.0 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    extent = area / float(w * h) if w * h > 0 else 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)

    if min(rw, rh) < 1e-3:
        return False, (solidity, circularity, extent, 99.0)

    aspect = max(rw, rh) / min(rw, rh)

    passed = (
        solidity    >= MIN_SOLIDITY
        and extent      >= MIN_EXTENT
        and circularity >= MIN_CIRCULARITY
        and aspect      <= MAX_ASPECT
    )

    return passed, (solidity, circularity, extent, aspect)


def color_ok(contour, hsv, plant_mask, x, y, w, h, bg_val=None):
    """Return (passed, green_fraction). Rejects plant-colored blobs."""

    roi_hsv   = hsv[y:y + h, x:x + w]
    roi_plant = plant_mask[y:y + h, x:x + w]

    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, -1)

    total = cv2.countNonZero(blob)

    if total == 0:
        return False, 1.0

    green_frac = cv2.countNonZero(cv2.bitwise_and(roi_plant, blob)) / float(total)

    if bg_val is not None:
        inside = blob > 0
        val = roi_hsv[:, :, 2][inside].astype(np.int16)
        behind = bg_val[y:y + h, x:x + w][inside].astype(np.int16)

        if np.mean(val < behind - TETRA_DARK_DELTA) >= FISH_MIN_DARK:
            return True, green_frac

    if green_frac > FISH_MAX_GREEN_FRAC:
        return False, green_frac

    # mean hue sitting squarely in foliage green with real saturation
    mean_h, mean_s, _, _ = cv2.mean(roi_hsv, mask=blob)

    if green_frac >= PLANT_HUE_MIN_GREEN and PLANT_HUE_LO <= mean_h <= PLANT_HUE_HI and mean_s >= PLANT_MIN_SAT:
        return False, green_frac

    return True, green_frac


def classify(contour, hsv, bg_val, lab_a=None, bg_a=None):
    """Per-frame species guess from the pixels inside the fish's contour."""

    x, y, w, h = cv2.boundingRect(contour)

    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, -1)
    inside = blob > 0

    if not inside.any():
        return "fish"

    hue = hsv[y:y + h, x:x + w, 0][inside]
    sat = hsv[y:y + h, x:x + w, 1][inside]
    val = hsv[y:y + h, x:x + w, 2][inside].astype(np.int16)

    if bg_val is not None:
        behind = bg_val[y:y + h, x:x + w][inside].astype(np.int16)
        dark_frac = np.mean(val < behind - TETRA_DARK_DELTA)

        if dark_frac >= TETRA_MIN_DARK:
            return "tetra"

    pink = ((hue >= RASBORA_HUE_LO) | (hue <= RASBORA_HUE_HI)) \
        & (sat >= RASBORA_MIN_SAT) & (val >= RASBORA_MIN_VAL)

    if np.mean(pink) >= RASBORA_MIN_PINK:
        return "rasbora"

    if lab_a is not None and bg_a is not None:
        redder = lab_a[y:y + h, x:x + w][inside].astype(np.int16) - bg_a[y:y + h, x:x + w][inside]
        if np.mean(redder) >= RASBORA_MIN_REDDER:
            return "rasbora"

    return "guppy tail" if np.mean(pink) >= GUPPY_TAIL_FRAC else "silver"


def species_of(fish_id, votes, tracks, bottom_y, lengths, ruler, use_bottom=True):
    """Majority vote over recent frames; bottom dwellers are corydoras (unless use_bottom is off)."""

    pts = tracks.get(fish_id)

    if use_bottom and pts and np.median([p[1] for p in list(pts)[-SPECIES_VOTES:]]) > bottom_y:
        return "corydoras"

    recent = votes.get(fish_id)

    if not recent:
        return "fish"

    named = [s for s in recent if s in ("tetra", "rasbora")]

    # one clear tetra/rasbora look beats frames where the fish was blurred or edge-on
    if len(named) >= max(3, len(recent) // 4):
        return max(set(named), key=named.count)

    # silvery: black neon or guppy, by size relative to the rasboras
    body = np.median(lengths[fish_id]) if lengths.get(fish_id) else 0

    if body < TINY_REL * ruler:
        return "fish"

    tail_votes = sum(s == "guppy tail" for s in recent)

    if body >= GUPPY_MIN_REL * ruler or tail_votes >= max(3, len(recent) // 4):
        return "guppy"

    return "black neon"


def contrast(lab, contour):
    """Colour difference (Lab distance) between the inside of a contour and a thin ring around it."""

    x, y, w, h = cv2.boundingRect(contour)
    pad = 6
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, lab.shape[1]), min(y + h + pad, lab.shape[0])

    inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(inside, [contour - np.array([x0, y0])], -1, 255, -1)
    ring = cv2.dilate(inside, np.ones((7, 7), np.uint8)) & ~inside

    if not inside.any() or not ring.any():
        return 0.0

    patch = lab[y0:y1, x0:x1]
    a = np.array(cv2.mean(patch, mask=inside)[:3])
    b = np.array(cv2.mean(patch, mask=ring)[:3])
    return float(np.linalg.norm(a - b))


class SlowTracker:
    """Finds and follows things too slow for the fish layer: snails (and anything else that crawls)."""

    def __init__(self, fps):
        # auto learning rate over history/SLOW_EVERY steps == SLOW_BG_HISTORY frames
        self.bg = cv2.createBackgroundSubtractorMOG2(history=SLOW_BG_HISTORY // SLOW_EVERY,
                                                     varThreshold=SLOW_VAR_THRESHOLD,
                                                     detectShadows=False)
        self.fps = fps
        self.snails = {}             # id -> dict(pos, first, last, hist, template, contour, confirmed)
        self.next_id = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def relearn(self, blurred):
        self.bg.apply(blurred, learningRate=SHAKE_LEARN_RATE)

    def reset(self):
        self.__init__(self.fps)

    def _candidates(self, frame, blurred, plant_mask, fish_mask, fast_mask, chronic, frame_count):

        fg = self.bg.apply(blurred)

        if frame_count < SLOW_WARMUP:
            return []

        fg[fish_mask > 0] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self.kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel, iterations=1)

        bg_img = self.bg.getBackgroundImage()
        if bg_img is None:
            return []

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        edges_now = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 40, 120)
        edges_bg  = cv2.Canny(cv2.cvtColor(bg_img, cv2.COLOR_BGR2GRAY), 40, 120)

        found = []

        for contour in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:

            area = cv2.contourArea(contour)

            if area < SNAIL_MIN_AREA or area > SNAIL_MAX_AREA:
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(contour)

            if min(rw, rh) < 1 or max(rw, rh) / min(rw, rh) > SNAIL_MAX_ASPECT:
                continue

            hull_area = cv2.contourArea(cv2.convexHull(contour))

            if hull_area <= 0 or area / hull_area < SNAIL_MIN_SOLIDITY:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, -1)

            size = cv2.countNonZero(blob)

            if cv2.countNonZero(cv2.bitwise_and(plant_mask[y:y + h, x:x + w], blob)) > SNAIL_MAX_GREEN * size:
                continue

            # a fish the fish layer missed still "moves" to it; a snail barely does
            if cv2.countNonZero(cv2.bitwise_and(fast_mask[y:y + h, x:x + w], blob)) > SNAIL_MAX_FAST * size:
                continue

            if cv2.mean(chronic[y:y + h, x:x + w], mask=blob)[0] > SNAIL_MAX_CHRONIC:
                continue

            if contrast(lab, contour) < SNAIL_MIN_CONTRAST:
                continue

            # ghost check: when something that sat still leaves, the old background still
            # shows it. A real object has its edges in the frame NOW, a ghost only in the background.
            x0, y0 = max(x - 3, 0), max(y - 3, 0)
            ring = np.zeros(frame.shape[:2], np.uint8)
            cv2.drawContours(ring, [contour], -1, 255, 5)
            ring = ring[y0:y + h + 3, x0:x + w + 3]
            now  = cv2.countNonZero(cv2.bitwise_and(edges_now[y0:y + h + 3, x0:x + w + 3], ring))
            then = cv2.countNonZero(cv2.bitwise_and(edges_bg[y0:y + h + 3, x0:x + w + 3], ring))

            if now < then:
                continue

            found.append((x + w // 2, y + h // 2, contour, (x, y, w, h)))

        return found

    def update(self, frame, blurred, plant_mask, fish_mask, fast_mask, chronic, frame_count):

        found = self._candidates(frame, blurred, plant_mask, fish_mask, fast_mask, chronic, frame_count)

        pairs = sorted(
            (math.hypot(cx - s["pos"][0], cy - s["pos"][1]), di, sid)
            for di, (cx, cy, _, _) in enumerate(found)
            for sid, s in self.snails.items()
            if math.hypot(cx - s["pos"][0], cy - s["pos"][1]) < SNAIL_MATCH
        )

        taken, used = {}, set()

        for _, di, sid in pairs:
            if di not in taken and sid not in used:
                taken[di] = sid
                used.add(sid)

        for di, (cx, cy, contour, (x, y, w, h)) in enumerate(found):

            sid = taken.get(di)

            if sid is None:
                sid = self.next_id
                self.next_id += 1
                self.snails[sid] = dict(first=frame_count, hist=deque(maxlen=200), hits=0, confirmed=False)
                used.add(sid)

            s = self.snails[sid]
            s.update(pos=(cx, cy), last=frame_count, contour=contour,
                     template=frame[y:y + h, x:x + w].copy())
            s["hist"].append((frame_count, cx, cy))
            s["hits"] += 1

        # not re-detected: a snail sitting still gets absorbed even by the slow background,
        # so look for it where it was last seen using its snapshot
        for sid in list(self.snails):

            if sid in used:
                continue

            s = self.snails[sid]
            th, tw = s["template"].shape[:2]
            px, py = s["pos"]
            x0, y0 = max(px - tw // 2 - SNAIL_SEARCH, 0), max(py - th // 2 - SNAIL_SEARCH, 0)
            area = frame[y0:py + th // 2 + SNAIL_SEARCH + 1, x0:px + tw // 2 + SNAIL_SEARCH + 1]

            if s["confirmed"] and area.shape[0] >= th and area.shape[1] >= tw and th > 2 and tw > 2:
                _, score, _, (mx, my) = cv2.minMaxLoc(
                    cv2.matchTemplate(area, s["template"], cv2.TM_CCOEFF_NORMED))

                nx, ny = x0 + mx + tw // 2, y0 + my + th // 2
                moved = s["contour"] + np.array([nx - px, ny - py])

                if score >= SNAIL_TEMPLATE and \
                        contrast(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), moved) >= SNAIL_MIN_CONTRAST:
                    s["contour"] = moved
                    s["pos"], s["last"] = (nx, ny), frame_count
                    continue

            if frame_count - s["last"] > SNAIL_MAX_MISSED * self.fps:
                del self.snails[sid]

        # confirm: around long enough, and slow. Anything quick was a fish that paused.
        for sid in list(self.snails):

            s = self.snails[sid]
            span = (s["last"] - s["first"]) / self.fps

            if s["confirmed"]:
                continue

            steps = (s["last"] - s["first"]) / SLOW_EVERY + 1

            if s["hits"] < SNAIL_MIN_HIT_RATE * steps:
                del self.snails[sid]
                continue

            if span < SNAIL_MIN_SECONDS or len(s["hist"]) < 5:
                continue

            (f0, x0, y0), (f1, x1, y1) = s["hist"][0], s["hist"][-1]
            speed = math.hypot(x1 - x0, y1 - y0) / max((f1 - f0) / self.fps, 1e-6)

            if speed > SNAIL_MAX_SPEED:
                del self.snails[sid]
            else:
                s["confirmed"] = True

    def draw(self, display, checker=None, full=None, scale=1.0, frame_count=0):

        color = SPECIES_COLORS["snail"]
        shown = 0

        for sid, s in self.snails.items():

            if not s["confirmed"]:
                continue

            if checker is not None:
                key = f"S{sid}"
                if checker.want(key, frame_count, self.fps):
                    checker.submit(key, snapshot(full, cv2.boundingRect(s["contour"]), scale),
                                   frame_count, {"label": "snail", "bbox": cv2.boundingRect(s["contour"])})
                # a crawling thing the snapshot says is a plant, glare or a resting fish: not a snail
                if checker.rejection(key) or checker.verdict(key) == "fish":
                    continue

            shown += 1
            cx, cy = s["pos"]

            cv2.drawContours(display, [s["contour"]], -1, color, 2)
            cv2.putText(display, f"S{sid} snail", (cx - 10, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            pts = [(x, y) for _, x, y in s["hist"]]
            for i in range(1, len(pts)):
                cv2.line(display, pts[i - 1], pts[i], color, 1)

        return shown


def is_ghost(contour, gray, bg_gray):
    """When something that sat still leaves, the old background still shows it. A real object has
    its edges in the frame NOW, a ghost only in the background."""

    x, y, w, h = cv2.boundingRect(contour)
    x0, y0 = max(x - 3, 0), max(y - 3, 0)
    x1, y1 = x + w + 3, y + h + 3

    ring = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(ring, [contour - np.array([x0, y0])], -1, 255, 5)
    ring = ring[:gray.shape[0] - y0, :gray.shape[1] - x0]

    now  = cv2.countNonZero(cv2.Canny(gray[y0:y1, x0:x1], 40, 120) & ring)
    then = cv2.countNonZero(cv2.Canny(bg_gray[y0:y1, x0:x1], 40, 120) & ring)

    return now < then


def still_shapes(gray, lab, plant_mask, busy):
    """Compact shapes that stand out from their surroundings, however uneven the light: [(contrast, contour)]."""

    mser = cv2.MSER_create(delta=STILL_MSER_DELTA, min_area=STILL_MIN_AREA, max_area=STILL_MAX_AREA,
                           max_variation=STILL_MSER_VARIATION)
    found = []

    # brightness finds a dark pleco. Grey on bluish water barely differs in brightness, but it's
    # plain in Lab b* (blue-yellow), which only spans a small range so is stretched first.
    blue_yellow = np.clip((lab[:, :, 2].astype(np.int16) - 128) * STILL_COLOR_GAIN + 128, 0, 255).astype(np.uint8)

    # blurred first: pixel noise breaks up the outline of anything faint
    for points in [p for channel in (gray, blue_yellow)
                   for p in mser.detectRegions(cv2.GaussianBlur(channel, (5, 5), 0))[0]]:

        contour = cv2.convexHull(points.reshape(-1, 1, 2))
        hull_area = cv2.contourArea(contour)

        if hull_area <= 0 or len(points) / hull_area < STILL_MIN_SOLIDITY:
            continue

        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)

        if min(rw, rh) < 1 or max(rw, rh) / min(rw, rh) > STILL_MAX_ASPECT:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, -1)
        size = cv2.countNonZero(blob)

        if size == 0 or cv2.countNonZero(plant_mask[y:y + h, x:x + w] & blob) > STILL_MAX_GREEN * size:
            continue

        if cv2.countNonZero(busy[y:y + h, x:x + w] & blob) > 0:
            continue

        score = contrast(lab, contour)

        if score >= STILL_SCAN_CONTRAST:
            found.append((score, contour))

    found.sort(key=lambda f: f[0], reverse=True)

    # MSER returns the same shape several times, nested: keep the strongest at each place
    kept = []

    for score, contour in found:
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2
        if all(math.hypot(cx - kx, cy - ky) > STILL_MATCH * 2 for kx, ky, _ in kept):
            kept.append((cx, cy, contour))

    return kept


class StillTracker:
    """
    Follows fish that have stopped moving, by how they look rather than how they move:
      adopt()  takes over a fish the motion layer just lost sight of
      scan()   finds fish that have been still since before the tracker started
    A resting fish that sets off again is picked up by the fish layer as a new track.
    """

    def __init__(self, fps):
        self.fps = fps
        self.held = {}               # id -> dict(pos, contour, template, species, last, sure, start)
        self.candidates = {}         # id -> dict(pos, contour, hits, last)
        self.blocked = []            # [x, y, until frame]: snapshots said not a fish
        self.vacated = []            # (contour, until frame): spots a resting fish left
        self.next_id = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self):
        self.__init__(self.fps)

    def _hold(self, frame, contour, species, frame_count, sure):
        x, y, w, h = cv2.boundingRect(contour)
        self.held[self.next_id] = dict(pos=(x + w // 2, y + h // 2), start=(x + w // 2, y + h // 2),
                                       contour=contour, anchor=contour, template=frame[y:y + h, x:x + w].copy(),
                                       species=species, last=frame_count, first=frame_count, sure=sure)
        self.next_id += 1

    def adopt(self, frame, lab, contour, species, frame_count, plant_mask, bg_gray):
        """A fish the motion layer lost: did it stop here, or leave? Returns True if it stopped."""

        x, y, w, h = cv2.boundingRect(contour)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, -1)
        size = cv2.countNonZero(blob)

        if size == 0 or cv2.countNonZero(plant_mask[y:y + h, x:x + w] & blob) > STILL_MAX_GREEN * size:
            return False

        if contrast(lab, contour) < STILL_MIN_CONTRAST:
            return False

        if bg_gray is not None:
            full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if cv2.mean(cv2.absdiff(full_gray[y:y + h, x:x + w], bg_gray[y:y + h, x:x + w]), mask=blob)[0] < STILL_ADOPT_DIFF:
                return False             # looks just like the empty tank: it left
            if is_ghost(contour, full_gray, bg_gray):
                return False             # the hole where something else used to be

        self._hold(frame, contour, species, frame_count, sure=True)
        return True

    def update(self, frame, lab, frame_count):
        """Look for each resting fish near where it was, using its snapshot."""

        for sid in list(self.held):

            s = self.held[sid]
            th, tw = s["template"].shape[:2]
            px, py = s["pos"]
            x0, y0 = max(px - tw // 2 - STILL_SEARCH, 0), max(py - th // 2 - STILL_SEARCH, 0)
            area = frame[y0:py + th // 2 + STILL_SEARCH + 1, x0:px + tw // 2 + STILL_SEARCH + 1]

            if area.shape[0] >= th and area.shape[1] >= tw and th > 2 and tw > 2:
                _, score, _, (mx, my) = cv2.minMaxLoc(
                    cv2.matchTemplate(area, s["template"], cv2.TM_CCOEFF_NORMED))

                nx, ny = x0 + mx + tw // 2, y0 + my + th // 2
                moved = s["contour"] + np.array([nx - px, ny - py])

                if score >= STILL_TEMPLATE and contrast(lab, moved) >= STILL_MIN_CONTRAST:
                    settled = (nx, ny) == s["pos"]
                    s.update(contour=moved, pos=(nx, ny), last=frame_count)
                    if settled:
                        s["anchor"] = moved
                    if math.hypot(nx - s["start"][0], ny - s["start"][1]) >= STILL_MOVED:
                        s["sure"] = True

                    # a crawl is followed; a real move means it's the fish layer's again (or that
                    # this snapshot has latched onto a different fish)
                    ax, ay, aw, ah = cv2.boundingRect(s["anchor"])
                    if abs(nx - ax - aw // 2) > aw or abs(ny - ay - ah // 2) > ah:
                        self.vacated.append((s["anchor"], frame_count + BG_HISTORY))
                        del self.held[sid]

                    continue

            if frame_count - s["first"] < STILL_MIN_REST * self.fps \
                    and frame_count - s["last"] > STILL_EARLY_LOST * self.fps:
                del self.held[sid]
                continue

            if frame_count - s["last"] > STILL_MAX_HIDDEN * self.fps:
                self.vacated.append((s["anchor"], frame_count + BG_HISTORY))
                del self.held[sid]

        self.vacated = [v for v in self.vacated if v[1] > frame_count]

    def judge(self, cx, cy, contour, gray, bg_gray, frame_count):
        """A moving blob on top of a resting fish: 'resting' if it's only that fish twitching,
        'ghost' if the fish left and this is the hole in the background, else None (a real
        fish, swimming past)."""

        for s in self.held.values():
            x, y, w, h = cv2.boundingRect(s["contour"])

            # only the middle of it: a fish swimming close by makes a blob of its own
            if abs(cx - s["pos"][0]) > w / 2 or abs(cy - s["pos"][1]) > h / 2:
                continue

            if frame_count - s["last"] <= STILL_SHOWN_GAP:
                return "resting"

            if bg_gray is not None and is_ghost(contour, gray, bg_gray):
                return "ghost"

        for spot, _ in self.vacated:
            x, y, w, h = cv2.boundingRect(spot)

            if abs(cx - x - w // 2) <= w / 4 and abs(cy - y - h // 2) <= h / 4:
                return "ghost"

        return None

    def scan(self, gray, lab, plant_mask, busy, top, bottom, frame_count, checker):
        """Search the tank for still things worth a snapshot; called every STILL_SCAN_EVERY frames."""

        self.blocked = [b for b in self.blocked if b[2] > frame_count]
        added = 0

        for cx, cy, contour in still_shapes(gray, lab, plant_mask, busy):

            if cy < top - TANK_PAD or cy > bottom + TANK_PAD:
                continue

            if any(math.hypot(cx - bx, cy - by) < STILL_MATCH * 2 for bx, by, _ in self.blocked):
                continue

            for c in self.candidates.values():
                if math.hypot(cx - c["pos"][0], cy - c["pos"][1]) < STILL_MATCH:
                    break
            else:
                if added >= STILL_MAX_CANDIDATES:
                    continue
                added += 1
                c = dict(hits=0)
                self.candidates[self.next_id] = c
                self.next_id += 1

            c.update(pos=(cx, cy), contour=contour, last=frame_count)
            c["hits"] += 1

        for cid in list(self.candidates):
            if frame_count - self.candidates[cid]["last"] > STILL_MAX_LOST * STILL_SCAN_EVERY:
                checker.forget(f"C{cid}")
                del self.candidates[cid]

    def check_candidates(self, frame, full, scale, frame_count, checker):
        """Snapshot candidates that have lasted; the verdicts promote them or rule them out."""

        for cid in list(self.candidates):

            c = self.candidates[cid]

            if c["hits"] < STILL_CONFIRM:
                continue

            key = f"C{cid}"

            if checker.want(key, frame_count, self.fps, STILL_CHECK_EVERY):
                bbox = cv2.boundingRect(c["contour"])
                # tight: a wide crop of a shape next to a resting fish would see that fish instead
                checker.submit(key, snapshot(full, bbox, scale, ZOOM_PAD), frame_count,
                               {"label": "still?", "bbox": bbox, "hits": c["hits"], "travel": 0,
                                "folder": "still_check"})

            call = checker.kind_call(key)

            if call == "not_fish" or call == "other_fish":
                self.blocked.append([*c["pos"], frame_count + STILL_BLOCK * self.fps])

            elif call in ("pleco", "corydoras"):
                self._hold(frame, c["contour"], call, frame_count, sure=False)

            else:
                continue

            checker.forget(key)
            del self.candidates[cid]

    def contours(self):
        return [s["contour"] for s in self.held.values()]

    def draw(self, display, checker, full, scale, frame_count):
        """Draw the resting fish and return how many of each species are showing."""

        shown = defaultdict(int)

        for sid in list(self.held):

            s = self.held[sid]
            key = f"R{sid}"
            rested = frame_count - s["first"] >= STILL_MIN_REST * self.fps

            if checker is not None:
                every = STILL_FIRST_GAP if checker.shots[key] < STILL_FIRST_LOOKS else STILL_RECHECK

                if rested and checker.want(key, frame_count, self.fps, every):
                    bbox = cv2.boundingRect(s["contour"])
                    checker.submit(key, snapshot(full, bbox, scale), frame_count,
                                   {"label": s["species"], "bbox": bbox, "hits": 0, "travel": 0,
                                    "folder": "still_check"})

                call = checker.kind_call(key)

                if call == "not_fish":           # what we followed was never a fish
                    checker.forget(key)
                    del self.held[sid]
                    continue

                if call in ("pleco", "corydoras"):
                    s["species"] = call

                if call is None and checker.active():      # not confirmed yet: don't count it
                    continue

            if not rested or frame_count - s["last"] > STILL_SHOWN_GAP:
                continue

            shown[s["species"]] += 1
            color = SPECIES_COLORS[s["species"]]
            cx, cy = s["pos"]

            cv2.drawContours(display, [s["contour"]], -1, color, 2)
            # "?" = found while still, and not seen moving yet
            cv2.putText(display, f"R{sid} {s['species']}{'' if s['sure'] else '?'} resting", (cx - 10, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return shown


SNAP_PAD = 0.6        # extra context around the object, as a fraction of its size
SNAP_MIN = 48         # px in the full-resolution frame: never crop smaller than this


def snapshot(full_frame, bbox, scale=1.0, pad=SNAP_PAD, min_side=SNAP_MIN):
    """Square, zoomed-in 224x224 crop around bbox (processing coords) from the full-res frame.
    With the default pad and min_side it must match the crops the model
    was trained with."""

    x, y, w, h = [v / scale for v in bbox]
    side = max(max(w, h) * (1 + 2 * pad), min_side)
    cx, cy = x + w / 2, y + h / 2

    H, W = full_frame.shape[:2]
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))

    crop = full_frame[y0:y1, x0:x1]

    if crop.size == 0:
        return None

    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)


class SnapshotChecker:
    """
    Takes zoomed-in snapshots of tracked things and (if the verifier model is installed in
    models/) checks in a background thread that each is really a fish - not a shrimp,
    a swaying plant or a reflection. Snapshots are saved as <dir>/<verdict>/<key>_<frame>.jpg.
    """

    def __init__(self, folder, verify=True):
        import csv
        import queue
        import threading

        self.folder = folder
        self.jobs = queue.Queue(maxsize=64)
        self.verdicts = {}                   # key -> deque of (label, conf), newest last
        self.kinds = {}                      # key -> deque of (pleco/corydoras/other_fish/not_fish, conf)
        self.shots = defaultdict(int)        # key -> snapshots taken
        self.last_shot = {}                  # key -> frame of last snapshot
        self.status = "verifier: off"
        self.verifier = None
        self.saving = True

        os.makedirs(folder, exist_ok=True)
        new_index = not os.path.exists(os.path.join(folder, "index.csv"))
        self.index_file = open(os.path.join(folder, "index.csv"), "a", newline="")
        self.index = csv.writer(self.index_file)
        if new_index:
            self.index.writerow(["file", "key", "frame", "tracker_label", "verdict", "confidence",
                                 "x", "y", "w", "h", "hits", "travel"])

        if verify:
            self.status = "verifier: loading"
            threading.Thread(target=self._load, daemon=True).start()

        threading.Thread(target=self._work, daemon=True).start()

    def _load(self):
        try:
            self.verifier = Verifier()
            self.status = "verifier: on"
        except Exception as err:            # no torch / no trained model: keep tracking without it
            self.status = "verifier: off"
            print(f"Snapshot verifier unavailable ({err}); saving unverified snapshots only.")

    def active(self):
        """Is the model actually loaded? (without it, snapshots are only saved, not judged)"""
        return self.verifier is not None

    def want(self, key, frame_count, fps, every=RECHECK_SECONDS):
        """Time for a (new) snapshot of this object? Small things pass a shorter `every`."""
        last = self.last_shot.get(key)
        return last is None or frame_count - last >= every * fps

    def submit(self, key, crop, frame_count, meta, votes=VERIFY_VOTES):
        if crop is None:
            return
        # the bucket is sized here, on the main thread, so the worker only ever appends
        bucket = self.verdicts.get(key)
        if bucket is None or bucket.maxlen != votes:
            self.verdicts[key] = deque(self._votes(key), maxlen=votes)
            self.kinds[key] = deque(self.kinds.get(key, ()), maxlen=votes)
        self.last_shot[key] = frame_count
        self.shots[key] += 1
        try:
            self.jobs.put_nowait((key, crop, frame_count, meta))
        except Exception:
            pass                            # queue full: skip this one, there'll be another chance

    def _work(self):
        while True:
            key, crop, frame_count, meta = self.jobs.get()

            label, conf = "unverified", 0.0
            if self.verifier is not None:
                try:
                    zoom = meta.get("zoom")
                    label, conf, kind, kind_conf = self.verifier.check([crop] if zoom is None else [crop, zoom])
                    bucket = self.verdicts.get(key)
                    if bucket is not None:          # None: the fish was forgotten meanwhile
                        bucket.append((label, conf))
                    bucket = self.kinds.get(key)
                    if bucket is not None and kind is not None:
                        bucket.append((kind, kind_conf))
                except Exception as err:
                    print(f"verifier error: {err}")

            try:
                self._save(key, crop, frame_count, meta, label, conf)
            except OSError as err:          # keep verifying even if the snapshot can't be written
                print(f"snapshot not saved: {err}")

    def _save(self, key, crop, frame_count, meta, label, conf):
        # a live camera writes about 15 GB of snapshots a day: never fill the disk
        free_gb = shutil.disk_usage(self.folder).free / 1e9
        if free_gb < SNAPSHOT_MIN_FREE_GB:
            if self.saving:
                print(f"Only {free_gb:.1f} GB of disk left: no longer saving snapshots.")
            self.saving = False
            return
        self.saving = True

        # resting and suspect looks get their own folders: the species dataset and the health
        # screen read the main ones, and a fish that isn't swimming would throw both off
        sub = os.path.join(self.folder, meta.get("folder", ""), label)
        os.makedirs(sub, exist_ok=True)
        name = f"{key}_{frame_count:06d}.jpg"
        cv2.imwrite(os.path.join(sub, name), crop)
        if meta.get("zoom") is not None:
            sub = os.path.join(self.folder, "shrimp_check", label)
            os.makedirs(sub, exist_ok=True)
            cv2.imwrite(os.path.join(sub, name), meta["zoom"])
        if "folder" in meta:
            return
        self.index.writerow([f"{label}/{name}", key, frame_count, meta.get("label"), label,
                             f"{conf:.2f}", *meta.get("bbox", ("",) * 4),
                             meta.get("hits", ""), f"{meta.get('travel', 0):.0f}"])
        self.index_file.flush()

    def _votes(self, key):
        """Copy of this object's verdicts. The worker thread appends to them, and looping over a
        deque while it's appended to raises RuntimeError; tuple() copies it in one atomic step."""
        return tuple(self.verdicts.get(key, ()))

    def verdict(self, key):
        """Confident majority verdict for this object, or None if not checked (yet)."""
        votes = [label for label, conf in self._votes(key) if conf >= VERIFY_MIN_CONF]
        if not votes:
            return None
        return max(set(votes), key=votes.count)

    def rejection(self, key):
        """'plant' or 'background' only when the model is repeatedly sure it isn't an animal."""
        if not VERIFY_CAN_HIDE:
            return None
        votes = self._votes(key)
        sure = [label for label, conf in votes if conf >= REJECT_MIN_CONF]
        animal = sum(1 for label, conf in votes
                     if conf >= VERIFY_MIN_CONF and label not in ("plant", "background"))
        for label in ("background", "plant"):
            n = sure.count(label)
            if n >= REJECT_MIN_VOTES and n > animal:
                return label
        return None

    def shrimp_or_fish(self, key):
        """
        The small-thing call: 'shrimp', 'fish', or None while the model hasn't decided.
        Scored by summed confidence rather than a plain count, so two sure looks outweigh
        several hesitant ones - a shrimp is only unmistakable in the frames it's side-on in.
        """
        scores = defaultdict(float)
        for label, conf in self._votes(key):
            if conf >= VERIFY_MIN_CONF:
                scores[label] += conf

        shrimp, fish = scores["shrimp"], scores["fish"]

        looks = sum(1 for label, conf in self._votes(key) if label == "shrimp" and conf >= VERIFY_MIN_CONF)

        if looks >= SHRIMP_MIN_VOTES and shrimp >= SHRIMP_MARGIN * fish:
            return "shrimp"

        return "fish" if fish else None

    def maybe_shrimp(self, key):
        """Has any snapshot of this thing looked like a shrimp? Then it gets a closer look, whatever its size."""
        return any(label == "shrimp" and conf >= VERIFY_MIN_CONF for label, conf in self._votes(key))

    def kind_call(self, key):
        """pleco / corydoras / other_fish / not_fish once enough snapshots agree, else None."""
        scores, looks = defaultdict(float), defaultdict(int)
        for kind, conf in tuple(self.kinds.get(key, ())):
            if conf >= KIND_MIN_CONF:
                scores[kind] += conf
                looks[kind] += 1

        if not scores:
            return None

        best = max(scores, key=scores.get)
        rest = max((v for k, v in scores.items() if k != best), default=0.0)

        return best if looks[best] >= KIND_MIN_VOTES and scores[best] >= KIND_MARGIN * rest else None

    def forget(self, key):
        self.verdicts.pop(key, None)
        self.kinds.pop(key, None)
        self.shots.pop(key, None)
        self.last_shot.pop(key, None)


def draw_zooms(display, zooms, checker):
    """The latest zoomed-in looks at possible shrimp, along the bottom right of the picture."""

    H, W = display.shape[:2]
    size = ZOOM_TILE_SIZE

    if W < (size + 4) * ZOOM_TILES or H < size * 2:
        return

    for i, (key, tile) in enumerate(reversed(zooms)):
        x, y = W - (i + 1) * (size + 4), H - size - 4
        display[y:y + size, x:x + size] = tile
        call = checker.shrimp_or_fish(key) or "?"
        color = SPECIES_COLORS.get(call, (255, 255, 255))
        cv2.rectangle(display, (x, y), (x + size - 1, y + size - 1), color, 1)
        cv2.putText(display, f"{key} {call}", (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)


def in_plant_zone(plant_zones, cx, cy):
    for zx, zy, _ in plant_zones:
        if math.hypot(cx - zx, cy - zy) < ZONE_RADIUS:
            return True
    return False


def open_camera(source):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    return cv2.VideoCapture(int(source), backend)


def warm_up(cap):
    """Throw away frames while auto-exposure settles, and return the camera's real frame rate.
    CAP_PROP_FPS can't be trusted: the FaceTime camera reports 15 while delivering 30."""

    times = []

    for _ in range(CAMERA_WARMUP):
        if cap.read()[0]:
            times.append(time.time())

    times = times[len(times) // 3:]       # the first few arrive in a burst

    if len(times) < 2 or times[-1] <= times[0]:
        return cap.get(cv2.CAP_PROP_FPS) or 30

    return (len(times) - 1) / (times[-1] - times[0])


def open_source(source):
    """Webcam index ('0', '1', ...) or a video file path. Returns (cap, live, frames per second)."""

    live = source.isdigit()
    cap = open_camera(source) if live else cv2.VideoCapture(source)

    if not cap.isOpened():
        if live:
            print(f"ERROR: Could not open camera {source}. Check it's connected and not in use, "
                  "and on macOS allow camera access for the app you're running this from "
                  "(System Settings > Privacy & Security > Camera), then fully quit and reopen it.")
        else:
            print(f"ERROR: Could not open video file: {source}")
        sys.exit(1)

    if live:
        fps = warm_up(cap)
        print(f"Camera {source}: {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
              f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} at {fps:.0f} fps")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

    return cap, live, fps


def new_background():
    return cv2.createBackgroundSubtractorMOG2(history=BG_HISTORY,
                                              varThreshold=BG_VAR_THRESHOLD,
                                              detectShadows=False)


# ==========================
# MAIN
# ==========================

def fht_track():

    parser = argparse.ArgumentParser(description="Fish tank tracker")
    parser.add_argument("source", nargs="?", default="0", help="camera index or video file")
    parser.add_argument("--save", help="write the annotated video to this .mp4")
    parser.add_argument("--headless", action="store_true", help="no window (use with --save)")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames")
    parser.add_argument("--snapshots", default=SNAPSHOT_DIR, help="folder for zoomed-in snapshots")
    parser.add_argument("--no-snapshots", action="store_true", help="don't take snapshots at all")
    parser.add_argument("--no-verify", action="store_true", help="take snapshots but don't run the verifier")
    args = parser.parse_args()

    cap, live, src_fps = open_source(args.source)

    # ---------- state ----------
    tracker_pos = {}                     # id -> (cx, cy)
    velocity    = {}                     # id -> (vx, vy) per frame
    missed      = {}                     # id -> frames since last seen
    hits        = {}                     # id -> frames seen in total
    tracks      = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    votes       = defaultdict(lambda: deque(maxlen=SPECIES_VOTES))   # id -> recent species guesses
    lengths     = defaultdict(lambda: deque(maxlen=SPECIES_VOTES))   # id -> recent body lengths (px)
    outlines    = defaultdict(lambda: deque(maxlen=10))   # id -> recent contours (a fish slowing down shrinks to a sliver)
    ruler       = deque(maxlen=300)      # recent rasbora body lengths, the size reference
    next_id     = 0
    confirmed_ids = set()
    final_species = {}                   # id -> last species label shown

    settle      = 0                      # frames left to ignore after a camera bump
    bg_val      = None                   # background brightness, for spotting dark tetras
    bg_a        = None                   # background redness (Lab a*), for spotting rasboras
    bg_gray     = None                   # background picture, for telling a stopped fish from one that left
    tank        = {"top": None, "bottom": None}   # how high and low fish have swum
    zooms       = deque(maxlen=ZOOM_TILES)        # (key, tile) of the latest zoomed-in looks
    bottom      = {"y": None, "scale": 1.0, "h": None}

    background  = new_background()
    chronic     = None
    slow        = SlowTracker(src_fps)
    still       = StillTracker(src_fps)
    checker     = None if args.no_snapshots else SnapshotChecker(args.snapshots, verify=not args.no_verify)

    def forget(fish_id):
        for store in (tracker_pos, velocity, missed, hits, tracks, votes, lengths, outlines):
            store.pop(fish_id, None)
        if checker is not None:
            checker.forget(f"F{fish_id}")

    plant_zones = []                     # list of [x, y, frame_created]
    frame_count = 0

    show_debug     = True
    plant_suppress = True

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    writer = None
    written = 0                          # frames written so far
    record_start = None
    fish_counts = array("H")             # one small number per frame: fine for days of live running
    species_totals = {name: 0 for name in SPECIES_COLORS}
    fps = src_fps if live else 0.0
    last_time = time.time()
    last_shown = 0.0

    camera_lost = None                   # when the live feed stopped
    failed_reads = 0
    frame_shape = None
    want_reset = False

    # Ctrl-C finishes the loop so the video and the stats are still written; a second one kills it
    stop = []

    def on_stop(signum, _):
        stop.append(signum)
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)

    def on_mouse(event, mx, my, flags, param):
        # clamped: a click above the image would otherwise put the line at y<0 and make
        # every fish in the tank a "corydoras"
        if event == cv2.EVENT_LBUTTONDOWN and bottom["h"]:
            bottom["y"] = max(0, min(int(my / bottom["scale"]), bottom["h"] - 1))

    if not args.headless:
        cv2.namedWindow("Fish Tracker")
        cv2.setMouseCallback("Fish Tracker", on_mouse)

    while not stop:

        ret, frame = cap.read()

        if not ret:
            if not live:
                break

            # a dropped frame or two is normal; if it stays gone (unplugged, laptop slept), reopen it
            failed_reads += 1
            now = time.time()

            if camera_lost is None:
                camera_lost = now

            if failed_reads == CAMERA_RETRY_READS:
                print("Lost the camera feed, trying to get it back...")

            if now - camera_lost > CAMERA_GIVE_UP:
                print(f"ERROR: Camera feed gone for {CAMERA_GIVE_UP} s, stopping.")
                break

            retrying = failed_reads >= CAMERA_RETRY_READS
            wait_ms = 1000 if retrying else 50

            if args.headless:
                time.sleep(wait_ms / 1000)
            elif cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break

            if retrying:
                cap.release()
                cap = open_camera(args.source)

            continue

        if camera_lost is not None:
            if failed_reads >= CAMERA_RETRY_READS:
                print("Camera is back.")
            camera_lost = None
            last_time = time.time()

        failed_reads = 0
        frame_count += 1

        if args.max_frames and frame_count > args.max_frames:
            break

        full = frame                      # full resolution, for zoomed-in snapshots
        proc_scale = 1.0

        if frame.shape[1] > PROCESS_WIDTH:
            proc_scale = PROCESS_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=proc_scale, fy=proc_scale, interpolation=cv2.INTER_AREA)

        # a camera that comes back at another resolution would crash the background model
        if frame_shape is not None and frame.shape != frame_shape:
            want_reset = True
            bottom["y"] = None

        frame_shape = frame.shape

        if want_reset:
            want_reset = False
            background = new_background()
            chronic = bg_val = bg_a = bg_gray = None
            tank.update(top=None, bottom=None)
            plant_zones.clear()
            slow.reset()
            still.reset()
            ruler.clear()                 # if the camera moved, every measured size is stale
            confirmed_ids.clear()         # starting over: the ID tally should start over too
            final_species.clear()
            for store in (tracker_pos, velocity, missed, hits, tracks, votes, lengths, outlines):
                store.clear()

        display = frame.copy()
        bottom["h"] = frame.shape[0]

        if bottom["y"] is None:
            bottom["y"] = int(frame.shape[0] * BOTTOM_LINE)

        # ==========================
        # BACKGROUND / MOTION
        # ==========================

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = background.apply(blurred)

        if chronic is None:
            chronic = np.zeros(mask.shape, np.float32)

        # whole picture changed at once -> camera bumped or exposure shifted, not fish
        if cv2.countNonZero(mask) > SHAKE_FRACTION * mask.size:
            settle = SHAKE_SETTLE

        shaking = settle > 0

        if shaking:
            settle -= 1
            background.apply(blurred, learningRate=SHAKE_LEARN_RATE)
            slow.relearn(blurred)
            mask[:] = 0

        fast_raw = mask.copy()

        if frame_count % 10 == 1 or bg_val is None:
            bg_img = background.getBackgroundImage()
            if bg_img is not None:
                bg_val = cv2.cvtColor(bg_img, cv2.COLOR_BGR2HSV)[:, :, 2]
                bg_a = cv2.cvtColor(bg_img, cv2.COLOR_BGR2LAB)[:, :, 1]
                bg_gray = cv2.cvtColor(bg_img, cv2.COLOR_BGR2GRAY)

        # ==========================
        # PLANT COLOR MASK
        # ==========================

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab_a = lab[:, :, 1]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        plant_mask = cv2.inRange(
            hsv,
            np.array([PLANT_HUE_LO, PLANT_MIN_SAT, PLANT_MIN_VAL]),
            np.array([PLANT_HUE_HI, 255, 255])
        )

        # ==========================
        # CHRONIC MOTION MAP (swaying plants, filter jets, reflections)
        # ==========================

        if not shaking:
            motion_f = (mask > 0).astype(np.float32)
            cv2.accumulateWeighted(motion_f, chronic, CHRONIC_ALPHA)

        if plant_suppress and frame_count > WARMUP_FRAMES:
            mask[chronic > CHRONIC_CUTOFF] = 0

        # ==========================
        # CLEAN
        # ==========================

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # ==========================
        # CONTOURS  ->  COLOR + SHAPE GATE
        # ==========================

        if not shaking and frame_count % STILL_EVERY == 0:
            still.update(frame, lab, frame_count)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        rejected   = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_AREA or area > MAX_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            if w < MIN_W or h < MIN_H:
                continue

            cx = x + w // 2
            cy = y + h // 2

            if plant_suppress and in_plant_zone(plant_zones, cx, cy):
                rejected.append((x, y, w, h, "zone"))
                continue

            why = still.judge(cx, cy, contour, gray, bg_gray, frame_count)

            if why:
                rejected.append((x, y, w, h, why))
                continue

            ok_shape, metrics = shape_ok(contour, area, w, h)

            if not ok_shape:
                rejected.append((x, y, w, h, "shape"))
                continue

            ok_color, green_frac = color_ok(contour, hsv, plant_mask, x, y, w, h, bg_val)

            if plant_suppress and not ok_color:
                rejected.append((x, y, w, h, "color"))
                continue

            detections.append((cx, cy, contour, area, metrics))

        # ==========================
        # LIMIT DETECTIONS
        # ==========================

        detections.sort(key=lambda d: d[3], reverse=True)
        detections = detections[:MAX_FISH]

        # ==========================
        # TRACKING  (predict where each fish should be, then match closest pairs first)
        # ==========================

        predicted = {
            fish_id: (px + velocity[fish_id][0], py + velocity[fish_id][1])
            for fish_id, (px, py) in tracker_pos.items()
        }

        pairs = []

        for di, (cx, cy, *_rest) in enumerate(detections):
            for fish_id, (px, py) in predicted.items():
                distance = math.hypot(cx - px, cy - py)
                if distance < MATCH_RADIUS * min(1 + 0.05 * missed[fish_id], 1.5):
                    pairs.append((distance, di, fish_id))

        pairs.sort()

        assigned = {}                    # detection index -> id
        used_ids = set()

        for distance, di, fish_id in pairs:
            if di in assigned or fish_id in used_ids:
                continue
            assigned[di] = fish_id
            used_ids.add(fish_id)

        for di in range(len(detections)):
            if di not in assigned:
                assigned[di] = next_id
                velocity[next_id] = (0.0, 0.0)
                hits[next_id] = 0
                next_id += 1

        seen = set()
        visible = 0
        species_now = {name: 0 for name in SPECIES_COLORS}

        for di, (cx, cy, contour, area, metrics) in enumerate(detections):

            fish_id = assigned[di]
            seen.add(fish_id)

            if fish_id in tracker_pos:
                px, py = tracker_pos[fish_id]
                vx, vy = velocity[fish_id]
                steps = missed[fish_id] + 1
                velocity[fish_id] = (0.6 * vx + 0.4 * (cx - px) / steps,
                                     0.6 * vy + 0.4 * (cy - py) / steps)

            tracker_pos[fish_id] = (cx, cy)
            missed[fish_id] = 0
            hits[fish_id] += 1
            tracks[fish_id].append((cx, cy))
            votes[fish_id].append(classify(contour, hsv, bg_val, lab_a, bg_a))
            (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
            lengths[fish_id].append(max(rw, rh))
            outlines[fish_id].append(contour)

            # a blob only counts as a fish once it has been seen for a few frames
            if hits[fish_id] < MIN_HITS:
                continue

            ruler_px = np.median(ruler) if len(ruler) >= 30 else RULER_DEFAULT
            species = species_of(fish_id, votes, tracks, bottom["y"], lengths, ruler_px)

            if species == "rasbora":
                ruler.append(max(rw, rh))

            # ---- zoomed-in snapshot check: is it really a fish? ----
            # small blobs are snapshotted the moment they're confirmed, wherever they are: a shrimp
            # grazing on the bottom would otherwise be taken for a corydoras that isn't moving enough.
            # They get a quick burst, a tighter second crop, and then one look every SMALL_RECHECK
            # seconds, and the model - not the colour/size rules - says if each is a shrimp or a fish.
            body  = np.median(lengths[fish_id])
            small = body < SMALL_REL * ruler_px or area < SMALL_MAX_AREA
            deciding = False
            kind = None

            if checker is not None:
                key = f"F{fish_id}"
                bbox = cv2.boundingRect(contour)
                suspect = small or checker.maybe_shrimp(key)

                if not suspect:
                    every = RECHECK_SECONDS
                elif checker.shots[key] < SUSPECT_BURST:
                    every = SUSPECT_BURST_GAP
                else:
                    every = SMALL_RECHECK

                if checker.want(key, frame_count, src_fps, every):
                    pts = tracks[fish_id]
                    meta = {"label": species, "bbox": bbox, "hits": hits[fish_id],
                            "travel": math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])}

                    if suspect:
                        meta["zoom"] = snapshot(full, bbox, proc_scale, ZOOM_PAD, ZOOM_MIN)
                        if meta["zoom"] is not None:
                            zooms.append((key, cv2.resize(meta["zoom"], (ZOOM_TILE_SIZE, ZOOM_TILE_SIZE))))

                    checker.submit(key, snapshot(full, bbox, proc_scale), frame_count, meta,
                                   SMALL_VOTES if suspect else VERIFY_VOTES)

                verdict = checker.verdict(key)
                not_animal = checker.rejection(key)

                if not_animal:
                    rejected.append((*bbox, f"snapshot:{not_animal}"))
                    continue

                kind = checker.kind_call(key)

                if kind in ("pleco", "corydoras"):
                    species = kind

                elif kind == "other_fish" and species == "corydoras":
                    # the bottom line said corydoras, but the snapshots say it's only swimming low
                    species = species_of(fish_id, votes, tracks, bottom["y"], lengths, ruler_px, use_bottom=False)

                if verdict == "snail":
                    species = "snail"

                elif small:
                    call = checker.shrimp_or_fish(key)
                    deciding = call is None and checker.active()
                    if call == "shrimp" and species != "pleco":
                        species = "shrimp"

                elif verdict == "shrimp" and species != "pleco":
                    species = "shrimp"

            # going only by position, a rock or leaf could flicker its way to being a corydoras
            if species == "corydoras" and kind != "corydoras":
                pts = tracks[fish_id]
                travel = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                if hits[fish_id] < CORY_MIN_HITS or travel < CORY_MIN_TRAVEL:
                    continue

            final_species[fish_id] = species

            confirmed_ids.add(fish_id)
            visible += 1

            if hits[fish_id] >= STILL_ADOPT_HITS:
                tank["top"] = cy if tank["top"] is None else min(tank["top"], cy)
                tank["bottom"] = cy if tank["bottom"] is None else max(tank["bottom"], cy)

            species_now[species] += 1

            # ---- draw ----
            color = SPECIES_COLORS[species]

            cv2.drawContours(display, [contour], -1, color, 2)
            cv2.circle(display, (cx, cy), 3, color, -1)
            # "?" = small, and the model is still looking at its snapshots
            cv2.putText(display, f"#{fish_id} {species}{'?' if deciding else ''}", (cx - 10, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            pts = list(tracks[fish_id])
            for i in range(1, len(pts)):
                if math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) < MATCH_RADIUS:
                    cv2.line(display, pts[i - 1], pts[i], color, 1)

        # fish not seen this frame keep their ID for a while, then are forgotten
        for fish_id in list(tracker_pos):
            if fish_id in seen:
                continue
            missed[fish_id] += 1

            # gone quiet: it may just have stopped. Follow it by how it looks from now on.
            if missed[fish_id] == STILL_ADOPT_AFTER and fish_id in final_species and outlines[fish_id] \
                    and final_species[fish_id] != "snail" and hits[fish_id] >= STILL_ADOPT_HITS \
                    and not in_plant_zone(plant_zones, *tracker_pos[fish_id]):
                pts = np.array(tracks[fish_id])

                # distance over the last second: a slow fish's blob flickers, so one frame's speed means little
                recent = pts[-STILL_ADOPT_WINDOW:]
                speed = np.hypot(*(recent[-1] - recent[0])) / max(len(recent) - 1, 1)

                if np.ptp(pts, axis=0).max() >= STILL_ADOPT_ROAM and speed <= STILL_ADOPT_SPEED:
                    outline = max(outlines[fish_id], key=cv2.contourArea)
                    ox, oy, ow, oh = cv2.boundingRect(outline)
                    outline = outline + np.array([tracker_pos[fish_id][0] - ox - ow // 2,
                                                  tracker_pos[fish_id][1] - oy - oh // 2])
                    x, y, w, h = cv2.boundingRect(outline)

                    if x >= 0 and y >= 0 and x + w <= frame.shape[1] and y + h <= frame.shape[0] \
                            and still.adopt(frame, lab, outline, final_species[fish_id], frame_count,
                                            plant_mask, bg_gray):
                        forget(fish_id)
                        continue

            if missed[fish_id] > MAX_MISSED:
                forget(fish_id)

        # ==========================
        # ANCHORED-TRACK -> PLANT ZONE
        # ==========================

        for fish_id, pts in list(tracks.items()):

            if len(pts) < ZONE_MIN_TRACK_LEN:
                continue

            pts_list = list(pts)[-ZONE_MIN_TRACK_LEN:]

            net = math.hypot(pts_list[-1][0] - pts_list[0][0],
                             pts_list[-1][1] - pts_list[0][1])

            path = sum(
                math.hypot(pts_list[i][0] - pts_list[i - 1][0],
                           pts_list[i][1] - pts_list[i - 1][1])
                for i in range(1, len(pts_list))
            )

            # wiggles a lot, goes nowhere == plant, not fish
            if net < ZONE_MAX_DRIFT and path > ZONE_MIN_PATH:

                zx, zy = pts_list[-1]

                around = plant_mask[max(zy - ZONE_RADIUS, 0):zy + ZONE_RADIUS,
                                    max(zx - ZONE_RADIUS, 0):zx + ZONE_RADIUS]

                if around.size == 0 or cv2.countNonZero(around) < ZONE_MIN_GREEN * around.size:
                    continue

                if not in_plant_zone(plant_zones, zx, zy):
                    plant_zones.append([zx, zy, frame_count])

                forget(fish_id)

        plant_zones = [z for z in plant_zones if frame_count - z[2] < ZONE_TTL]

        # ==========================
        # SLOW MOVERS (snails)
        # ==========================

        if not shaking and frame_count % SLOW_EVERY == 0:
            fish_mask = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(fish_mask, [d[2] for d in detections] + still.contours(), -1, 255, -1)
            fish_mask = cv2.dilate(fish_mask, kernel, iterations=3)
            slow.update(frame, blurred, plant_mask, fish_mask,
                        cv2.dilate(fast_raw, kernel, iterations=2), chronic, frame_count)

        crawling = slow.draw(display, checker, full, proc_scale, frame_count)
        species_now["snail"] += crawling
        visible += crawling

        # ==========================
        # STILL FISH (resting plecos and corydoras)
        # ==========================

        if not shaking and checker is not None and checker.active():

            if tank["top"] is not None and frame_count > WARMUP_FRAMES and frame_count % STILL_SCAN_EVERY == 0:
                busy = np.zeros(mask.shape, np.uint8)
                cv2.drawContours(busy, [d[2] for d in detections] + still.contours()
                                 + [s["contour"] for s in slow.snails.values() if s["confirmed"]], -1, 255, -1)
                busy = cv2.dilate(busy, kernel, iterations=3)
                busy[chronic > SNAIL_MAX_CHRONIC] = 255
                still.scan(gray, lab, plant_mask, busy, tank["top"], tank["bottom"], frame_count, checker)

            still.check_candidates(frame, full, proc_scale, frame_count, checker)

        for name, n in still.draw(display, checker, full, proc_scale, frame_count).items():
            species_now[name] += n
            visible += n

        if checker is not None:
            draw_zooms(display, zooms, checker)

        # ==========================
        # DISPLAY
        # ==========================

        if show_debug:
            for (x, y, w, h, why) in rejected:
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 1)
                cv2.putText(display, why, (x, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

            for zx, zy, _ in plant_zones:
                cv2.circle(display, (zx, zy), ZONE_RADIUS, (0, 140, 255), 1)

        if not shaking:
            fish_counts.append(visible)
            for name, n in species_now.items():
                species_totals[name] += n

        # corydoras line
        by = bottom["y"]
        for x0 in range(0, display.shape[1], 20):
            cv2.line(display, (x0, by), (x0 + 10, by), SPECIES_COLORS["corydoras"], 1)
        cv2.putText(display, "corydoras below (click to move)", (10, by - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, SPECIES_COLORS["corydoras"], 1)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
        last_time = now

        if live:                          # snapshot and snail timing follow the rate we really run at
            src_fps = slow.fps = still.fps = max(fps, 1.0)

        status = "camera moving - relearning" if shaking else f"fish:{visible}"
        if checker is not None:
            status += f"  {checker.status}"

        cv2.putText(display,
                    f"{status}  zones:{len(plant_zones)}  "
                    f"plant-filter:{'ON' if plant_suppress else 'OFF'}  fps:{fps:.0f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if not shaking:
            tx = 10
            for name, n in species_now.items():
                label = f"{name}:{n}"
                cv2.putText(display, label, (tx, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            SPECIES_COLORS[name], 2)
                tx += 20 + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]

        mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        if show_debug:
            mask_view[plant_mask > 0] = (0, 90, 0)
            mask_view[mask > 0] = (255, 255, 255)

        output = np.hstack((display, mask_view))
        bottom["scale"] = 1.0

        if output.shape[1] > DISPLAY_MAX_WIDTH:
            scale = DISPLAY_MAX_WIDTH / output.shape[1]
            output = cv2.resize(output, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            bottom["scale"] = scale

        if args.save:
            if writer is None:
                out_fps = src_fps
                record_start = now
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         out_fps, (output.shape[1], output.shape[0]))
                if not writer.isOpened():
                    print(f"ERROR: Could not write video to {args.save}")
                    break

            # live, the loop's speed varies: repeat or skip frames so the video plays in real time
            due = int((now - record_start) * out_fps) + 1 if live else written + 1
            for _ in range(due - written):
                writer.write(output)
            written = max(written, due)

        if args.headless:
            continue

        if live and now - last_shown < 1.0 / DISPLAY_FPS:
            continue

        last_shown = now
        cv2.imshow("Fish Tracker", output)

        # ==========================
        # KEYS
        # ==========================

        key = cv2.waitKey(1) & 0xFF

        # closed with the window's red button (imshow would just open a new window, without the mouse)
        try:
            if cv2.getWindowProperty("Fish Tracker", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:                 # how macOS answers for a window that's gone
            break

        if key == ord("q"):
            break

        elif key == ord("d"):
            show_debug = not show_debug

        elif key == ord("p"):
            plant_suppress = not plant_suppress

        elif key == ord("b"):
            want_reset = True

    # ==========================
    # CLEAN UP
    # ==========================

    cap.release()

    if writer is not None:
        writer.release()

    if not args.headless:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if fish_counts:
        print(f"frames: {len(fish_counts)}  avg fish/frame: {np.mean(fish_counts):.1f}  "
              f"p10-p90: {np.percentile(fish_counts, 10):.0f}-{np.percentile(fish_counts, 90):.0f}  "
              f"fish IDs: {len(confirmed_ids)}")
        print("avg per frame by species: " + "  ".join(
            f"{name}:{species_totals[name] / len(fish_counts):.1f}" for name in SPECIES_COLORS))

        # how many distinct IDs ended up with each label (final_species holds the last label
        # each confirmed ID was drawn with, so these add up to the ID count above)
        per_id = defaultdict(int)
        for name in final_species.values():
            per_id[name] += 1
        print("distinct IDs by species: " + "  ".join(
            f"{name}:{per_id[name]}" for name in SPECIES_COLORS if per_id[name]))


# ==========================================================================================
# FISH HEALTH TRACKER | PART 03 of 16 | SNAPSHOT VERIFIER
# ==========================================================================================
# Snapshot verifier: zoomed-in crops of tracked objects -> fish / shrimp / snail / plant / background.
#
# CLIP (ViT-B/32, trained on internet images) turns each crop into an embedding, and a small
# classifier trained by train-verifier on freshwater photos/videos + your own tank decides.

MODEL_PATH = os.path.join(MODELS, "verifier.pkl")
BOTTOM_MODEL_PATH = os.path.join(MODELS, "bottom.pkl")   # pleco / corydoras / other_fish / not_fish
CLASSES = ["fish", "shrimp", "snail", "plant", "background"]


def load_model(path):
    """The trained file if there is one (your latest training), otherwise the copy in PART 15."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    packed = EMBEDDED_MODELS.get(os.path.basename(path))
    return pickle.loads(zlib.decompress(base64.b64decode(packed))) if packed else None


class Embedder:
    """CLIP image embeddings (L2-normalised)."""

    def __init__(self):
        import open_clip
        import torch

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model = self.model.to(self.device).eval()

    def __call__(self, crops_bgr, batch=64):
        from PIL import Image

        out = []

        for i in range(0, len(crops_bgr), batch):
            imgs = [self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                    for c in crops_bgr[i:i + batch]]
            with self.torch.no_grad():
                feats = self.model.encode_image(self.torch.stack(imgs).to(self.device)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            out.append(feats.cpu().numpy())

        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


class Verifier:
    """Loads the trained classifier. predict(crops) -> list of (label, confidence)."""

    def __init__(self, path=MODEL_PATH, bottom_path=BOTTOM_MODEL_PATH):
        self.clf = load_model(path)
        if self.clf is None:
            raise FileNotFoundError(path)
        self.bottom = load_model(bottom_path)
        self.embed = Embedder()

    def check(self, crops_bgr):
        """Several crops of ONE object -> (label, confidence, kind, kind confidence), their
        probabilities averaged. kind is pleco / corydoras / other_fish / not_fish, or None
        without a pleco / corydoras model."""
        feats = self.embed(crops_bgr)
        probs = self.clf.predict_proba(feats).mean(0)
        label, conf = self.clf.classes_[probs.argmax()], float(probs.max())
        if self.bottom is None:
            return label, conf, None, 0.0
        probs = self.bottom.predict_proba(feats).mean(0)
        return label, conf, self.bottom.classes_[probs.argmax()], float(probs.max())

    def predict(self, crops_bgr):
        if not crops_bgr:
            return []
        probs = self.clf.predict_proba(self.embed(crops_bgr))
        return [(self.clf.classes_[i], float(p[i])) for p, i in zip(probs, probs.argmax(1))]


# ==========================================================================================
# FISH HEALTH TRACKER | PART 04 of 16 | SCREENSHOT LABELLING (label)
# ==========================================================================================
# Build a small fish-species image dataset from a few screenshots.
#
# Click Run: pick one or more screenshots, type the species shown in each, and every
# screenshot is turned into 20 filtered / cropped variations saved as
#
#     fish_dataset/<species>/<screenshot>_<variation>.jpg
#
# plus fish_dataset/labels.csv listing every image and its species.

OUTPUT_DIR = SCREENSHOTS
IMAGE_SIZE = 224  # same size the fish verifier trains on


def clean_name(text):
    """Turn 'Blue Discus!' into 'blue_discus' so it is safe as a folder name."""
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def choose_screenshots(root):
    """Open a file picker so the user can select one or more screenshots."""
    return root.tk.splitlist(filedialog.askopenfilenames(
        parent=root,
        title="Choose fish screenshots",
        initialdir=os.path.join(DATA, "screenshots"),
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.gif *.webp *.tif *.tiff")],
    ))


def ask_species(root, path):
    """Ask which species a screenshot shows (defaults to its file name)."""
    default = os.path.splitext(os.path.basename(path))[0]
    answer = simpledialog.askstring(
        "Species", f"Which fish species is in\n{os.path.basename(path)}?",
        initialvalue=default, parent=root,
    )
    return clean_name(answer) if answer else None


def crop_fraction(img, left, top, right, bottom):
    """Crop using fractions of the width/height (0.0 - 1.0)."""
    w, h = img.size
    return img.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))


def add_noise(img, amount=0.15):
    """Blend in random grain, like a noisy camera."""
    noise = Image.effect_noise(img.size, 60).convert("RGB")
    return Image.blend(img, noise, amount)


def tint(img, r, g, b):
    """Scale each colour channel, e.g. extra blue/green for murky water."""
    red, green, blue = img.split()
    return Image.merge("RGB", (
        red.point(lambda v: min(255, int(v * r))),
        green.point(lambda v: min(255, int(v * g))),
        blue.point(lambda v: min(255, int(v * b))),
    ))


# 20 different filter / crop combinations. They stay realistic (lighting, water colour,
# blur, framing) so the fish still looks like the same species.
VARIATIONS = {
    "01_original": lambda img: img,
    "02_mirror": lambda img: ImageOps.mirror(img),
    # rotate, then trim the edges so no black corners are left
    "03_rotate_left": lambda img: crop_fraction(img.rotate(15), 0.1, 0.1, 0.9, 0.9),
    "04_rotate_right": lambda img: crop_fraction(img.rotate(-15), 0.1, 0.1, 0.9, 0.9),
    "05_bright": lambda img: ImageEnhance.Brightness(img).enhance(1.4),
    "06_dark": lambda img: ImageEnhance.Brightness(img).enhance(0.6),
    "07_high_contrast": lambda img: ImageEnhance.Contrast(img).enhance(1.6),
    "08_low_contrast": lambda img: ImageEnhance.Contrast(img).enhance(0.6),
    "09_saturated": lambda img: ImageEnhance.Color(img).enhance(1.8),
    "10_faded_color": lambda img: ImageEnhance.Color(img).enhance(0.4),
    "11_grayscale": lambda img: ImageOps.grayscale(img).convert("RGB"),
    "12_blur": lambda img: img.filter(ImageFilter.GaussianBlur(radius=2)),
    "13_sharpen": lambda img: img.filter(ImageFilter.SHARPEN),
    "14_noise": lambda img: add_noise(img),
    "15_blue_water": lambda img: tint(img, 0.8, 0.95, 1.25),
    "16_green_water": lambda img: tint(img, 0.85, 1.2, 0.9),
    "17_crop_center_zoom": lambda img: crop_fraction(img, 0.15, 0.15, 0.85, 0.85),
    "18_crop_left": lambda img: crop_fraction(img, 0.0, 0.1, 0.8, 0.9),
    "19_crop_right": lambda img: crop_fraction(img, 0.2, 0.1, 1.0, 0.9),
    "20_crop_zoom_blur": lambda img: crop_fraction(img, 0.2, 0.2, 0.8, 0.8).filter(
        ImageFilter.GaussianBlur(radius=1.5)
    ),
}


def fht_label():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    # 1. Pick the screenshots (command-line paths if given, otherwise a file picker)
    paths = sys.argv[1:] or choose_screenshots(root)
    if not paths:
        sys.exit("No screenshots selected.")

    # 2. Label each screenshot with its species
    labelled = []
    for path in paths:
        if not os.path.isfile(path):
            print(f"Skipping missing file: {path}")
            continue
        species = ask_species(root, path)
        if not species:
            print(f"Skipping {os.path.basename(path)} (no species given)")
            continue
        labelled.append((path, species))
    root.destroy()

    if not labelled:
        sys.exit("Nothing to do.")

    # 3. Make the variations and record them in labels.csv
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    labels_path = os.path.join(OUTPUT_DIR, "labels.csv")
    new_file = not os.path.exists(labels_path)
    total = 0

    with open(labels_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["image", "species", "source", "variation"])

        for path, species in labelled:
            img = Image.open(path).convert("RGB")
            img = ImageOps.fit(img, (min(img.size),) * 2)  # square it once, centred on the fish
            stem = clean_name(os.path.splitext(os.path.basename(path))[0])
            species_dir = os.path.join(OUTPUT_DIR, species)
            os.makedirs(species_dir, exist_ok=True)

            for name, transform in VARIATIONS.items():
                result = transform(img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
                out_path = os.path.join(species_dir, f"{stem}_{name}.jpg")
                result.save(out_path, quality=95)
                writer.writerow([os.path.relpath(out_path, OUTPUT_DIR), species,
                                 os.path.basename(path), name])
                total += 1

            print(f"{os.path.basename(path)} -> {species}: {len(VARIATIONS)} images")

    print(f"Success! {total} images saved in '{OUTPUT_DIR}/' (labels in labels.csv)")


# ==========================================================================================
# FISH HEALTH TRACKER | PART 05 of 16 | SPECIES DATASET (build-species)
# ==========================================================================================
# Build a fish-SPECIES image dataset from the tracker snapshots + the label command screenshots,
# augmented with the label command's 20 filter / crop variations.
#
#     python fish_health_tracker.py build-species
#
# Sources
#   1. data/snapshots/**/index.csv          zoomed-in crops the tracker took of your tank, labelled
#                                          with the species the tracker called each fish
#   2. data/screenshots/fish_dataset/labels.csv  screenshots you labelled with the label command (e.g. discus)
#
# Hand corrections from review (species_corrections.csv) override the tracker and skip the
# filters below; fish you marked "not a fish" are dropped.
#
# The tracker's labels are rules (colour, size, position), so only the trustworthy ones are kept:
#   - one label per TRACK (a fish followed over time), by majority vote over all its snapshots,
#     and only if at least --min-agree of them agree
#   - only tracks that really swam (hits / travel, same thresholds train-verifier uses for "fish")
#   - no snapshot the verifier called background / plant / shrimp / snail
#   - "fish" (tracker couldn't tell), shrimp and snail are not species and are left out
#
# Splitting happens BEFORE augmenting, by blocks of time, so the same fish (or a mirrored copy of the
# same picture) never ends up in both train and test. Only train is augmented (20 variations each);
# val / test stay as the plain original so scores reflect real snapshots.
#
# Output (--out, default data/species):
#   <split>/<species>/<name>_<variation>.jpg
#   labels.csv     image, species, split, variation, origin, group, source, track, checked

BUILD_DOC = '\nBuild a fish-SPECIES image dataset from the tracker snapshots + the label command screenshots,\naugmented with the label command\'s 20 filter / crop variations.\n\n    python fish_health_tracker.py build-species\n\nSources\n  1. data/snapshots/**/index.csv          zoomed-in crops the tracker took of your tank, labelled\n                                         with the species the tracker called each fish\n  2. data/screenshots/fish_dataset/labels.csv  screenshots you labelled with the label command (e.g. discus)\n\nHand corrections from review (species_corrections.csv) override the tracker and skip the\nfilters below; fish you marked "not a fish" are dropped.\n\nThe tracker\'s labels are rules (colour, size, position), so only the trustworthy ones are kept:\n  - one label per TRACK (a fish followed over time), by majority vote over all its snapshots,\n    and only if at least --min-agree of them agree\n  - only tracks that really swam (hits / travel, same thresholds train-verifier uses for "fish")\n  - no snapshot the verifier called background / plant / shrimp / snail\n  - "fish" (tracker couldn\'t tell), shrimp and snail are not species and are left out\n\nSplitting happens BEFORE augmenting, by blocks of time, so the same fish (or a mirrored copy of the\nsame picture) never ends up in both train and test. Only train is augmented (20 variations each);\nval / test stay as the plain original so scores reflect real snapshots.\n\nOutput (--out, default data/species):\n  <split>/<species>/<name>_<variation>.jpg\n  labels.csv     image, species, split, variation, origin, group, source, track, checked\n'

# what the tracker can call a fish; "fish" (no rule matched), shrimp and snail are not species
TRACKER_SPECIES = [s for s in SPECIES_COLORS if s not in ("fish", "shrimp", "snail", "pleco")]
BAD_VERDICTS = {"background", "plant", "shrimp", "snail"}   # verifier says it isn't a fish
RUN_RESTART = 600     # frame counter dropping by more than this = the tracker was restarted
NOT_FISH = "not_fish"


def load_corrections(path):
    """track -> species you picked in review (or NOT_FISH)."""
    if not os.path.exists(path):
        return {}
    return {row["track"]: row["species"] for row in csv.DictReader(open(path, newline=""))}


def stable(text, seed):
    """Same number for the same text on every run, so splits and caps don't reshuffle on rebuild."""
    return int(hashlib.md5(f"{seed}:{text}".encode()).hexdigest(), 16)


def read_tracker_rows(index_path):
    """index.csv rows, each tagged with which tracker run it came from (IDs restart every run)."""
    rows, run, prev = [], 0, 0
    folder = os.path.dirname(index_path)
    with open(index_path, newline="") as fh:
        log = list(csv.DictReader(fh))
    for row in log:
        frame = int(row["frame"])
        if frame < prev - RUN_RESTART:
            run += 1
        prev = frame
        row["path"] = os.path.join(folder, row["file"])
        row["run"] = f"{os.path.relpath(folder, ROOT)}#run{run}"
        rows.append(row)
    return rows


def tracker_items(snapshot_dir, args, corrections):
    """(path, species, group, track, checked) for every snapshot kept, plus a tally of what was dropped."""
    tracks = defaultdict(list)
    for index in sorted(glob.glob(os.path.join(snapshot_dir, "**", "index.csv"), recursive=True)):
        for row in read_tracker_rows(index):
            if row["key"].startswith("F"):                 # S = slow-layer (snail) tracks
                tracks[(row["run"], row["key"])].append(row)

    items, dropped = [], Counter()

    for (run, key), rows in sorted(tracks.items()):
        species, votes = Counter(r["tracker_label"] for r in rows).most_common(1)[0]
        track = f"{run}/{key}"
        fixed = corrections.get(track)

        if fixed == NOT_FISH:
            dropped["track: you marked it not a fish"] += 1
            continue
        if fixed:
            pass                                           # you looked at it: no rule overrides that
        elif species not in TRACKER_SPECIES:
            dropped["track: no species (" + species + ")"] += 1
            continue
        if votes < args.min_agree * len(rows):
            dropped["track: tracker unsure of species"] += 1
            continue
        if max(int(r["hits"] or 0) for r in rows) < args.min_hits or \
                max(float(r["travel"] or 0) for r in rows) < args.min_travel:
            dropped["track: too short / didn't swim"] += 1
            continue

        good = [r for r in rows if r["tracker_label"] == species and r["verdict"] not in BAD_VERDICTS]
        if not good:
            dropped["track: no usable snapshot"] += 1
            continue
        good = [r for r in good if os.path.isfile(r["path"])]
        if not good:
            dropped["track: snapshot images not in this copy"] += 1      # the repo ships only the ones used
            continue

        # consecutive snapshots of one fish are near-duplicates: keep a few, spread over the track
        # (picked from the tracker's label even when corrected: these are the snapshots you reviewed)
        good.sort(key=lambda r: int(r["frame"]))
        if len(good) > args.per_track:
            step = len(good) / args.per_track
            good = [good[int(i * step)] for i in range(args.per_track)]

        # the whole track goes in the time block it started in, so one fish is never split
        block = int(rows[0]["frame"]) // args.block_frames
        for r in good:
            items.append((r["path"], clean_name(fixed or species), f"{run}@{block}", track, bool(fixed)))

    return items, dropped


def screenshot_items(labels_csv):
    """Originals of the screenshots labelled with the label command (its 01_original variation of each)."""
    items = []
    if not os.path.exists(labels_csv):
        return items
    root = os.path.dirname(labels_csv)
    for row in csv.DictReader(open(labels_csv, newline="")):
        if row["variation"] == "01_original":
            path = os.path.join(root, row["image"])
            if os.path.isfile(path):
                items.append((path, clean_name(row["species"]),
                              "screenshot:" + row["source"], row["source"], True))
    return items


def dedupe(items):
    """Drop byte-identical images (the same snapshot copied into two folders)."""
    seen, out = set(), []
    for item in items:
        with open(item[0], "rb") as fh:
            digest = hashlib.md5(fh.read()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            out.append(item)
    return out


def cap_per_species(items, cap, seed):
    """Keep at most `cap` images per species: hand-checked ones first, the rest in a fixed random order."""
    by_species = defaultdict(list)
    for item in items:
        by_species[item[1]].append(item)
    out = []
    for species in sorted(by_species):
        group = sorted(by_species[species], key=lambda it: (not it[4], stable(it[0], seed)))
        out += group[:cap] if cap else group
    return out


def split_groups(items, val, test, seed):
    """group -> 'train' / 'val' / 'test'. Whole groups move together, so nothing leaks. Decided by a
    hash of the group's name, so a fish stays in the same split however the rest of the data changes."""
    split = {}
    for g in {it[2] for it in items}:
        u = stable(g, seed) % 10000 / 10000
        split[g] = "test" if u < test else "val" if u < test + val else "train"

    # a species seen in only one group (a single screenshot) can't be held out: train on it
    groups_of = defaultdict(set)
    for _, species, g, _, _ in items:
        groups_of[species].add(g)
    for species, gs in groups_of.items():
        if len(gs) == 1:
            split[next(iter(gs))] = "train"
    return split


def fht_build_species():
    parser = argparse.ArgumentParser(description=BUILD_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshots", default=SNAPSHOT_DIR, help="the tracker snapshot folder")
    parser.add_argument("--screenshots", default=os.path.join(SCREENSHOTS, "labels.csv"),
                        help="labels.csv written by the label command")
    parser.add_argument("--out", default=SPECIES_DATA)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset in --out")
    parser.add_argument("--min-agree", type=float, default=0.8, help="share of a track's labels that must agree")
    parser.add_argument("--min-hits", type=int, default=15, help="frames a track must have been seen")
    parser.add_argument("--min-travel", type=float, default=40, help="px a track must have swum")
    parser.add_argument("--per-track", type=int, default=3, help="max snapshots kept per tracked fish")
    parser.add_argument("--per-species", type=int, default=1000, help="max source images per species (0 = all)")
    parser.add_argument("--block-frames", type=int, default=3600, help="frames per time block for splitting")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--corrections", default=CORRECTIONS, help="hand labels from review")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)        # the label command's noise variation uses PIL's own RNG; this covers the rest

    # ---------- output folder ----------
    labels_path = os.path.join(args.out, "labels.csv")
    if os.path.exists(args.out) and os.listdir(args.out):
        if not args.overwrite:
            sys.exit(f"{args.out} already has files. Pass --overwrite to rebuild it.")
        if not os.path.exists(labels_path):
            sys.exit(f"{args.out} doesn't look like a dataset this script made; not deleting it.")
        shutil.rmtree(args.out)
    os.makedirs(args.out)

    # ---------- gather ----------
    corrections = load_corrections(args.corrections)
    snaps, dropped = tracker_items(args.snapshots, args, corrections)
    shots = screenshot_items(args.screenshots)
    items = cap_per_species(dedupe(snaps + shots), args.per_species, args.seed)
    if not items:
        sys.exit("No labelled images found.")

    split = split_groups(items, args.val, args.test, args.seed)

    # ---------- write: train gets all 20 the label command variations, val/test only the original ----------
    counts = Counter()
    used_names = set()

    with open(labels_path, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["image", "species", "split", "variation", "origin", "group", "source", "track", "checked"])

        for n, (path, species, group, source, checked) in enumerate(items, 1):
            part = split[group]
            origin = "screenshot" if group.startswith("screenshot:") else "tracker"
            folder = os.path.join(args.out, part, species)
            os.makedirs(folder, exist_ok=True)

            stem = clean_name(source + "_" + os.path.splitext(os.path.basename(path))[0])
            while stem in used_names:
                stem += "_x"
            used_names.add(stem)

            img = Image.open(path).convert("RGB")
            img = ImageOps.fit(img, (min(img.size),) * 2)        # square, as the label command does

            variations = VARIATIONS if part == "train" else {"01_original": VARIATIONS["01_original"]}
            for name, transform in variations.items():
                result = transform(img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
                out_path = os.path.join(folder, f"{stem}_{name}.jpg")
                result.save(out_path, quality=95)
                out.writerow([os.path.relpath(out_path, args.out), species, part, name, origin, group,
                              os.path.relpath(path, ROOT),
                              source, "yes" if checked else "no"])
                counts[(part, species)] += 1

            if n % 500 == 0:
                print(f"  {n}/{len(items)} source images done")

    # ---------- report ----------
    print("\ndropped tracker tracks:")
    for why, n in dropped.most_common():
        print(f"  {why}: {n}")

    sources = Counter((split[g], s) for _, s, g, _, _ in items)
    species_list = sorted({s for _, s, _, _, _ in items})
    print(f"\nhand corrections loaded: {len(corrections)}  "
          f"hand-checked source images used: {sum(1 for it in items if it[4] and not it[2].startswith('screenshot:'))}")
    print(f"\n{'species':<12}{'train src':>10}{'train imgs':>11}{'val':>6}{'test':>6}")
    for s in species_list:
        print(f"{s:<12}{sources[('train', s)]:>10}{counts[('train', s)]:>11}"
              f"{counts[('val', s)]:>6}{counts[('test', s)]:>6}")
        if not counts[("test", s)]:
            print(f"  ! {s}: no test images (too few separate sources) - its accuracy can't be measured")

    print(f"\nSuccess! {sum(counts.values())} images in '{args.out}/' (labels in labels.csv)")


# ==========================================================================================
# FISH HEALTH TRACKER | PART 06 of 16 | HEALTH SCREEN (health)
# ==========================================================================================
# Behavioural health screen for the tank, from what the tracker logged.
#
#     python fish_health_tracker.py health                 # -> results/health_report.md (+ two CSVs)
#
# Sick fish usually show it in how they move before anything is visible on the body. This looks for
# the warning signs aquarists watch for, compared with each species' own normal behaviour in your tank:
#
#   lethargic         a fish moving far less than others of its species
#   hanging at top    a fish staying near the surface and barely moving (often low oxygen /
#                     gill trouble; whole groups doing it points at the water, not one fish)
#   low tank activity a 10-minute stretch where the whole tank moves much less than usual
#                     (water quality, temperature - or simply lights out)
#
# Corydoras and plecos are never judged, and never used to set another species' normal: resting on
# or grazing along the bottom for long stretches is ordinary for them, not a sign of anything.
#
# This is a SCREEN, not a diagnosis. It has not been validated on fish known to be sick (none were
# observed during recording), and tracker mistakes - a fish swapping IDs, a plant counted as a fish -
# produce flags too. A flag means "go and look at this fish", nothing more.
#
# How speed is measured: the tracker snapshots each tracked fish every few seconds and logs its
# box. Consecutive boxes give distance moved; dividing by the fish's own length gives body lengths
# per second (BL/s), so near and far fish compare fairly.

HEALTH_DOC = '\nBehavioural health screen for the tank, from what the tracker logged.\n\n    python fish_health_tracker.py health                 # -> results/health_report.md (+ two CSVs)\n\nSick fish usually show it in how they move before anything is visible on the body. This looks for\nthe warning signs aquarists watch for, compared with each species\' own normal behaviour in your tank:\n\n  lethargic         a fish moving far less than others of its species\n  hanging at top    a fish staying near the surface and barely moving (often low oxygen /\n                    gill trouble; whole groups doing it points at the water, not one fish)\n  low tank activity a 10-minute stretch where the whole tank moves much less than usual\n                    (water quality, temperature - or simply lights out)\n\nCorydoras and plecos are never judged, and never used to set another species\' normal: resting on\nor grazing along the bottom for long stretches is ordinary for them, not a sign of anything.\n\nThis is a SCREEN, not a diagnosis. It has not been validated on fish known to be sick (none were\nobserved during recording), and tracker mistakes - a fish swapping IDs, a plant counted as a fish -\nproduce flags too. A flag means "go and look at this fish", nothing more.\n\nHow speed is measured: the tracker snapshots each tracked fish every few seconds and logs its\nbox. Consecutive boxes give distance moved; dividing by the fish\'s own length gives body lengths\nper second (BL/s), so near and far fish compare fairly.\n'

FPS = 17.0             # frames per second the tracker processed live: the Oct 8 recording logged
                       # 272,330 frames in 4 h 26 min. Use the video's own fps (--fps) for recordings.
MAX_GAP = 300          # frames: a longer gap between two snapshots of a fish isn't one smooth move
MIN_SPEEDS = 4         # speed measurements a fish needs before it is judged
MIN_SECONDS = 60       # ... spread over at least this long
LETHARGY_FRAC = 0.25   # lethargic: median speed under this share of its species' normal
SURFACE_FRAC = 0.12    # "near the surface": centre in the top 12% of the picture
SURFACE_SLOW = 0.50    # ... and moving under half its species' normal
WINDOW_SECONDS = 600   # tank activity is compared in 10-minute stretches
LOW_ACTIVITY = 0.50    # a stretch under half the tank's usual activity is flagged
HEALTH_EXCLUDE = {"corydoras", "pleco"}   # bottom dwellers: never judged, never used as anyone
                                          # else's baseline. (pleco is already outside TRACKER_SPECIES;
                                          # listed here too so this stays correct if that ever changes.)


def median(values):
    return statistics.median(values) if values else 0.0


def health_load_tracks(index_files):
    """track -> dict(species, samples=[(frame, cx, cy, length)], height of that recording)."""
    tracks = {}
    for index in index_files:
        rows = read_tracker_rows(index)
        height = defaultdict(int)                        # picture height per run, from the lowest box
        for r in rows:
            height[r["run"]] = max(height[r["run"]], int(r["y"]) + int(r["h"]))
        by_track = defaultdict(list)
        for r in rows:
            if r["key"].startswith("F"):
                by_track[(r["run"], r["key"])].append(r)
        for (run, key), rs in by_track.items():
            species = Counter(r["tracker_label"] for r in rs).most_common(1)[0][0]
            if species not in TRACKER_SPECIES or species in HEALTH_EXCLUDE:
                continue
            rs.sort(key=lambda r: int(r["frame"]))
            samples = [(int(r["frame"]), int(r["x"]) + int(r["w"]) / 2, int(r["y"]) + int(r["h"]) / 2,
                        max(int(r["w"]), int(r["h"]))) for r in rs]
            tracks[f"{run}/{key}"] = dict(species=species, samples=samples, height=height[run], run=run,
                                          snapshot=os.path.relpath(rs[len(rs) // 2]["path"], ROOT))
    return tracks


def speeds(samples, fps):
    """[(frame, body lengths per second)] between consecutive snapshots of one fish."""
    length = median([s[3] for s in samples]) or 1
    out = []
    for (f0, x0, y0, _), (f1, x1, y1, _) in zip(samples, samples[1:]):
        if 0 < f1 - f0 <= MAX_GAP:
            px_per_frame = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / (f1 - f0)
            out.append((f1, px_per_frame * fps / length))
    return out


def fht_health():
    parser = argparse.ArgumentParser(description=HEALTH_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", nargs="+", default=[os.path.join(SNAPSHOTS, "index.csv")],
                        help="tracker log(s); the default is the live recording (clips have their own fps)")
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--out", default=RESULTS)
    args = parser.parse_args()

    tracks = health_load_tracks(args.index)

    # ---------- each fish ----------
    judged = {}
    for tid, t in tracks.items():
        sp = speeds(t["samples"], args.fps)
        seconds = (t["samples"][-1][0] - t["samples"][0][0]) / args.fps
        t["speeds"] = sp
        if len(sp) >= MIN_SPEEDS and seconds >= MIN_SECONDS:
            t["seconds"] = seconds
            t["speed"] = median([v for _, v in sp])
            t["top"] = median([s[2] for s in t["samples"]]) / max(t["height"], 1)
            judged[tid] = t

    normal = {s: median([t["speed"] for t in judged.values() if t["species"] == s]) for s in TRACKER_SPECIES}

    flags = []
    for tid, t in judged.items():
        base = normal[t["species"]]
        if not base:
            continue
        rel = t["speed"] / base
        if rel < LETHARGY_FRAC:
            flags.append((tid, t, "lethargic", rel))
        elif t["top"] < SURFACE_FRAC and rel < SURFACE_SLOW:
            flags.append((tid, t, "hanging at top", rel))

    # ---------- the whole tank over time ----------
    window = int(WINDOW_SECONDS * args.fps)
    per_window = defaultdict(list)
    fish_in_window = defaultdict(set)
    for tid, t in tracks.items():
        for frame, v in t["speeds"]:
            per_window[(t["run"], frame // window)].append(v)
        for frame, *_ in t["samples"]:
            fish_in_window[(t["run"], frame // window)].add(tid)
    usual = {run: median([median(v) for (r, _), v in per_window.items() if r == run])
             for run in {r for r, _ in per_window}}
    windows = []
    for (run, w), v in sorted(per_window.items()):
        if len(v) < 20:                                   # too few measurements to say anything
            continue
        rel = median(v) / usual[run] if usual[run] else 0
        windows.append(dict(run=run, start_min=round(w * WINDOW_SECONDS / 60), activity=rel,
                            speed=median(v), fish=len(fish_in_window[(run, w)]), low=rel < LOW_ACTIVITY))

    # ---------- write ----------
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "health_tracks.csv"), "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["track", "species", "seconds_tracked", "median_speed_bl_s", "vs_species_normal",
                      "height_in_frame", "flag", "example_snapshot"])
        flagged = {tid: why for tid, _, why, _ in flags}
        for tid, t in sorted(judged.items()):
            out.writerow([tid, t["species"], f"{t['seconds']:.0f}", f"{t['speed']:.3f}",
                          f"{t['speed'] / normal[t['species']]:.2f}" if normal[t["species"]] else "",
                          f"{t['top']:.2f}", flagged.get(tid, ""), t["snapshot"]])

    with open(os.path.join(args.out, "health_windows.csv"), "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["run", "start_minute", "median_speed_bl_s", "vs_usual", "track_ids_seen", "flag"])
        for w in windows:
            out.writerow([w["run"], w["start_min"], f"{w['speed']:.3f}", f"{w['activity']:.2f}", w["fish"],
                          "low tank activity" if w["low"] else ""])

    lines = ["# Tank health screen", "",
             "Generated by `fish_health_tracker.py health` from the tracker's snapshot log. "
             "**A screen, not a diagnosis:** a flag means *go and look at this fish*. "
             "Not validated on fish known to be sick.", "",
             "- Corydoras and plecos are excluded from this screen entirely: resting on or grazing "
             "along the bottom for long stretches is normal for them, not a warning sign.",
             f"- Fish tracks with enough data to judge: **{len(judged)}** (of {len(tracks)} species-labelled tracks)",
             f"- Flagged fish: **{len(flags)}** "
             f"({sum(1 for f in flags if f[2] == 'lethargic')} lethargic, "
             f"{sum(1 for f in flags if f[2] == 'hanging at top')} hanging at the top)",
             f"- 10-minute stretches checked: **{len(windows)}**, low whole-tank activity in "
             f"**{sum(w['low'] for w in windows)}**", "",
             "## Normal swimming speed per species (this tank)", "",
             "| species | fish judged | median speed (body lengths/s) |", "|---|---|---|"]
    for s in TRACKER_SPECIES:
        n = sum(1 for t in judged.values() if t["species"] == s)
        if n:
            lines.append(f"| {s} | {n} | {normal[s]:.2f} |")
    lines += ["", "## Flagged fish (slowest first, up to 25)", "",
              "| track | species | flag | speed vs species normal | minutes tracked | snapshot |",
              "|---|---|---|---|---|---|"]
    for tid, t, why, rel in sorted(flags, key=lambda f: f[3])[:25]:
        snap = t["snapshot"]
        shown = f"[view]({os.path.relpath(os.path.join(ROOT, snap), os.path.join(ROOT, 'results'))})" \
            if os.path.exists(os.path.join(ROOT, snap)) else "not in repo"
        lines.append(f"| `{tid}` | {t['species']} | {why} | {rel:.0%} | {t['seconds'] / 60:.1f} | {shown} |")
    lines += ["", "## Whole-tank activity by 10-minute stretch", "",
              "| recording | start (min) | activity vs usual | track IDs seen* | flag |", "|---|---|---|---|---|"]
    for w in windows:
        lines.append(f"| {w['run']} | {w['start_min']} | {w['activity']:.0%} | {w['fish']} | "
                     f"{'**low**' if w['low'] else ''} |")
    lines += ["", "## Limits", "",
              "- Speeds come from snapshots a few seconds apart, so short bursts are missed.",
              "- When the tracker swaps two fish's IDs, one track can look like a very fast or very "
              "slow fish.",
              "- The tracker calls anything near the bottom a corydoras, so a sick fish resting on the "
              "bottom shows up as a slow corydoras rather than as its own species.",
              "- Low whole-tank activity late in a recording can simply be the lights going off.",
              "- \\* *Track IDs seen* counts tracker IDs, not fish: the tracker gives a fish a new ID "
              "each time it loses it behind a plant, so this is far higher than the number of fish.", ""]
    with open(os.path.join(args.out, "health_report.md"), "w") as fh:
        fh.write("\n".join(lines))

    print(f"judged {len(judged)} fish, flagged {len(flags)}; "
          f"{sum(w['low'] for w in windows)} of {len(windows)} stretches low -> {args.out}/health_report.md")


# ==========================================================================================
# FISH HEALTH TRACKER | PART 07 of 16 | LABEL REVIEW (review)
# ==========================================================================================
# Hand-check the species labels in the dataset build-species made.
#
#     python fish_health_tracker.py review
#
# One tracked fish at a time: its snapshots and the species the tracker gave it.
#   1-9          it's this species (number next to each button)
#   Enter/Space  the label shown is right
#   o            other species (type its name)
#   x            not a fish / can't tell what it is (left out of the dataset)
#   s            skip for now
#   u            undo the last answer
#   q / Esc      quit (every answer is already saved)
#
# Answers go to data/species_corrections.csv. Test fish come first, then val, then train: a hand-checked
# test set is what makes the trainer's score mean something. Afterwards rebuild and retrain:
#
#     python fish_health_tracker.py build-species --overwrite && python fish_health_tracker.py train-species

SHOW = 280            # px each snapshot is shown at
SPLIT_ORDER = {"test": 0, "val": 1, "train": 2}


def review_load_tracks(labels_csv):
    """Tracker fish in the dataset: [(track, species, split, [snapshot paths])], test first."""
    fish = {}
    for row in csv.DictReader(open(labels_csv, newline="")):
        if row["origin"] != "tracker":
            continue
        if "track" not in row:
            sys.exit("This dataset is from an older build. Rebuild it first:\n"
                     "  python fish_health_tracker.py build-species --overwrite")
        t = fish.setdefault(row["track"], {"species": row["species"], "split": row["split"], "paths": []})
        path = os.path.join(ROOT, row["source"])
        if path not in t["paths"]:
            t["paths"].append(path)
    order = sorted(fish, key=lambda k: (SPLIT_ORDER[fish[k]["split"]], hashlib.md5(k.encode()).hexdigest()))
    return [(k, fish[k]["species"], fish[k]["split"], fish[k]["paths"]) for k in order]


def save(path, answers):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["track", "species"])
        for track, species in answers.items():
            out.writerow([track, species])
    os.replace(tmp, path)            # never leave a half-written file if the window is closed mid-save


class Reviewer:

    def __init__(self, root, tracks, answers, species, path):
        self.root, self.answers, self.species, self.path = root, answers, species, path
        self.todo = [t for t in tracks if t[0] not in answers]
        self.total = len(tracks)
        self.test_total = sum(1 for t in tracks if t[2] == "test")
        self.split_of = {t[0]: t[2] for t in tracks}
        self.history = []            # (index, track) answered this session, for undo
        self.i = 0

        root.title("Fish species review")
        self.info = tk.Label(root, font=("Helvetica", 15), justify="left", anchor="w")
        self.info.pack(fill="x", padx=12, pady=(10, 4))
        self.pics = tk.Frame(root)
        self.pics.pack(padx=12, pady=6)

        buttons = tk.Frame(root)
        buttons.pack(padx=12, pady=(4, 12))
        for n, name in enumerate(species[:9], 1):
            tk.Button(buttons, text=f"{n}  {name}", width=14,
                      command=lambda s=name: self.answer(s)).grid(row=0, column=n - 1, padx=2)
        row2 = [("Enter  label is right", self.confirm), ("o  other species", self.other),
                ("x  not a fish", lambda: self.answer(NOT_FISH)), ("s  skip", self.skip),
                ("u  undo", self.undo), ("q  quit", root.destroy)]
        for n, (text, cmd) in enumerate(row2):
            tk.Button(buttons, text=text, width=18, command=cmd).grid(row=1, column=n, padx=2, pady=4)

        for n in range(1, min(len(species), 9) + 1):
            root.bind(str(n), lambda e, s=species[n - 1]: self.answer(s))
        for key, cmd in (("<Return>", self.confirm), ("<space>", self.confirm), ("o", self.other),
                         ("x", lambda: self.answer(NOT_FISH)), ("s", self.skip), ("u", self.undo),
                         ("q", root.destroy), ("<Escape>", root.destroy)):
            root.bind(key, lambda e, c=cmd: c())

        self.show()

    def show(self):
        for child in self.pics.winfo_children():
            child.destroy()

        if self.i >= len(self.todo):
            self.info.config(text=f"All done - {len(self.answers)} fish checked. Close the window, "
                                  "then rebuild and retrain.")
            return

        track, label, part, paths = self.todo[self.i]
        test_done = sum(1 for t in self.answers if self.split_of.get(t) == "test")
        self.info.config(text=f"Tracker says:  {label.upper()}        ({part} set)\n"
                              f"checked {len(self.answers)} of {self.total}   "
                              f"(test set: {test_done} of {self.test_total})   track {track}")

        self.photos = []
        for path in paths:
            try:
                img = Image.open(path).convert("RGB").resize((SHOW, SHOW), Image.LANCZOS)
            except OSError:
                continue
            self.photos.append(ImageTk.PhotoImage(img))
            tk.Label(self.pics, image=self.photos[-1]).pack(side="left", padx=3)

    def current(self):
        return self.todo[self.i] if self.i < len(self.todo) else None

    def answer(self, species):
        item = self.current()
        if item is None:
            return
        self.answers[item[0]] = species
        save(self.path, self.answers)
        self.history.append(self.i)
        self.i += 1
        self.show()

    def confirm(self):
        item = self.current()
        if item is not None:
            self.answer(item[1])

    def other(self):
        if self.current() is None:
            return
        name = simpledialog.askstring("Other species", "Which species is it?", parent=self.root)
        if name and clean_name(name):
            self.answer(clean_name(name))

    def skip(self):
        if self.current() is not None:
            self.history.append(self.i)
            self.i += 1
            self.show()

    def undo(self):
        if not self.history:
            return
        self.i = self.history.pop()
        self.answers.pop(self.todo[self.i][0], None)     # no-op if that step was a skip
        save(self.path, self.answers)
        self.show()


def fht_review():
    parser = argparse.ArgumentParser(description="Hand-check fish species labels")
    parser.add_argument("--data", default=SPECIES_DATA)
    parser.add_argument("--corrections", default=CORRECTIONS)
    args = parser.parse_args()

    tracks = review_load_tracks(os.path.join(args.data, "labels.csv"))
    answers = load_corrections(args.corrections)
    species = sorted({t[1] for t in tracks})

    root = tk.Tk()
    Reviewer(root, tracks, answers, species, args.corrections)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.mainloop()
    print(f"{len(load_corrections(args.corrections))} fish checked, saved in {args.corrections}")


# ==========================================================================================
# FISH HEALTH TRACKER | PART 08 of 16 | TRAIN VERIFIER (train-verifier)
# ==========================================================================================
# Train the snapshot verifier (fish / shrimp / snail / plant / background).
#
# Data (see data/*_attribution.csv for licences and credits):
#   data/inat/<class>/*.jpg        Creative Commons iNaturalist photos
#   data/wiki/*.webm|ogv           freely licensed Wikimedia Commons freshwater aquarium videos
#   data/own/<clip>/index.csv      snapshots the tracker took of YOUR tank
#   data/own_frames/*.mp4          recordings of your tank (for plant + empty-water crops)
#   data/own/corrected/<class>/    snapshots YOU moved here because the model got them wrong
#
# Usage:  python fish_health_tracker.py train-verifier

PLANT_HUE = (33, 92)          # same plant colours as the tracker
OWN_FISH_MIN_TRAVEL = 40      # own-tank snapshots count as "fish" only from tracks that really swam
OWN_FISH_MIN_HITS = 15
CROPS_PER_WIKI_VIDEO = 60
OWN_STATIC_CROPS = 250        # per class (plant / background) per recording


def load(path):
    img = cv2.imread(path)
    return None if img is None else img


def verifier_inat_items():
    items = []
    for cls in ("fish", "shrimp", "snail", "plant"):
        for path in sorted(glob.glob(os.path.join(DATA, "inat", cls, "*.jpg"))):
            items.append((path, cls, "inat"))
    return items


def moving_crops(video, label, n):
    """Snapshots of moving things in a video (same crop as the live tracker)."""
    cap = cv2.VideoCapture(video)
    bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    found, frame_no = [], 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        mask = bg.apply(cv2.GaussianBlur(frame, (5, 5), 0))
        if frame_no < 60 or frame_no % 15:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        area_min = 0.0005 * mask.size
        if cv2.countNonZero(mask) > 0.25 * mask.size:      # camera pan / cut
            continue
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if area_min < cv2.contourArea(c) < 0.1 * mask.size:
                crop = snapshot(frame, cv2.boundingRect(c))
                if crop is not None:
                    found.append(crop)

    random.shuffle(found)
    return [(crop, label, "wiki:" + os.path.basename(video)) for crop in found[:n]]


def own_static_crops(video, n):
    """Plant and empty-water/equipment crops from your own tank, where nothing is moving."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = {"plant": [], "background": []}
    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=False)
    frame_no = 0

    while frame_no < total and min(len(v) for v in out.values()) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        moving = bg.apply(cv2.GaussianBlur(frame, (5, 5), 0))
        if frame_no < 300 or frame_no % 20:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        plant = cv2.inRange(hsv, (PLANT_HUE[0], 55, 25), (PLANT_HUE[1], 255, 255))
        H, W = frame.shape[:2]
        scale = W / 960.0
        for _ in range(30):
            size = random.randint(int(18 * scale), int(60 * scale))
            x, y = random.randint(0, W - size), random.randint(0, H - size)
            if cv2.countNonZero(moving[y:y + size, x:x + size]) > 0.02 * size * size:
                continue                                    # something is moving here: skip
            green = cv2.countNonZero(plant[y:y + size, x:x + size]) / float(size * size)
            if hsv[y:y + size, x:x + size, 2].mean() < 40:
                continue                                    # black border / lid
            cls = "plant" if green > 0.5 else "background" if green < 0.05 else None
            if cls and len(out[cls]) < n:
                crop = snapshot(frame, (x, y, size, size))
                out[cls].append((crop, cls, "own:" + os.path.basename(video)))
    return out["plant"] + out["background"]


OWN_LABEL_WEIGHT = 3          # hand-labelled own-tank snapshots count this many times


def own_labelled_items():
    items = []
    for line in open(os.path.join(DATA, "own_train_labels.txt")):
        if line.strip() and not line.startswith("#"):
            rel, label = line.split()
            items += [(os.path.join(DATA, "own", rel), label, "own:labelled")] * OWN_LABEL_WEIGHT
    return items


def corrected_items():
    """Snapshots you moved into data/own/corrected/<class>/ because the model got them wrong."""
    items = []
    for cls in CLASSES:
        for path in glob.glob(os.path.join(DATA, "own", "corrected", cls, "*.jpg")):
            items += [(path, cls, "own:corrected")] * OWN_LABEL_WEIGHT
    return items


def own_fish_items(test_files):
    hand_labelled = {line.split()[0] for line in open(os.path.join(DATA, "own_train_labels.txt"))
                     if line.strip() and not line.startswith("#")}
    items = []
    for index in glob.glob(os.path.join(DATA, "own", "*", "index.csv")):
        folder = os.path.dirname(index)
        for row in csv.DictReader(open(index)):
            path = os.path.join(folder, row["file"])
            rel = os.path.relpath(path, os.path.join(DATA, "own"))
            if rel in test_files or rel in hand_labelled or not row["key"].startswith("F"):
                continue
            if int(row["hits"] or 0) >= OWN_FISH_MIN_HITS and float(row["travel"] or 0) >= OWN_FISH_MIN_TRAVEL:
                items.append((path, "fish", "own:" + os.path.basename(folder)))
    return items


def fht_train_verifier():
    random.seed(0)
    test = {}
    for line in open(os.path.join(DATA, "own_test_labels.txt")):
        if line.strip() and not line.startswith("#"):
            rel, label = line.split()
            test[rel] = label

    # ---------- gather ----------
    crops, labels, groups = [], [], []

    def add(img, label, group):
        if img is not None:
            crops.append(img); labels.append(label); groups.append(group)

    for path, label, group in verifier_inat_items():
        img = load(path)
        if img is not None:
            add(cv2.resize(img, (224, 224)), label, group)
            # a zoomed-in variant too (tracker snapshots are tighter, blurrier)
            h, w = img.shape[:2]
            add(cv2.resize(cv2.GaussianBlur(img[h // 6:-h // 6, w // 6:-w // 6], (5, 5), 0), (224, 224)), label, group)

    attribution = os.path.join(DATA, "wiki_attribution.csv")
    if os.path.exists(attribution):
        for row in csv.DictReader(open(attribution)):
            video = os.path.join(DATA, "wiki", row["file"].replace("/", "_"))
            if os.path.exists(video):
                for crop, label, group in moving_crops(video, row["label"], CROPS_PER_WIKI_VIDEO):
                    add(crop, label, group)

    for path, label, group in own_fish_items(test) + own_labelled_items() + corrected_items():
        add(load(path), label, group)

    for video in glob.glob(os.path.join(DATA, "own_frames", "*.mp4")):
        for crop, label, group in own_static_crops(video, OWN_STATIC_CROPS):
            add(crop, label, group)

    labels, groups = np.array(labels), np.array(groups)
    print("training crops:", {c: int((labels == c).sum()) for c in CLASSES})

    # ---------- embed ----------
    embed = Embedder()
    X = embed(crops)

    test_paths = list(test)
    X_test = embed([load(os.path.join(DATA, "own", p)) for p in test_paths])
    y_test = np.array([test[p] for p in test_paths])

    # ---------- held-out check: 20% of internet + own crops ----------
    idx = np.arange(len(labels)); np.random.default_rng(0).shuffle(idx)
    cut = int(0.8 * len(idx))
    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced")
    clf.fit(X[idx[:cut]], labels[idx[:cut]])
    print("\n== held-out 20% (internet + own tank) ==")
    print(classification_report(labels[idx[cut:]], clf.predict(X[idx[cut:]]), digits=3, zero_division=0))

    # ---------- final model on everything ----------
    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced")
    clf.fit(X, labels)

    print("== your tank, hand-labelled snapshots (never trained on) ==")
    pred = clf.predict(X_test)
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    print("confusion (rows=true):", sorted(set(y_test) | set(pred)))
    print(confusion_matrix(y_test, pred, labels=sorted(set(y_test) | set(pred))))
    for p, t, q in zip(test_paths, y_test, pred):
        if t != q:
            print("  wrong:", p, "true", t, "->", q)

    # ---------- baseline: CLIP with no training (text prompts only) ----------
    import open_clip, torch
    tok = open_clip.get_tokenizer("ViT-B-32")
    prompts = {"fish": "a photo of a small aquarium fish", "shrimp": "a photo of a freshwater aquarium shrimp",
               "snail": "a photo of an aquarium snail", "plant": "a photo of an aquarium plant leaf",
               "background": "a photo of empty aquarium water, glass or equipment"}
    with torch.no_grad():
        T = embed.model.encode_text(tok(list(prompts.values())).to(embed.device)).float()
        T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
    zs = np.array(list(prompts))[(X_test @ T.T).argmax(1)]
    print(f"\nzero-shot CLIP (no training) on your tank: {np.mean(zs == y_test) * 100:.1f}% correct "
          f"vs trained: {np.mean(pred == y_test) * 100:.1f}%")

    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(clf, fh)
    print("saved", MODEL_PATH)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 09 of 16 | TRAIN SPECIES MODEL (train-species)
# ==========================================================================================
# Train a fish-species classifier on the dataset build-species made.
#
# Same recipe as train-verifier: CLIP (ViT-B/32) embeddings + logistic regression.
# Trains on train/, picks nothing on test/, and prints scores on val/ and test/. Fish you checked in
# review count CHECKED_WEIGHT times in training, and get their own score: the tracker-label
# score only says how well the model copies the tracker, the hand-checked one how often it's right.
#
# Usage:  python fish_health_tracker.py train-species            # -> models/species.pkl

CHECKED_WEIGHT = 3      # same as OWN_LABEL_WEIGHT in train-verifier


def fht_train_species():
    parser = argparse.ArgumentParser(description="Train the fish species classifier")
    parser.add_argument("--data", default=SPECIES_DATA)
    parser.add_argument("--model", default=os.path.join(MODELS, "species.pkl"))
    parser.add_argument("--metrics", default=os.path.join(RESULTS, "species_metrics.json"))
    args = parser.parse_args()

    paths, labels, checked = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in csv.DictReader(open(os.path.join(args.data, "labels.csv"), newline="")):
        paths[row["split"]].append(os.path.join(args.data, row["image"]))
        labels[row["split"]].append(row["species"])
        checked[row["split"]].append(row.get("checked") == "yes")

    embed = Embedder()

    def embed_files(files, chunk=512):
        """Read and embed a few hundred at a time: the whole train set doesn't fit in memory."""
        return np.concatenate([embed([cv2.imread(p) for p in files[i:i + chunk]])
                               for i in range(0, len(files), chunk)])

    X = {s: embed_files(paths[s]) for s in paths}
    y = {s: np.array(labels[s]) for s in paths}
    hand = {s: np.array(checked[s]) for s in paths}
    print("images per split:", {s: len(y[s]) for s in y},
          " hand-checked:", {s: int(hand[s].sum()) for s in y})

    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced")
    clf.fit(X["train"], y["train"], sample_weight=np.where(hand["train"], CHECKED_WEIGHT, 1.0))

    metrics = {}

    def report(title, truth, pred, key):
        names = sorted(set(truth) | set(pred))
        print(f"\n== {title} ==")
        print(classification_report(truth, pred, digits=3, zero_division=0))
        print("confusion (rows=true):", names)
        print(confusion_matrix(truth, pred, labels=names))
        metrics[key] = {"images": len(truth), "accuracy": accuracy_score(truth, pred),
                        "per_species": classification_report(truth, pred, output_dict=True, zero_division=0),
                        "confusion": {"labels": names, "rows_true": confusion_matrix(truth, pred, labels=names).tolist()}}

    for part in ("val", "test"):
        if part not in X:
            continue
        pred = clf.predict(X[part])
        report(f"{part}, tracker + hand labels ({len(pred)} images, never trained on)", y[part], pred, part)
        if hand[part].any():
            report(f"{part}, HAND-CHECKED only ({int(hand[part].sum())} images) - the real accuracy",
                   y[part][hand[part]], pred[hand[part]], part + "_hand_checked")

    with open(args.model, "wb") as fh:
        pickle.dump(clf, fh)
    with open(args.metrics, "w") as fh:
        json.dump(metrics, fh, indent=1, default=float)
    print("saved", args.model, "and", args.metrics)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 10 of 16 | TRAIN PLECO / CORYDORAS MODEL (train-bottom)
# ==========================================================================================
# Train models/bottom.pkl: is this snapshot a pleco, a corydoras, some other fish, or not a fish at all?
#
# Same recipe as train-verifier: CLIP (ViT-B/32) embeddings + logistic regression. The live tracker
# uses it to name fish that rest, since a fish that doesn't move can't be judged by how it moves.
#
# Data:
#   data/inat/{pleco,corydoras,other_fish}/*.jpg   python fish_health_tracker.py fetch-pleco, degraded to look like tank snapshots
#   data/species/{train,test}/                     your tank, labelled by the tracker (only the originals)
#   data/snapshots/{background,plant}/             your tank, where the verifier was fairly sure (see index.csv)
#   data/own/backgrounds/*.jpg                     your empty tank: median of many frames, so the fish vanish
#   data/own/corrected/{pleco,corydoras,other_fish,not_fish}/   snapshots YOU moved there; these count 3 times
#
# Usage:  python fish_health_tracker.py fetch-pleco && python fish_health_tracker.py train-bottom

KINDS = ["pleco", "corydoras", "other_fish", "not_fish"]
OTHER_SPECIES = ("black_neon", "guppy", "rasbora", "tetra")
NOT_FISH_MIN_CONF = 0.70      # verifier verdicts sure enough to use as "not a fish"
EMPTY_TANK_CROPS = 700        # per picture of the empty tank
EMPTY_TANK_TOP = 60           # px hidden at the top of those pictures: they still show the tracker's status text
OWN_WEIGHT = 3                # hand-corrected snapshots count this many times, as in train-verifier
PASTED_PER_PHOTO = 4          # training copies of each internet photo pasted into the empty tank
INAT_TEST = 0.2               # share of internet photos kept for testing
ALARM_CONF = 0.80             # the report counts tank snapshots called pleco at least this surely


def tank_look(img, rng):
    """Make a sharp internet photo look like a tracker snapshot: small, blurry and under a bluish light."""
    h, w = img.shape[:2]
    cut = rng.uniform(0.0, 0.2)
    img = img[int(h * cut):h - int(h * cut), int(w * cut):w - int(w * cut)]
    side = rng.randint(40, 90)
    img = cv2.resize(cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA), (224, 224),
                     interpolation=cv2.INTER_CUBIC)
    tint = np.array([150, 125, 110], np.float32)        # BGR of the tank's water
    return np.clip(img * (1 - rng.uniform(0.1, 0.35)) + tint * rng.uniform(0.1, 0.35), 0, 255).astype(np.uint8)


def bottom_inat_items(kind, rng, backgrounds):
    """(train crops, test crops) for one class: split by photo, so no photo is on both sides."""
    files = sorted(glob.glob(os.path.join(DATA, "inat", kind, "*.jpg")))
    random.shuffle(files)
    cut = int(len(files) * INAT_TEST)
    train, test, raw = [], [], []

    for i, path in enumerate(files):
        img = cv2.imread(path)
        if img is None:
            continue
        if i < cut:
            test.append(tank_look(img, rng))
            raw.append(img)
        else:
            train.append(cv2.resize(img, (224, 224)))
            train += [tank_look(img, rng) for _ in range(3)]
            train += [in_the_tank(img, rng.choice(backgrounds), rng) for _ in range(PASTED_PER_PHOTO)]

    return train, test, raw


def empty_tank_crops(rng, n):
    """Tracker-shaped crops of the empty tank: pipes, suction cups, plants, glass."""
    crops = []
    for path in sorted(glob.glob(os.path.join(DATA, "own", "backgrounds", "*.jpg"))):
        img = cv2.imread(path)
        H, W = img.shape[:2]
        for _ in range(n):
            size = rng.randint(30, 100)
            x, y = rng.randint(0, W - size), rng.randint(EMPTY_TANK_TOP, H - size)
            crops.append(cv2.resize(img[y:y + size, x:x + size], (224, 224), interpolation=cv2.INTER_CUBIC))
    return crops


def in_the_tank(photo, background, rng):
    """A held-out photo pasted into the empty tank at the size a real fish would be, cropped like a
    snapshot. The nearest thing to a pleco in YOUR tank until there are real snapshots of one."""
    H, W = background.shape[:2]
    h, w = photo.shape[:2]
    side = min(h, w)
    photo = photo[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
    size = rng.randint(30, 70)
    x, y = rng.randint(100, W - 100 - size), rng.randint(EMPTY_TANK_TOP + 120, H - 40 - size)
    small = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    feather = np.zeros((size, size), np.float32)
    cv2.ellipse(feather, (size // 2, size // 2), (size // 2 - 1, size // 3), 0, 0, 360, 1.0, -1)
    feather = cv2.GaussianBlur(feather, (5, 5), 0)[..., None]
    out = background.astype(np.float32)
    out[y:y + size, x:x + size] = out[y:y + size, x:x + size] * (1 - feather) + small * feather
    pad = int(size * 0.6)
    crop = np.clip(out, 0, 255).astype(np.uint8)[max(y - pad, 0):y + size + pad, max(x - pad, 0):x + size + pad]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)


def tank_species(split, species):
    rows = csv.DictReader(open(os.path.join(SPECIES_DATA, "labels.csv"), newline=""))
    return [os.path.join(SPECIES_DATA, r["image"]) for r in rows
            if r["split"] == split and r["species"] == species and r["variation"] == "01_original"]


def not_fish_files():
    """Snapshots from your tank the verifier was very sure are plant or background."""
    files = []
    for row in csv.DictReader(open(os.path.join(SNAPSHOTS, "index.csv"), newline="")):
        if row["verdict"] in ("plant", "background") and float(row["confidence"] or 0) >= NOT_FISH_MIN_CONF:
            path = os.path.join(SNAPSHOTS, row["file"])
            if os.path.exists(path):
                files.append(path)
    return files


def read_all(paths):
    return [img for img in map(cv2.imread, paths) if img is not None]


def fht_train_bottom():
    random.seed(0)
    rng = random.Random(0)
    embed = Embedder()
    X, y, tests, photos = [], [], {}, {}
    backgrounds = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(DATA, "own", "backgrounds", "*.jpg")))]

    def add(crops, kind, weight=1):
        if crops:
            X.extend([embed(crops)] * weight)
            y.extend([kind] * (len(crops) * weight))

    for kind in ("pleco", "corydoras", "other_fish"):
        train, test, photos[kind] = bottom_inat_items(kind, rng, backgrounds)
        add(train, kind)
        tests[kind] = test
        print(kind, "internet: train", len(train), "test", len(test), flush=True)

    add(read_all(tank_species("train", "corydoras")), "corydoras")
    for species in OTHER_SPECIES:
        add(read_all(tank_species("train", species)), "other_fish")

    not_fish = not_fish_files()
    cut = len(not_fish) // 5
    empty = empty_tank_crops(rng, EMPTY_TANK_CROPS)
    random.shuffle(empty)
    add(read_all(not_fish[cut:]) + empty[len(empty) // 5:], "not_fish")
    tests["not_fish"] = read_all(not_fish[:cut]) + empty[:len(empty) // 5]

    for kind in KINDS:
        add(read_all(glob.glob(os.path.join(DATA, "own", "corrected", kind, "*.jpg"))), kind, OWN_WEIGHT)

    X, y = np.concatenate(X), np.array(y)
    print("training crops:", {k: int((y == k).sum()) for k in KINDS}, flush=True)

    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced")
    clf.fit(X, y)

    # ---------- held out: internet photos + tank not-fish ----------
    crops = [c for k in KINDS for c in tests[k]]
    truth = [k for k in KINDS for _ in tests[k]]
    pred = clf.predict(embed(crops))
    print("\n== held out: degraded internet photos, plus tank not-fish ==")
    print(classification_report(truth, pred, digits=3, zero_division=0))
    print("confusion (rows=true):", KINDS)
    print(confusion_matrix(truth, pred, labels=KINDS))

    # ---------- your tank, never trained on ----------
    metrics = {"held_out_accuracy": accuracy_score(truth, pred), "tank": {}}
    print("\n== your tank's test snapshots (labels from the tracker's rules) ==")

    for species in ("corydoras", *OTHER_SPECIES):
        probs = clf.predict_proba(embed(read_all(tank_species("test", species))))
        names = clf.classes_[probs.argmax(1)]
        sure_pleco = probs[:, list(clf.classes_).index("pleco")] >= ALARM_CONF
        row = {k: int((names == k).sum()) for k in KINDS}
        row["sure_pleco"] = int(sure_pleco.sum())
        metrics["tank"][species] = row
        print(f"{species:12s} {len(names):4d} images -> {row}")

    # ---------- held-out photos pasted into your empty tank ----------
    print("\n== held-out photos pasted into your empty tank (5 placements each) ==")
    background = cv2.imread(os.path.join(DATA, "own", "backgrounds", "fish_tracker_clip2_annotated.jpg"))
    metrics["pasted"] = {}
    for kind in ("pleco", "corydoras", "other_fish"):
        crops = [in_the_tank(p, background, rng) for p in photos[kind] for _ in range(5)]
        names = clf.predict(embed(crops))
        row = {k: int((names == k).sum()) for k in KINDS}
        metrics["pasted"][kind] = row
        print(f"{kind:12s} {len(names):4d} images -> {row}")

    with open(BOTTOM_MODEL_PATH, "wb") as fh:
        pickle.dump(clf, fh)
    with open(os.path.join(RESULTS, "bottom_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=float)
    print("saved", BOTTOM_MODEL_PATH)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 11 of 16 | FIGURES (figures)
# ==========================================================================================
# Draw the README charts (plain SVG, no plotting library needed) into results/figures/.
#
#     python fish_health_tracker.py figures
#
# Reads data/species/labels.csv, results/species_metrics.json and results/health_*.csv, so run it
# after build-species, train-species and health.

FIGURES = os.path.join(RESULTS, "figures")
W = 720

# light / dark tokens; GitHub shows SVGs as images, and prefers-color-scheme works inside them
STYLE = """<style>
  .surface { fill: #fcfcfb; } .ink { fill: #0b0b0b; } .ink2 { fill: #52514e; } .muted { fill: #8a8984; }
  .bar { fill: #2a78d6; } .line { stroke: #2a78d6; fill: none; } .dot { fill: #2a78d6; stroke: #fcfcfb; }
  .grid { stroke: #e4e3df; } .ref { stroke: #8a8984; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; } .ink { fill: #f0efec; } .ink2 { fill: #c3c2b7; } .muted { fill: #9a9992; }
    .bar { fill: #3987e5; } .line { stroke: #3987e5; } .dot { fill: #3987e5; stroke: #1a1a19; }
    .grid { stroke: #33332f; } .ref { stroke: #9a9992; }
  }
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
</style>"""


def svg(height, title, subtitle, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
            f'role="img" aria-label="{escape(title)}">{STYLE}'
            f'<rect class="surface" width="{W}" height="{height}" rx="8"/>'
            f'<text class="ink" x="24" y="34" font-size="17" font-weight="600">{escape(title)}</text>'
            f'<text class="ink2" x="24" y="56" font-size="13">{escape(subtitle)}</text>{body}</svg>')


def bar_end(x, y, w, h, r=4):
    """Horizontal bar: square at the baseline, rounded at the data end."""
    if w <= r:
        return f'<rect class="bar" x="{x}" y="{y}" width="{max(w, 1):.1f}" height="{h}"/>'
    return (f'<path class="bar" d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')


def hbars(title, subtitle, rows, top, ticks, fmt, note=""):
    """rows: [(label, value, value text)]. One series, so no legend: the title names it."""
    left, right, row_h, start = 130, 90, 34, 84
    plot = W - left - right
    height = start + len(rows) * row_h + (44 if note else 24)
    body = []
    for t in ticks:
        x = left + plot * t / top
        body.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{start - 6}" '
                    f'y2="{start + len(rows) * row_h - 6}" stroke-width="1"/>'
                    f'<text class="muted" x="{x:.1f}" y="{start - 12}" font-size="11" text-anchor="middle">'
                    f'{fmt(t)}</text>')
    for i, (label, value, text) in enumerate(rows):
        y = start + i * row_h
        w = plot * min(value, top) / top
        body.append(f'<text class="ink" x="{left - 12}" y="{y + 15}" font-size="13" text-anchor="end">'
                    f'{escape(label)}</text>{bar_end(left, y, w, 20)}'
                    f'<text class="ink2" x="{left + w + 8:.1f}" y="{y + 15}" font-size="12">{escape(text)}</text>')
    if note:
        body.append(f'<text class="muted" x="24" y="{height - 16}" font-size="11">{escape(note)}</text>')
    return svg(height, title, subtitle, "".join(body))


def activity_line(windows):
    left, right, top_y, height = 64, 32, 84, 330
    plot_w, plot_h = W - left - right, height - top_y - 64
    ymax = 1.5
    xmax = max(w[0] for w in windows) + 10

    def X(minute):
        return left + plot_w * minute / xmax

    def Y(v):
        return top_y + plot_h * (1 - min(v, ymax) / ymax)

    body = []
    for v in (0, 0.5, 1.0, 1.5):
        body.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                    f'<text class="muted" x="{left - 8}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end">'
                    f'{v:.0%}</text>')
    body.append(f'<line class="ref" x1="{left}" x2="{W - right}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}" '
                f'stroke-width="1.5" stroke-dasharray="5 4"/>'
                f'<text class="ink2" x="{W - right}" y="{Y(0.5) - 6:.1f}" font-size="11" text-anchor="end">'
                f'flag line: half the usual activity</text>')
    for m in range(0, int(xmax) + 1, 30):
        body.append(f'<text class="muted" x="{X(m):.1f}" y="{top_y + plot_h + 18}" font-size="11" '
                    f'text-anchor="middle">{m}</text>')
    body.append(f'<text class="ink2" x="{left + plot_w / 2:.1f}" y="{top_y + plot_h + 38}" font-size="12" '
                f'text-anchor="middle">minutes since recording started (Oct 8, 8:26 pm)</text>')
    pts = " ".join(f"{X(m):.1f},{Y(v):.1f}" for m, v in windows)
    body.append(f'<polyline class="line" points="{pts}" stroke-width="2" stroke-linejoin="round"/>')
    body += [f'<circle class="dot" cx="{X(m):.1f}" cy="{Y(v):.1f}" r="4" stroke-width="2"/>' for m, v in windows]
    return svg(height, "Whole-tank activity, 10-minute stretches",
               "Median swimming speed vs the recording's usual (100%). Below the dashed line would be flagged.",
               "".join(body))


def fht_figures():
    os.makedirs(FIGURES, exist_ok=True)

    # 1. dataset: distinct source images per species, before augmentation
    sources = defaultdict(set)
    with open(os.path.join(SPECIES_DATA, "labels.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            sources[r["species"]].add(r["source"])
    rows = sorted(((s.replace("_", " "), len(v), f"{len(v):,}") for s, v in sources.items()), key=lambda r: -r[1])
    top = max(r[1] for r in rows)
    step = 200 if top > 600 else 100
    with open(os.path.join(FIGURES, "dataset_by_species.svg"), "w") as fh:
        fh.write(hbars("Training data: real snapshots per species",
                       "Distinct images before augmentation (each training image becomes 20 variations)",
                       rows, top * 1.1, range(0, int(top * 1.1), step), lambda t: f"{t:,}",
                       "Capped at 1,000 per species. Discus comes from one labelled screenshot, not from the tank."))

    # 2. species model: test recall per species
    with open(os.path.join(RESULTS, "species_metrics.json")) as fh:
        metrics = json.load(fh)
    test = metrics["test"]
    per = test["per_species"]
    rows = sorted(((s.replace("_", " "), per[s]["recall"], f"{per[s]['recall']:.0%}  (n={int(per[s]['support'])})")
                   for s in per if s not in ("accuracy", "macro avg", "weighted avg") and per[s]["support"]),
                  key=lambda r: -r[1])
    with open(os.path.join(FIGURES, "species_test_recall.svg"), "w") as fh:
        fh.write(hbars("Species model: share of each species identified correctly",
                       f"Held-out test snapshots, never trained on. Overall {test['accuracy']:.0%} of "
                       f"{test['images']} images.",
                       rows, 1.0, [0, 0.25, 0.5, 0.75, 1.0], lambda t: f"{t:.0%}",
                       "Scored against the tracker's own labels, which contain mistakes; see README."))

    # 3. health: normal swimming speed per species
    speeds = defaultdict(list)
    with open(os.path.join(RESULTS, "health_tracks.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            speeds[r["species"]].append(float(r["median_speed_bl_s"]))
    rows = []
    for s, v in speeds.items():
        v.sort()
        rows.append((s, v[len(v) // 2], f"{v[len(v) // 2]:.2f} BL/s  (n={len(v)} fish)"))
    rows.sort(key=lambda r: -r[1])
    with open(os.path.join(FIGURES, "swim_speed_by_species.svg"), "w") as fh:
        fh.write(hbars("Normal swimming speed in this tank",
                       "Median body lengths per second; the baseline each fish is compared against",
                       rows, 1.6, [0, 0.4, 0.8, 1.2, 1.6], lambda t: f"{t:.1f}",
                       "Black neon and guppy baselines rest on few fish (tracks rarely last long enough)."))

    # 4. health: whole-tank activity over time
    windows = []
    with open(os.path.join(RESULTS, "health_windows.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r["run"].endswith("run0"):
                windows.append((int(r["start_minute"]), float(r["vs_usual"])))
    if windows:
        with open(os.path.join(FIGURES, "tank_activity.svg"), "w") as fh:
            fh.write(activity_line(windows))
    else:
        print("no 10-minute stretches in health_windows.csv (recording too short?): skipped tank_activity.svg")

    print("figures written to", FIGURES)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 12 of 16 | DOWNLOADS (fetch-inat)
# ==========================================================================================
# Download Creative-Commons research-grade iNaturalist photos per class, with attribution.

def fht_fetch_inat():
    classes = {
        "fish": ["Nematobrycon palmeri", "Trigonostigma heteromorpha", "Hyphessobrycon herbertaxelrodi",
                 "Poecilia reticulata", "Corydoras"],
        "shrimp": ["Neocaridina davidi", "Caridina multidentata", "Macrobrachium"],
        "snail": ["Pomacea diffusa", "Vittina natalensis", "Planorbella", "Melanoides tuberculata", "Clea helena"],
        "plant": ["Echinodorus", "Ceratophyllum demersum", "Egeria densa", "Microsorum pteropus",
                  "Vallisneria", "Cabomba caroliniana"],
    }
    PER_TAXON = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    # aquarium-only species are rarely "research grade" in the wild: also accept captive/casual photos for these
    ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    if ONLY:
        classes = {c: [t for t in ts if t in ONLY] for c, ts in classes.items()}
    LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
    root = os.path.join(DATA, "inat")
    api = requests.Session(); api.headers["User-Agent"] = "fish-health-tracker (personal aquarium project)"

    with open(root + ("_attribution_extra.csv" if ONLY else "_attribution.csv"), "w", newline="") as fh:
        out = csv.writer(fh); out.writerow(["class", "taxon", "file", "license", "attribution", "observation"])
        for cls, taxa in classes.items():
            os.makedirs(os.path.join(root, cls), exist_ok=True)
            for taxon in taxa:
                got, page = 0, 1
                while got < PER_TAXON and page <= 5:
                    r = api.get("https://api.inaturalist.org/v1/observations", params=dict(
                        taxon_name=taxon, photo_license=LICENSES, **({} if ONLY else {"quality_grade": "research"}),
                        photos="true", per_page=100, page=page, order_by="votes"), timeout=60)
                    r.raise_for_status(); results = r.json()["results"]
                    if not results: break
                    for obs in results:
                        for ph in obs["photos"][:1]:
                            if not ph.get("license_code"): continue
                            url = ph["url"].replace("square", "medium")
                            fn = f"{cls}/{taxon.replace(' ', '_')}_{ph['id']}.jpg"
                            path = os.path.join(root, fn)
                            if not os.path.exists(path):
                                img = api.get(url, timeout=60)
                                if img.status_code != 200: continue
                                open(path, "wb").write(img.content)
                            out.writerow([cls, taxon, fn, ph["license_code"], ph.get("attribution", ""), obs["uri"]])
                            got += 1
                        if got >= PER_TAXON: break
                    page += 1; time.sleep(1.0)
                print(f"{cls:6s} {taxon:32s} {got}", flush=True)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 13 of 16 | DOWNLOADS (fetch-pleco)
# ==========================================================================================
# Download Creative-Commons iNaturalist photos for models/bottom.pkl (see train-bottom), with attribution.
#
# Kept apart from fetch-inat, which rewrites its own attribution files each time it runs.
#
# Usage:  python fish_health_tracker.py fetch-pleco [photos per taxon]

def fht_fetch_pleco():
    classes = {
        "pleco": ["Ancistrus"],                  # bristlenose plecos; aquarium fish, so captive photos count
        "corydoras": ["Corydoras"],
        # same source as the two above, or the model could learn "sharp internet photo = pleco"
        "other_fish": ["Trigonostigma heteromorpha", "Hyphessobrycon herbertaxelrodi", "Poecilia reticulata",
                       "Nematobrycon palmeri", "Paracheirodon innesi"],
    }
    PER_TAXON = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
    root = os.path.join(DATA, "inat")
    api = requests.Session(); api.headers["User-Agent"] = "fish-health-tracker (personal aquarium project)"

    with open(os.path.join(DATA, "inat_attribution_pleco.csv"), "w", newline="") as fh:
        out = csv.writer(fh); out.writerow(["class", "taxon", "file", "license", "attribution", "observation"])
        for cls, taxa in classes.items():
            os.makedirs(os.path.join(root, cls), exist_ok=True)
            for taxon in taxa:
                got, page = 0, 1
                limit = PER_TAXON if len(taxa) == 1 else PER_TAXON // len(taxa)
                while got < limit and page <= 5:
                    r = api.get("https://api.inaturalist.org/v1/observations", params=dict(
                        taxon_name=taxon, photo_license=LICENSES, photos="true",
                        per_page=100, page=page, order_by="votes"), timeout=60)
                    r.raise_for_status(); results = r.json()["results"]
                    if not results: break
                    for obs in results:
                        for ph in obs["photos"][:1]:
                            if not ph.get("license_code"): continue
                            url = ph["url"].replace("square", "medium")
                            fn = f"{cls}/{taxon.replace(' ', '_')}_{ph['id']}.jpg"
                            path = os.path.join(root, fn)
                            if not os.path.exists(path):
                                img = api.get(url, timeout=60)
                                if img.status_code != 200: continue
                                open(path, "wb").write(img.content)
                            out.writerow([cls, taxon, fn, ph["license_code"], ph.get("attribution", ""), obs["uri"]])
                            got += 1
                        if got >= limit: break
                    page += 1; time.sleep(1.0)
                print(f"{cls:10s} {taxon:20s} {got}", flush=True)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 14 of 16 | DOWNLOADS (fetch-wiki)
# ==========================================================================================
# Download chosen freely licensed freshwater aquarium videos from Wikimedia Commons, with attribution.

def fht_fetch_wiki():
    VIDEOS = {  # file -> main subject (label for moving things in it)
        "Red cherry.ogv": "shrimp",
        "Blue and yellow cherry shrimp.webm": "shrimp",
        "Neocaridina heteropoda with eggs.ogv": "shrimp",
        "Guppies (Poecilia reticulata) in an aquarium.webm": "fish",
        "Feeding of Poecilia reticulata.ogv": "fish",
        "Wuppertal - Zoo - Puntius denisonii+Trigonostigma heteromorpha 01 (0) ies.webm": "fish",
        "Southern platyfish (Xiphophorus maculatus).webm": "fish",
        "Goldfish in a tank.webm": "fish",
        "Un pez dorado en un acuario.webm": "fish",
        "Perlhuhnbärbling danio margaritatus männchen tanz.ogv": "fish",
        "2015-10-05-baby-sucker.ogv": "fish",
        "2015-10-17-baby-Beaufortia-cleaning-adult-Sturisoma.ogv": "fish",
        "Guppy riproduzione.ogv": "fish",
    }
    root = os.path.join(DATA, "wiki")
    s = requests.Session(); s.headers["User-Agent"] = "FishtankVerifier/0.1 (personal hobby project)"
    with open(root + "_attribution.csv", "w", newline="") as fh:  # rewritten each run; skips files already downloaded
        out = csv.writer(fh); out.writerow(["file", "label", "license", "artist", "page"])
        for name, label in VIDEOS.items():
            r = s.get("https://commons.wikimedia.org/w/api.php", params=dict(
                action="query", titles="File:" + name, prop="imageinfo", iiprop="url|extmetadata", format="json")).json()
            ii = next(iter(r["query"]["pages"].values()))["imageinfo"][0]
            md = ii["extmetadata"]
            path = os.path.join(root, name.replace("/", "_"))
            if not os.path.exists(path):
                for wait in (0, 30, 60, 120, 240):
                    time.sleep(wait)
                    v = s.get(ii["url"], stream=True, timeout=120)
                    if v.status_code != 429: break
                with v:
                    v.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in v.iter_content(1 << 20): f.write(chunk)
            out.writerow([name, label, md.get("LicenseShortName", {}).get("value"),
                          md.get("Artist", {}).get("value", ""), ii["descriptionurl"]])
            print(f"{label:6s} {os.path.getsize(path)/1e6:6.1f}MB {name}", flush=True)
            time.sleep(10)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 15 of 16 | EMBEDDED MODELS
# ==========================================================================================
# Copies of models/verifier.pkl and models/bottom.pkl, so the tracker can run with no other file. A file in
# models/ always wins over these, so retraining still takes effect; these copies don't update themselves.

EMBEDDED_MODELS = {}
EMBEDDED_MODELS["verifier.pkl"] = (
    "eNqFenlYjV/3d6VJGiRKc1EUlTI0qHuv0yARZSiNSrM00Shj86C5jgZKE4pSiELdex0ZCwmhyFSmCBki89vz/T3P+/vnea93X9fn"
    "3Gff91qfvfZnn7Pvta9rxQnuTZrL90/LVIkICvbzCg/VCw4MHb96hoT5+gXreQaHBQRGRAb6cDOnrPj31zV+AeF+ERGBYaHcAq52"
    "PHcnVytTZLNfqFdwZCw3U8zXb3O4n49XpJ8vN5PfkruUw/fvEUSDDTzDvSIDw7hL+f5zT9A3yiuYm545ITIsmLsUFAwH3ipZ6mZK"
    "+AdGegaGRvqF+/htjuSmZUr/345nhI/XeIgBXFv+THGfYK+ICM8Yv8CAjZHcTFFvr2CvUJ9/DSwe7hXqGxbiGRE5HgjXLlM4Iiw4"
    "2i+cmykU7O0fEDFuG+K11TNwnJO78sykTJHxZ95hEX5cW75MsRiv8H8cwyPHAxMO9dwU5h0xTiEZ6unv5xUZNT738dA8uSv5BDJF"
    "/wlg/AY3UzY0KmRzrJ6nT1i4n15IVHBkoFd4uNe4IOKe43KEhUZEhkf5RI4rlin0jyU3UyTU939MCsaHTeZa8ntzU7lruFq2/LZC"
    "ydyNiplCvpGxm/3+5TLB0UCfm572P48nZPKbce3s7Gy1bAVtRSO53umWV73HxfQah884gsYRMI7wcYSNI2ocoePwHYf/OALHETGO"
    "jXz/77Z5HMH/5vyXb+T/w+4/POH/5g35t+9/swv9N1/gv7n/W+OOT2dcmH9WxpO7UWGj8r+k2aj6H2H4xzsamQKBC/9XjY1a41os"
    "/zve/vmw5ftHEUGL/7AJ+YT5+f83LqHxFUz5h87//0OXZsGnxceXtnAbjvHPhIaXq8lfjTwQztuN8xu7cYreF/RPvA530m9CI1ST"
    "DdUyWGU/ibVolkC1Ffvg4j4tNqYwCXsXphFrnVkQ46RKo7dmEeUDaqAQfZWuUFcg3AwddOEUkF1DRsThgRIeH46nTZf7Yf/DJLT2"
    "rCLb+ZaTP5ZR6Lz2PO1j1sC6TDcaq/2cCbXOICW+GQzvSjgtkphCSyrlSefaGhj2iaSdZ9Mx+YUwjbJvhqXbarA2QIjnEyTMKdlV"
    "gHMKLGhQlSL8it8GqyduowXC82HX6zEiIexCV95oQsf2x0R+0wnUUolkjp8xpQWZBZDb1UwMm1ahMeOBJl69IL3Jjd5WdyB9Pfuw"
    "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"
    "8H9KaDOFDPRM9Ay4Ud56/wcPIa2+"
)
EMBEDDED_MODELS["bottom.pkl"] = (
    "eNqFenk0V93ftiFDSIQGqUikgZCKOPtzSpEoUqq7lIxRQoZCExmSvhnyNSVTk6lMDYizP6eSikqkFA1C0uxOUWl4/e73ft7n+eNZ"
    "691rXWfvs/fnXPva+5x19vqsdYVJJBtoivxTBJMDtnu7O/v76Hl7+QzXTjt83dy99Zy8fbd6BQR6uQoFY2z+bdq7b/V3Dwjw8vUR"
    "JglnhAv3CXUEUn7uPs7egSFCgYybu5+/u6tzoLubUCBqLrRkRf6dQdrbwMnfOdDLV2gp8l99I9yCnL2FhwXigb7eQktQnd/5Ts1c"
    "VzDKwyvQycsn0N3f1d0vUBgjUPx/N04Brs7DErcKrUUFcq7ezgEBTrvdvbZ6BgoF0i7O3s4+rv+ZWM7f2cfNd4dTQOCwEOFKgWSA"
    "r/cud3+hQMLbxWNrwHDsDudgJ69hTuGKSlmB1PCYi2+Au9BaRCCz29n/nwf9A4eFSfo4bfN1CRimkPdx8nB3DgwaXvuwNCfhChEx"
    "gfQ/AoY7hAIln6AdfiF6Tq6+/u56w213//9smqyTh7/vDpcgD4/hmZKEOik5/67cdRi+w/AfRsgw3P7HvfMwAv6N8/m3P3AYTsPw"
    "GIbXv+OeIv9d/ivmP33u//L8b/F+w/D+N+a/NPxvZXin/lnQcO0WGOLnPixeIO5goC88HHNIaC/UsRYXiJoJV65caa1jPcJaOlDo"
    "Yj0iSugpFTg8KJDy+WdrnYSeqjopI/5l/M+qhJ6TBWJeRv9N4jl1mGL5n+Hyz8Va5D9Eov+PSMLV193j/9KIqP9fGnu5a2C4vZUK"
    "yk1wujNHTXsuMYu/bQZjK0cidElB9xo1bsGKCWy9sA5vm63E29ZtzKAMkiC1ZVAUlIu1CWV4ePsAWVinCRbWMeTrYhus7XgHl4s6"
    "IWOeEf9W8ywozrGDqTkyuOHdLdy5WRn1UmLo+qyMmm/Rm2CN7EGq2l7Gbb5zldiuVeWkzl6GV2YK/KWH6+F37ZmawaQKohUwHwAN"
    "aM9ddywz6KQG/TLYmZdCTCv1YU2lAoTOX8LlZlZjSJ0/3AqczuaG9mKRhSImOPpQzeSzZDAuuHqR6WXIcXuBjg+doOlcJBjOOYuz"
    "mtSwcpoS/yKgHzzb3lFB2kZonXcV5sypwaH4BmobVEFuFGfCriApMrLZkpxLvYkiDsmm7nq3SfHcNnLgqT3m/1hOWf8JeMNQgPOs"
    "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"
    "9AyEQS56/wd0iuUA"
)


# ==========================================================================================
# FISH HEALTH TRACKER | PART 16 of 16 | COMMANDS
# ==========================================================================================

COMMANDS = {
    "track": fht_track,
    "health": fht_health,
    "build-species": fht_build_species,
    "review": fht_review,
    "label": fht_label, 
    "train-verifier": fht_train_verifier,
    "train-species": fht_train_species,
    "train-bottom": fht_train_bottom,
    "figures": fht_figures,
    "fetch-inat": fht_fetch_inat,
    "fetch-pleco": fht_fetch_pleco,
    "fetch-wiki": fht_fetch_wiki,
}


def run():
    """Run a command; with none, the first argument is the tracker's camera or video."""
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help", "help"):
        print(__doc__)
        return

    for folder in (DATA, MODELS, RESULTS):
        os.makedirs(folder, exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        command = COMMANDS[sys.argv[1]]
        sys.argv = [f"{sys.argv[0]} {sys.argv[1]}", *sys.argv[2:]]
        return command()

    return fht_track()


def main():
    try:
        return run()
    except ModuleNotFoundError as err:
        sys.exit(f"This Python doesn't have '{err.name}'. Use the project's .venv (source .venv/bin/activate), or:\n"
                 "  pip install numpy opencv-python pillow scikit-learn requests torch torchvision open_clip_torch")
    except FileNotFoundError as err:
        sys.exit(f"Can't find {err.filename}\nThis command needs files in {ROOT}: "
                 "record with the tracker or run the matching fetch- command first.")


if __name__ == "__main__":
    main()