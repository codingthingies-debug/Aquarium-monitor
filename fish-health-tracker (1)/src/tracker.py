import argparse
import math
import os
import shutil
import signal
import sys
import time
from array import array
from collections import defaultdict, deque
from lazy import cv2, np
from paths import SNAPSHOTS
from verifier import Verifier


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
