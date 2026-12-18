import csv
import glob
import json
import os
import pickle
import random
from lazy import LogisticRegression, accuracy_score, classification_report, confusion_matrix, cv2, np
from paths import DATA, RESULTS, SNAPSHOTS, SPECIES_DATA
from verifier import BOTTOM_MODEL_PATH, Embedder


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
