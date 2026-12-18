import csv
import glob
import os
import pickle
import random
from lazy import LogisticRegression, classification_report, confusion_matrix, cv2, np
from paths import DATA
from tracker import snapshot
from verifier import CLASSES, Embedder, MODEL_PATH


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
