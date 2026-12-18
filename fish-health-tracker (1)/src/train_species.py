import argparse
import csv
import json
import os
import pickle
from collections import defaultdict
from lazy import LogisticRegression, accuracy_score, classification_report, confusion_matrix, cv2, np
from paths import MODELS, RESULTS, SPECIES_DATA
from verifier import Embedder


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
