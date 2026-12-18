import argparse
import csv
import glob
import hashlib
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from lazy import Image, ImageOps
from paths import CORRECTIONS, ROOT, SCREENSHOTS, SPECIES_DATA
from tracker import SNAPSHOT_DIR, SPECIES_COLORS
from labelling import IMAGE_SIZE, VARIATIONS, clean_name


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
