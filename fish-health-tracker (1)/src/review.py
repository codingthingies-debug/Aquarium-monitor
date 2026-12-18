import argparse
import csv
import hashlib
import os
import sys
from lazy import Image, ImageTk, simpledialog, tk
from paths import CORRECTIONS, ROOT, SPECIES_DATA
from labelling import clean_name
from species_dataset import NOT_FISH, load_corrections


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
