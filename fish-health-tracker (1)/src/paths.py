import os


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
