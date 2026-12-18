import argparse
import csv
import os
import statistics
from collections import Counter, defaultdict
from paths import RESULTS, ROOT, SNAPSHOTS
from species_dataset import TRACKER_SPECIES, read_tracker_rows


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
