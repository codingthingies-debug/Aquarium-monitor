import csv
import json
import os
from collections import defaultdict
from html import escape
from paths import RESULTS, SPECIES_DATA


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
