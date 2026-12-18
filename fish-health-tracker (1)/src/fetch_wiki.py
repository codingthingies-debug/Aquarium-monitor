import csv
import os
import time
from lazy import requests
from paths import DATA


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
