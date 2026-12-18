import csv
import os
import sys
import time
from lazy import requests
from paths import DATA


# ==========================================================================================
# FISH HEALTH TRACKER | PART 13 of 16 | DOWNLOADS (fetch-pleco)
# ==========================================================================================
# Download Creative-Commons iNaturalist photos for models/bottom.pkl (see train-bottom), with attribution.
#
# Kept apart from fetch-inat, which rewrites its own attribution files each time it runs.
#
# Usage:  python fish_health_tracker.py fetch-pleco [photos per taxon]

def fht_fetch_pleco():
    classes = {
        "pleco": ["Ancistrus"],                  # bristlenose plecos; aquarium fish, so captive photos count
        "corydoras": ["Corydoras"],
        # same source as the two above, or the model could learn "sharp internet photo = pleco"
        "other_fish": ["Trigonostigma heteromorpha", "Hyphessobrycon herbertaxelrodi", "Poecilia reticulata",
                       "Nematobrycon palmeri", "Paracheirodon innesi"],
    }
    PER_TAXON = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
    root = os.path.join(DATA, "inat")
    api = requests.Session(); api.headers["User-Agent"] = "fish-health-tracker (personal aquarium project)"

    with open(os.path.join(DATA, "inat_attribution_pleco.csv"), "w", newline="") as fh:
        out = csv.writer(fh); out.writerow(["class", "taxon", "file", "license", "attribution", "observation"])
        for cls, taxa in classes.items():
            os.makedirs(os.path.join(root, cls), exist_ok=True)
            for taxon in taxa:
                got, page = 0, 1
                limit = PER_TAXON if len(taxa) == 1 else PER_TAXON // len(taxa)
                while got < limit and page <= 5:
                    r = api.get("https://api.inaturalist.org/v1/observations", params=dict(
                        taxon_name=taxon, photo_license=LICENSES, photos="true",
                        per_page=100, page=page, order_by="votes"), timeout=60)
                    r.raise_for_status(); results = r.json()["results"]
                    if not results: break
                    for obs in results:
                        for ph in obs["photos"][:1]:
                            if not ph.get("license_code"): continue
                            url = ph["url"].replace("square", "medium")
                            fn = f"{cls}/{taxon.replace(' ', '_')}_{ph['id']}.jpg"
                            path = os.path.join(root, fn)
                            if not os.path.exists(path):
                                img = api.get(url, timeout=60)
                                if img.status_code != 200: continue
                                open(path, "wb").write(img.content)
                            out.writerow([cls, taxon, fn, ph["license_code"], ph.get("attribution", ""), obs["uri"]])
                            got += 1
                        if got >= limit: break
                    page += 1; time.sleep(1.0)
                print(f"{cls:10s} {taxon:20s} {got}", flush=True)
