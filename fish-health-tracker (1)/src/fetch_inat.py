import csv
import os
import sys
import time
from lazy import requests
from paths import DATA


# ==========================================================================================
# FISH HEALTH TRACKER | PART 12 of 16 | DOWNLOADS (fetch-inat)
# ==========================================================================================
# Download Creative-Commons research-grade iNaturalist photos per class, with attribution.

def fht_fetch_inat():
    classes = {
        "fish": ["Nematobrycon palmeri", "Trigonostigma heteromorpha", "Hyphessobrycon herbertaxelrodi",
                 "Poecilia reticulata", "Corydoras"],
        "shrimp": ["Neocaridina davidi", "Caridina multidentata", "Macrobrachium"],
        "snail": ["Pomacea diffusa", "Vittina natalensis", "Planorbella", "Melanoides tuberculata", "Clea helena"],
        "plant": ["Echinodorus", "Ceratophyllum demersum", "Egeria densa", "Microsorum pteropus",
                  "Vallisneria", "Cabomba caroliniana"],
    }
    PER_TAXON = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    # aquarium-only species are rarely "research grade" in the wild: also accept captive/casual photos for these
    ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    if ONLY:
        classes = {c: [t for t in ts if t in ONLY] for c, ts in classes.items()}
    LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
    root = os.path.join(DATA, "inat")
    api = requests.Session(); api.headers["User-Agent"] = "fish-health-tracker (personal aquarium project)"

    with open(root + ("_attribution_extra.csv" if ONLY else "_attribution.csv"), "w", newline="") as fh:
        out = csv.writer(fh); out.writerow(["class", "taxon", "file", "license", "attribution", "observation"])
        for cls, taxa in classes.items():
            os.makedirs(os.path.join(root, cls), exist_ok=True)
            for taxon in taxa:
                got, page = 0, 1
                while got < PER_TAXON and page <= 5:
                    r = api.get("https://api.inaturalist.org/v1/observations", params=dict(
                        taxon_name=taxon, photo_license=LICENSES, **({} if ONLY else {"quality_grade": "research"}),
                        photos="true", per_page=100, page=page, order_by="votes"), timeout=60)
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
                        if got >= PER_TAXON: break
                    page += 1; time.sleep(1.0)
                print(f"{cls:6s} {taxon:32s} {got}", flush=True)
