import csv
import os
import re
import sys
from lazy import Image, ImageEnhance, ImageFilter, ImageOps, filedialog, simpledialog, tk
from paths import DATA, SCREENSHOTS


# ==========================================================================================
# FISH HEALTH TRACKER | PART 04 of 16 | SCREENSHOT LABELLING (label)
# ==========================================================================================
# Build a small fish-species image dataset from a few screenshots.
#
# Click Run: pick one or more screenshots, type the species shown in each, and every
# screenshot is turned into 20 filtered / cropped variations saved as
#
#     fish_dataset/<species>/<screenshot>_<variation>.jpg
#
# plus fish_dataset/labels.csv listing every image and its species.

OUTPUT_DIR = SCREENSHOTS
IMAGE_SIZE = 224  # same size the fish verifier trains on


def clean_name(text):
    """Turn 'Blue Discus!' into 'blue_discus' so it is safe as a folder name."""
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def choose_screenshots(root):
    """Open a file picker so the user can select one or more screenshots."""
    return root.tk.splitlist(filedialog.askopenfilenames(
        parent=root,
        title="Choose fish screenshots",
        initialdir=os.path.join(DATA, "screenshots"),
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.gif *.webp *.tif *.tiff")],
    ))


def ask_species(root, path):
    """Ask which species a screenshot shows (defaults to its file name)."""
    default = os.path.splitext(os.path.basename(path))[0]
    answer = simpledialog.askstring(
        "Species", f"Which fish species is in\n{os.path.basename(path)}?",
        initialvalue=default, parent=root,
    )
    return clean_name(answer) if answer else None


def crop_fraction(img, left, top, right, bottom):
    """Crop using fractions of the width/height (0.0 - 1.0)."""
    w, h = img.size
    return img.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))


def add_noise(img, amount=0.15):
    """Blend in random grain, like a noisy camera."""
    noise = Image.effect_noise(img.size, 60).convert("RGB")
    return Image.blend(img, noise, amount)


def tint(img, r, g, b):
    """Scale each colour channel, e.g. extra blue/green for murky water."""
    red, green, blue = img.split()
    return Image.merge("RGB", (
        red.point(lambda v: min(255, int(v * r))),
        green.point(lambda v: min(255, int(v * g))),
        blue.point(lambda v: min(255, int(v * b))),
    ))


# 20 different filter / crop combinations. They stay realistic (lighting, water colour,
# blur, framing) so the fish still looks like the same species.
VARIATIONS = {
    "01_original": lambda img: img,
    "02_mirror": lambda img: ImageOps.mirror(img),
    # rotate, then trim the edges so no black corners are left
    "03_rotate_left": lambda img: crop_fraction(img.rotate(15), 0.1, 0.1, 0.9, 0.9),
    "04_rotate_right": lambda img: crop_fraction(img.rotate(-15), 0.1, 0.1, 0.9, 0.9),
    "05_bright": lambda img: ImageEnhance.Brightness(img).enhance(1.4),
    "06_dark": lambda img: ImageEnhance.Brightness(img).enhance(0.6),
    "07_high_contrast": lambda img: ImageEnhance.Contrast(img).enhance(1.6),
    "08_low_contrast": lambda img: ImageEnhance.Contrast(img).enhance(0.6),
    "09_saturated": lambda img: ImageEnhance.Color(img).enhance(1.8),
    "10_faded_color": lambda img: ImageEnhance.Color(img).enhance(0.4),
    "11_grayscale": lambda img: ImageOps.grayscale(img).convert("RGB"),
    "12_blur": lambda img: img.filter(ImageFilter.GaussianBlur(radius=2)),
    "13_sharpen": lambda img: img.filter(ImageFilter.SHARPEN),
    "14_noise": lambda img: add_noise(img),
    "15_blue_water": lambda img: tint(img, 0.8, 0.95, 1.25),
    "16_green_water": lambda img: tint(img, 0.85, 1.2, 0.9),
    "17_crop_center_zoom": lambda img: crop_fraction(img, 0.15, 0.15, 0.85, 0.85),
    "18_crop_left": lambda img: crop_fraction(img, 0.0, 0.1, 0.8, 0.9),
    "19_crop_right": lambda img: crop_fraction(img, 0.2, 0.1, 1.0, 0.9),
    "20_crop_zoom_blur": lambda img: crop_fraction(img, 0.2, 0.2, 0.8, 0.8).filter(
        ImageFilter.GaussianBlur(radius=1.5)
    ),
}


def fht_label():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    # 1. Pick the screenshots (command-line paths if given, otherwise a file picker)
    paths = sys.argv[1:] or choose_screenshots(root)
    if not paths:
        sys.exit("No screenshots selected.")

    # 2. Label each screenshot with its species
    labelled = []
    for path in paths:
        if not os.path.isfile(path):
            print(f"Skipping missing file: {path}")
            continue
        species = ask_species(root, path)
        if not species:
            print(f"Skipping {os.path.basename(path)} (no species given)")
            continue
        labelled.append((path, species))
    root.destroy()

    if not labelled:
        sys.exit("Nothing to do.")

    # 3. Make the variations and record them in labels.csv
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    labels_path = os.path.join(OUTPUT_DIR, "labels.csv")
    new_file = not os.path.exists(labels_path)
    total = 0

    with open(labels_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["image", "species", "source", "variation"])

        for path, species in labelled:
            img = Image.open(path).convert("RGB")
            img = ImageOps.fit(img, (min(img.size),) * 2)  # square it once, centred on the fish
            stem = clean_name(os.path.splitext(os.path.basename(path))[0])
            species_dir = os.path.join(OUTPUT_DIR, species)
            os.makedirs(species_dir, exist_ok=True)

            for name, transform in VARIATIONS.items():
                result = transform(img).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
                out_path = os.path.join(species_dir, f"{stem}_{name}.jpg")
                result.save(out_path, quality=95)
                writer.writerow([os.path.relpath(out_path, OUTPUT_DIR), species,
                                 os.path.basename(path), name])
                total += 1

            print(f"{os.path.basename(path)} -> {species}: {len(VARIATIONS)} images")

    print(f"Success! {total} images saved in '{OUTPUT_DIR}/' (labels in labels.csv)")
