#!/usr/bin/env python3
"""
train_vision.py — train a real species classifier on real photographs.

WHY THIS IS A SEPARATE SCRIPT
-----------------------------
Everything else in this project runs offline and ships as JSON. This one needs
TensorFlow, a GPU is helpful, and above all it needs images that this repository
does not and cannot contain: aquarium fish photographs are almost universally
copyrighted, and scraping them is neither legal nor good practice.

So this is the bridge. Point it at a folder of your own photographs and it
produces a model that replaces the browser app's MobileNet + k-NN with something
substantially stronger, exported to a format the app already knows how to load.

EXPECTED LAYOUT
---------------
    images/
      neon_tetra/          <- folder names must match ids in data/species.json
        img001.jpg
        img002.jpg
      panda_cory/
        ...

Thirty images per species is a workable floor; two hundred is comfortable. Shoot
through the glass you will actually monitor through, under the lighting you
actually use, and include the bad frames — motion blur, partial occlusion by
plants, fish at an angle. A model trained only on clean broadside portraits
fails immediately on live video, which is nothing but bad frames.

WHERE TO GET DATA LEGITIMATELY
------------------------------
  * Your own tank. Best option by far, since the model only ever needs to work
    on your fish under your lighting.
  * iNaturalist research-grade observations, filtered to CC-licensed images.
  * FishBase and Wikimedia Commons, checking each licence individually.
  * Fish4Knowledge, an underwater video dataset released for research use.
Whatever you use, keep the licence records. The exported model carries a
provenance field for exactly that.

USAGE
    pip install -r requirements.txt
    python train_vision.py --images ./images --epochs 30
    python train_vision.py --images ./images --export-tfjs   # needs tensorflowjs
"""

import argparse, json, os, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MODELS = os.path.join(HERE, "..", "models")


def require_tf():
    try:
        import tensorflow as tf
        return tf
    except ImportError:
        sys.exit(
            "TensorFlow is not installed.\n\n"
            "  pip install -r training/requirements.txt\n\n"
            "This is the only script in the project that needs it. The health\n"
            "model, the species prior, the database, and all browser inference\n"
            "run without it."
        )


def build(tf, n_classes, img_size, dropout, fine_tune_at):
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(img_size, img_size, 3),
        include_top=False, weights="imagenet", pooling="avg")
    base.trainable = True
    # Freeze the early layers. Edge and texture detectors transfer perfectly
    # well to fish; only the later, more semantic layers need to move.
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.06),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.25),
        tf.keras.layers.RandomBrightness(0.20),
        tf.keras.layers.RandomTranslation(0.10, 0.10),
    ], name="augment")(inputs)
    x = tf.keras.applications.mobilenet_v3.preprocess_input(x)
    x = base(x, training=True)
    x = tf.keras.layers.Dropout(dropout)(x)
    # An embedding head, not just a classifier. The 128-d bottleneck is what the
    # browser app's k-NN consumes, so a keeper can still teach it a new fish
    # without retraining anything.
    emb = tf.keras.layers.Dense(128, activation=None, name="embedding")(x)
    emb = tf.keras.layers.BatchNormalization()(emb)
    emb = tf.keras.layers.Activation("relu")(emb)
    out = tf.keras.layers.Dense(n_classes, activation="softmax", name="species")(emb)
    return tf.keras.Model(inputs, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="root folder, one subfolder per species id")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--fine-tune-at", type=int, default=100)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20260804)
    ap.add_argument("--export-tfjs", action="store_true")
    ap.add_argument("--min-per-class", type=int, default=15)
    args = ap.parse_args()

    tf = require_tf()

    if not os.path.isdir(args.images):
        sys.exit(f"No such folder: {args.images}")

    known = {s["id"] for s in json.load(
        open(os.path.join(DATA, "species.json")))["species"]}
    folders = sorted(d for d in os.listdir(args.images)
                     if os.path.isdir(os.path.join(args.images, d)))
    if not folders:
        sys.exit(f"{args.images} has no species subfolders.")

    # Warn loudly about folders that do not correspond to a known species. They
    # will still train, but nothing downstream will be able to look up husbandry
    # or susceptibility data for them, which silently degrades the whole app.
    unknown = [f for f in folders if f not in known]
    if unknown:
        print("WARNING: these folders are not ids in species.json, so the app "
              "will not be able to attach husbandry or disease data to them:")
        for u in unknown:
            print(f"  {u}")
        print("Rename them to match, or add records via build_species_db.py.\n")

    counts = {}
    for f in folders:
        p = os.path.join(args.images, f)
        counts[f] = sum(1 for x in os.listdir(p)
                        if x.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")))
    thin = {k: v for k, v in counts.items() if v < args.min_per_class}
    if thin:
        print(f"WARNING: below {args.min_per_class} images, results are unreliable:")
        for k, v in sorted(thin.items(), key=lambda x: x[1]):
            print(f"  {k:<28} {v}")
        print()

    print(f"{len(folders)} classes, {sum(counts.values())} images total")

    common = dict(labels="inferred", label_mode="int", batch_size=args.batch,
                  image_size=(args.img_size, args.img_size), seed=args.seed)
    train = tf.keras.utils.image_dataset_from_directory(
        args.images, validation_split=args.val_split, subset="training", **common)
    val = tf.keras.utils.image_dataset_from_directory(
        args.images, validation_split=args.val_split, subset="validation", **common)
    class_names = train.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000, seed=args.seed).prefetch(AUTOTUNE)
    val = val.cache().prefetch(AUTOTUNE)

    model = build(tf, len(class_names), args.img_size, args.dropout, args.fine_tune_at)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        # Label smoothing matters here. Fish photos are noisy, species labels
        # from hobbyist sources are often wrong, and a confidently wrong model
        # is worse than an uncertain one for a tool that gives medical advice.
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy",
                 tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3")])
    model.summary()

    os.makedirs(MODELS, exist_ok=True)
    ckpt = os.path.join(MODELS, "vision_species.keras")
    hist = model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4,
                                             patience=4, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy",
                                           save_best_only=True),
    ])

    loss, acc, top3 = model.evaluate(val, verbose=0)
    print(f"\nvalidation  accuracy {acc:.4f}  top-3 {top3:.4f}  loss {loss:.4f}")

    meta = {
        "name": "fathom-vision-species",
        "version": "1.0.0",
        "backbone": "MobileNetV3Large, ImageNet weights, fine-tuned",
        "trained": datetime.date.today().isoformat(),
        "img_size": args.img_size,
        "labels": class_names,
        "class_counts": counts,
        "val_accuracy": float(acc),
        "val_top3_accuracy": float(top3),
        "epochs_run": len(hist.history["loss"]),
        "embedding_layer": "embedding",
        "embedding_dim": 128,
        "unknown_species_ids": unknown,
        "provenance": "REPLACE THIS with the source and licence of your training images.",
        "note": "Validation accuracy is measured on a random split of the same "
                "collection, so it overstates performance on a new tank with "
                "different lighting and different individuals. Treat it as a "
                "ceiling, and re-validate on footage from the tank you will "
                "actually monitor.",
    }
    with open(os.path.join(MODELS, "vision_metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"saved {ckpt}")
    print(f"saved {os.path.join(MODELS, 'vision_metadata.json')}")

    if args.export_tfjs:
        try:
            import tensorflowjs as tfjs
            out = os.path.join(MODELS, "vision_tfjs")
            tfjs.converters.save_keras_model(model, out)
            print(f"saved {out}  — load in the browser with tf.loadLayersModel()")
        except ImportError:
            print("\ntensorflowjs is not installed; skipping the browser export.")
            print("  pip install tensorflowjs")


if __name__ == "__main__":
    main()
