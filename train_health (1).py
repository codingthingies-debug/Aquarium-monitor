#!/usr/bin/env python3
"""
train_health.py — trains the health triage classifier and exports it for the browser.

Architecture: standardise -> Dense(64, relu) -> Dense(32, relu) -> Dense(19, softmax)

Small on purpose. The input is nine features distilled from a hand-authored
table; a larger network would memorise the sampler rather than learn the
structure, and the whole model has to ship as JSON that parses in a browser
in under a millisecond.

Outputs:
    models/health_model.json     weights, scaler, labels — plain JSON, no runtime dep
    models/health_metrics.json   held-out performance, per class
    models/health_report.txt     human-readable evaluation
    models/confusion_matrix.csv  full confusion matrix on the test split
"""

import json, os, argparse
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, top_k_accuracy_score, log_loss)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MODELS = os.path.join(HERE, "..", "models")


def expected_calibration_error(y_true, proba, bins=15):
    """ECE: gap between stated confidence and observed accuracy. A model that
    says 80% should be right 80% of the time. For a triage tool this matters
    more than raw accuracy — an overconfident wrong answer costs a fish."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260804)
    ap.add_argument("--max-iter", type=int, default=320)
    args = ap.parse_args()

    tdir = os.path.join(DATA, "training")
    meta = json.load(open(os.path.join(tdir, "dataset_meta.json")))
    labels = meta["labels"]
    features = meta["features"]

    tr = np.load(os.path.join(tdir, "train.npz"))
    va = np.load(os.path.join(tdir, "val.npz"))
    te = np.load(os.path.join(tdir, "test.npz"))

    Xtr, ytr = tr["X"], tr["y"]
    Xva, yva = va["X"], va["y"]
    Xte, yte = te["X"], te["y"]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = map(scaler.transform, (Xtr, Xva, Xte))

    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")
    print(f"{len(features)} features -> {len(labels)} classes\n")

    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=3e-4,
        batch_size=256,
        learning_rate_init=1.5e-3,
        max_iter=args.max_iter,
        early_stopping=True,
        n_iter_no_change=18,
        validation_fraction=0.12,
        random_state=args.seed,
        verbose=False,
    )
    clf.fit(Xtr_s, ytr)
    print(f"converged after {clf.n_iter_} epochs, final loss {clf.loss_:.4f}")

    def evaluate(X, y, name):
        proba = clf.predict_proba(X)
        pred = proba.argmax(axis=1)
        acc = accuracy_score(y, pred)
        top3 = top_k_accuracy_score(y, proba, k=3, labels=np.arange(len(labels)))
        ll = log_loss(y, proba, labels=np.arange(len(labels)))
        ece = expected_calibration_error(y, proba)
        print(f"{name:<6} acc {acc:.4f}  top3 {top3:.4f}  logloss {ll:.4f}  ECE {ece:.4f}")
        return dict(accuracy=float(acc), top3_accuracy=float(top3),
                    log_loss=float(ll), ece=float(ece)), proba, pred

    print()
    m_va, _, _ = evaluate(Xva_s, yva, "val")
    m_te, proba_te, pred_te = evaluate(Xte_s, yte, "test")

    # Urgency-level accuracy: getting the specific condition wrong matters far
    # less than getting the urgency wrong. Calling velvet when it is ich is a
    # small error; calling either of them "healthy" is the one that kills.
    conds = json.load(open(os.path.join(DATA, "conditions.json")))["conditions"]
    urg = {c["id"]: c["urgency"] for c in conds}
    order = {"none": 0, "routine": 1, "urgent": 2, "emergency": 3}
    u_true = np.array([order[urg[labels[i]]] for i in yte])
    u_pred = np.array([order[urg[labels[i]]] for i in pred_te])
    urg_acc = float((u_true == u_pred).mean())
    # Undercall: predicted less urgent than truth. This is the dangerous error.
    undercall = float((u_pred < u_true).mean())
    missed_emergency = float(((u_true == 3) & (u_pred < 2)).mean())
    print(f"\nurgency-level accuracy {urg_acc:.4f}")
    print(f"undercalled urgency     {undercall:.4f}")
    print(f"emergency missed badly  {missed_emergency:.4f}")

    print("\n" + classification_report(yte, pred_te, target_names=labels,
                                       digits=3, zero_division=0))

    cm = confusion_matrix(yte, pred_te, labels=np.arange(len(labels)))

    os.makedirs(MODELS, exist_ok=True)

    # ---- export weights as plain JSON ------------------------------------
    # sklearn stores coefs_ as (in, out) which is exactly what a JS forward
    # pass wants for x @ W + b, so no transpose is needed.
    export = {
        "name": "fathom-health-triage",
        "version": "1.0.0",
        "task": "multiclass condition triage from nine vision-derived features",
        "features": features,
        "labels": labels,
        "architecture": ["standardize", "dense_64_relu", "dense_32_relu",
                         "dense_%d_softmax" % len(labels)],
        "scaler": {"mean": scaler.mean_.round(6).tolist(),
                   "scale": scaler.scale_.round(6).tolist()},
        "layers": [
            {"W": np.round(w, 5).tolist(), "b": np.round(b, 5).tolist()}
            for w, b in zip(clf.coefs_, clf.intercepts_)
        ],
        "true_prevalence": {c["id"]: c["prevalence"] for c in conds},
        "training_prior": "sqrt-flattened; multiply logits by true/training prior ratio to recover calibrated absolute probabilities",
        "disclaimer": "Distilled from a hand-authored clinical table, not trained on labelled real-world video. Supports triage, not diagnosis.",
    }
    p = os.path.join(MODELS, "health_model.json")
    with open(p, "w") as f:
        json.dump(export, f)
    size_kb = os.path.getsize(p) / 1024
    n_params = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)
    print(f"\nhealth_model.json  {n_params:,} parameters, {size_kb:.0f} KB")

    metrics = {
        "val": m_va, "test": m_te,
        "urgency_accuracy": urg_acc,
        "urgency_undercall_rate": undercall,
        "emergency_severely_missed_rate": missed_emergency,
        "epochs": int(clf.n_iter_),
        "parameters": int(n_params),
        "per_class": {},
    }
    rep = classification_report(yte, pred_te, target_names=labels,
                                output_dict=True, zero_division=0)
    for lab in labels:
        metrics["per_class"][lab] = {k: round(float(v), 4)
                                     for k, v in rep[lab].items()}
    with open(os.path.join(MODELS, "health_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)

    with open(os.path.join(MODELS, "confusion_matrix.csv"), "w") as f:
        f.write("true\\pred," + ",".join(labels) + "\n")
        for i, lab in enumerate(labels):
            f.write(lab + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")

    with open(os.path.join(MODELS, "health_report.txt"), "w") as f:
        f.write("Fathom health triage model — evaluation\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Architecture   9 -> 64 -> 32 -> {len(labels)}  ({n_params:,} parameters)\n")
        f.write(f"Trained on     {len(ytr):,} synthetic samples over {len(labels)} conditions\n")
        f.write(f"Epochs         {clf.n_iter_}\n\n")
        f.write(f"Test accuracy          {m_te['accuracy']:.4f}\n")
        f.write(f"Test top-3 accuracy    {m_te['top3_accuracy']:.4f}\n")
        f.write(f"Expected calib. error  {m_te['ece']:.4f}\n")
        f.write(f"Urgency accuracy       {urg_acc:.4f}\n")
        f.write(f"Urgency undercall      {undercall:.4f}\n")
        f.write(f"Emergency missed       {missed_emergency:.4f}\n\n")
        f.write("WHAT THESE NUMBERS MEAN\n")
        f.write("-" * 72 + "\n")
        f.write(
            "These measure how well the network learned the clinical table it was\n"
            "distilled from. They are NOT accuracy on real fish, and must never be\n"
            "quoted as such. No labelled real-world aquarium video was used at any\n"
            "point. Confusions between conditions that share a presentation (ich vs\n"
            "velvet, fin rot vs nipping injury, dropsy vs Malawi bloat) are expected\n"
            "and correct behaviour — those pairs genuinely cannot be separated from\n"
            "video, and the model surfaces both rather than guessing.\n\n")
        f.write(classification_report(yte, pred_te, target_names=labels,
                                      digits=3, zero_division=0))
    print("health_metrics.json, health_report.txt, confusion_matrix.csv written")


if __name__ == "__main__":
    main()
