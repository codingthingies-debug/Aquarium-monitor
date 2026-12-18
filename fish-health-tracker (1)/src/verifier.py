import base64
import os
import pickle
import zlib
from lazy import cv2, np
from paths import MODELS
from embedded_models import EMBEDDED_MODELS


# ==========================================================================================
# FISH HEALTH TRACKER | PART 03 of 16 | SNAPSHOT VERIFIER
# ==========================================================================================
# Snapshot verifier: zoomed-in crops of tracked objects -> fish / shrimp / snail / plant / background.
#
# CLIP (ViT-B/32, trained on internet images) turns each crop into an embedding, and a small
# classifier trained by train-verifier on freshwater photos/videos + your own tank decides.

MODEL_PATH = os.path.join(MODELS, "verifier.pkl")
BOTTOM_MODEL_PATH = os.path.join(MODELS, "bottom.pkl")   # pleco / corydoras / other_fish / not_fish
CLASSES = ["fish", "shrimp", "snail", "plant", "background"]


def load_model(path):
    """The trained file if there is one (your latest training), otherwise the copy in PART 15."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    packed = EMBEDDED_MODELS.get(os.path.basename(path))
    return pickle.loads(zlib.decompress(base64.b64decode(packed))) if packed else None


class Embedder:
    """CLIP image embeddings (L2-normalised)."""

    def __init__(self):
        import open_clip
        import torch

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model = self.model.to(self.device).eval()

    def __call__(self, crops_bgr, batch=64):
        from PIL import Image

        out = []

        for i in range(0, len(crops_bgr), batch):
            imgs = [self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                    for c in crops_bgr[i:i + batch]]
            with self.torch.no_grad():
                feats = self.model.encode_image(self.torch.stack(imgs).to(self.device)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            out.append(feats.cpu().numpy())

        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


class Verifier:
    """Loads the trained classifier. predict(crops) -> list of (label, confidence)."""

    def __init__(self, path=MODEL_PATH, bottom_path=BOTTOM_MODEL_PATH):
        self.clf = load_model(path)
        if self.clf is None:
            raise FileNotFoundError(path)
        self.bottom = load_model(bottom_path)
        self.embed = Embedder()

    def check(self, crops_bgr):
        """Several crops of ONE object -> (label, confidence, kind, kind confidence), their
        probabilities averaged. kind is pleco / corydoras / other_fish / not_fish, or None
        without a pleco / corydoras model."""
        feats = self.embed(crops_bgr)
        probs = self.clf.predict_proba(feats).mean(0)
        label, conf = self.clf.classes_[probs.argmax()], float(probs.max())
        if self.bottom is None:
            return label, conf, None, 0.0
        probs = self.bottom.predict_proba(feats).mean(0)
        return label, conf, self.bottom.classes_[probs.argmax()], float(probs.max())

    def predict(self, crops_bgr):
        if not crops_bgr:
            return []
        probs = self.clf.predict_proba(self.embed(crops_bgr))
        return [(self.clf.classes_[i], float(p[i])) for p, i in zip(probs, probs.argmax(1))]
