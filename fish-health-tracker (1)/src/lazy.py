# ==========================================================================================
# FISH HEALTH TRACKER | SHARED | LAZY IMPORTS
# ==========================================================================================
# Third-party libraries, imported only the first time something actually uses them - so a plain
# "track" run doesn't pull in the training and window libraries (torch, open_clip, scikit-learn,
# tkinter, PIL) before they're needed.

import importlib


class _Lazy:
    """Imports on first use, so the live tracker doesn't load the training and window libraries."""

    def __init__(self, module, name=None):
        self._module, self._name = module, name

    def _get(self):
        found = importlib.import_module(self._module)
        return getattr(found, self._name) if self._name else found

    def __getattr__(self, attr):
        return getattr(self._get(), attr)

    def __call__(self, *args, **kwargs):
        return self._get()(*args, **kwargs)


cv2 = _Lazy("cv2")
np = _Lazy("numpy")
requests = _Lazy("requests")
tk = _Lazy("tkinter")
filedialog = _Lazy("tkinter.filedialog")
simpledialog = _Lazy("tkinter.simpledialog")
Image = _Lazy("PIL.Image")
ImageEnhance = _Lazy("PIL.ImageEnhance")
ImageFilter = _Lazy("PIL.ImageFilter")
ImageOps = _Lazy("PIL.ImageOps")
ImageTk = _Lazy("PIL.ImageTk")
LogisticRegression = _Lazy("sklearn.linear_model", "LogisticRegression")
accuracy_score = _Lazy("sklearn.metrics", "accuracy_score")
classification_report = _Lazy("sklearn.metrics", "classification_report")
confusion_matrix = _Lazy("sklearn.metrics", "confusion_matrix")
