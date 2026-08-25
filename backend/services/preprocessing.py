from __future__ import annotations
import cv2
import numpy as np

def preprocess(image: np.ndarray) -> np.ndarray:
    """Create an analysis copy; callers preserve the original upload."""
    height, width = image.shape[:2]
    scale = min(1600 / max(height, width), 1.0)
    if scale < 1:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.fastNlMeansDenoisingColored(enhanced, None, 4, 4, 7, 21)
