"""Run the configured ViT on portrait regions from the synthetic demo specimens.

The demo generator places its fictional portrait in this fixed rectangle. This
script intentionally calls the production `predict` function, so the model is
loaded by the same lazy cache used by the API.
"""
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.services.deepfake_model import predict
PORTRAIT = (70, 180, 330, 510)  # x1, y1, x2, y2 in generated demo cards

def main() -> None:
    examples = {
        "genuine_specimen": ROOT / "datasets/demo/demo_real_01.png",
        "altered_specimen": ROOT / "datasets/demo/demo_deepfake_01.png",
    }
    x1, y1, x2, y2 = PORTRAIT
    for name, path in examples.items():
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        result = predict(image[y1:y2, x1:x2])
        print(name, result["prediction"], result["manipulation_probability_estimate"], result["class_probabilities"])

if __name__ == "__main__":
    main()
