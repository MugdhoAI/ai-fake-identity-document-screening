from pathlib import Path
import cv2
from insightface.app import FaceAnalysis

ROOT = Path(__file__).resolve().parents[1]

IMAGE = (
    ROOT
    / "datasets"
    / "identity"
    / "images"
    / "person_0001_reference.png"
)

print("Testing:")
print(IMAGE)
print("Exists:", IMAGE.exists())

image = cv2.imread(str(IMAGE))

if image is None:
    raise RuntimeError("Could not read image.")

print("Image size:", image.shape)

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

# Much faster for this test
app.prepare(
    ctx_id=0,
    det_size=(640, 640)
)

faces = app.get(image)

print("\nFaces detected:", len(faces))

for i, face in enumerate(faces):
    print(
        f"Face {i + 1}: "
        f"bbox={face.bbox}, "
        f"embedding_size={len(face.embedding)}"
    )