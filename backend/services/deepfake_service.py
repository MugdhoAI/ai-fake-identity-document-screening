import numpy as np
from backend.services.deepfake_model import predict
from backend.services.identity_v2_service import get_face_analyzer

def analyze_deepfake(image: np.ndarray) -> dict:
    if image is None or image.size == 0:
        return {
            "status": "INVALID_IMAGE",
            "prediction": "INVALID IMAGE",
            "manipulation_probability_estimate": None,
            "face_count": 0,
            "face_detected": False,
            "note": "No valid image was provided for deepfake analysis.",
        }

    try:
        app = get_face_analyzer()
        faces = app.get(image)
    except Exception as exc:
        return {
            "status": "FACE_DETECTOR_ERROR",
            "prediction": "MODEL UNAVAILABLE",
            "manipulation_probability_estimate": None,
            "face_count": 0,
            "face_detected": False,
            "note": f"InsightFace face detection failed: {exc}",
        }
        
    if not faces:
        return {
            "status": "NO_FACE_DETECTED",
            "prediction": "NO FACE DETECTED",
            "manipulation_probability_estimate": None,
            "face_count": 0,
            "face_detected": False,
            "note": "No face region was available for deepfake-model analysis.",
        }
        
    # Get the largest face
    faces_sorted = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
    face = faces_sorted[0]
    box = face.bbox.astype(int)
    x1, y1, x2, y2 = box
    pad_w = max(int((x2 - x1) * 0.15), 5)
    pad_h = max(int((y2 - y1) * 0.15), 5)
    h, w = image.shape[:2]
    rx1 = max(0, x1 - pad_w)
    ry1 = max(0, y1 - pad_h)
    rx2 = min(w, x2 + pad_w)
    ry2 = min(h, y2 + pad_h)
    crop = image[ry1:ry2, rx1:rx2]

    if crop.size == 0:
         return {
            "status": "NO_FACE_DETECTED",
            "prediction": "NO FACE DETECTED",
            "manipulation_probability_estimate": None,
            "face_count": len(faces),
            "face_detected": False,
            "note": "Face crop resulted in an empty image.",
        }

    try:
        result = predict(crop)
        if isinstance(result, dict):
            result.update({
                "face_count": len(faces),
                "face_detected": True,
                "status": "SUCCESS"
            })
        return result
    except Exception as error:
        return {
            "status": "MODEL_UNAVAILABLE",
            "prediction": "MODEL UNAVAILABLE",
            "manipulation_probability_estimate": None,
            "face_count": len(faces),
            "face_detected": True,
            "note": "Face was detected but the deepfake checkpoint could not be loaded or executed.",
            "model_error": type(error).__name__,
            "model_error_message": str(error),
        }
