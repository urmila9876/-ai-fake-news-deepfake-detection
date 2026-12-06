"""
Media screening module.

Important: this starter project does NOT contain a trained deepfake model.
It checks that an image/video can be opened and reports basic technical
information. It does not claim that the media is real or fake.
A trained deepfake classifier must be integrated for an actual prediction.
"""
import os

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def analyze_media(path):
    ext = os.path.splitext(path)[1].lower()
    size_kb = round(os.path.getsize(path) / 1024, 2)

    try:
        import cv2
    except ImportError:
        return {
            "status": "OpenCV not installed",
            "details": "Run: pip install opencv-python",
            "size_kb": size_kb,
            "is_model": False
        }

    if ext in IMAGE_EXTENSIONS:
        image = cv2.imread(path)
        if image is None:
            return {"status": "Could not read image", "details": "Please upload a valid image.",
                    "size_kb": size_kb, "is_model": False}
        height, width = image.shape[:2]
        return {
            "status": "Media uploaded and checked",
            "details": f"Image dimensions: {width} × {height} pixels. No trained deepfake model is configured, so authenticity cannot be determined.",
            "size_kb": size_kb,
            "is_model": False
        }

    if ext in VIDEO_EXTENSIONS:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {"status": "Could not read video", "details": "Please upload a valid video.",
                    "size_kb": size_kb, "is_model": False}
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        duration = round(frames / fps, 2) if fps and fps > 0 else "Unknown"
        return {
            "status": "Media uploaded and checked",
            "details": f"Video: {width} × {height} pixels, {frames} frames, duration about {duration} seconds. No trained deepfake model is configured, so authenticity cannot be determined.",
            "size_kb": size_kb,
            "is_model": False
        }

    return {"status": "Unsupported media", "details": "Unsupported file type.",
            "size_kb": size_kb, "is_model": False}
