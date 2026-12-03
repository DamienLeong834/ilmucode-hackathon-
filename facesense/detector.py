"""Stage 1 of FaceSense: find the largest face and extract facial geometry.

Three backends, best first:
1. MediaPipe FaceLandmarker (tasks API) with the bundled 3.7 MB model. It returns
   478 landmarks *and* 52 ARKit-style blendshape scores, which the classifier
   uses directly. This is the default and by far the most reliable.
2. MediaPipe FaceMesh (468 landmarks) if the task model cannot be loaded.
3. OpenCV Haar cascade: bounding box only; landmark positions are approximated
   from standard proportions, so expressions cannot be read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Bundled FaceLandmarker model (Apache 2.0, from the MediaPipe model zoo).
MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

# --- MediaPipe FaceMesh landmark indices (468-point topology) ----------------
# Names are from the viewer's perspective ("right_eye" is on the image's left).
MESH_POINTS: dict[str, int] = {
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "right_eye_upper": 159,
    "right_eye_lower": 145,
    "left_eye_inner": 362,
    "left_eye_outer": 263,
    "left_eye_upper": 386,
    "left_eye_lower": 374,
    "right_brow_inner": 107,
    "right_brow_mid": 66,
    "right_brow_outer": 70,
    "left_brow_inner": 336,
    "left_brow_mid": 293,
    "left_brow_outer": 300,
    "nose_bridge": 168,
    "nose_tip": 1,
    "nose_left": 129,
    "nose_right": 358,
    "mouth_left": 61,
    "mouth_right": 291,
    "mouth_upper": 13,
    "mouth_lower": 14,
    "mouth_upper_inner": 12,
    "mouth_lower_inner": 15,
    "chin": 152,
}

# Quality gates. A face smaller than this is too coarse to analyse, and the
# Laplacian variance / brightness limits catch blurry, dark or blown-out shots.
QUALITY = {
    "min_face_side_px": 110,
    "min_sharpness": 25.0,
    "min_brightness": 45.0,
    "max_brightness": 215.0,
}

# Detection runs on a downscaled copy so large photos stay fast; landmark
# coordinates are scaled back to the original resolution afterwards.
MAX_INFER_SIDE = 1280


@dataclass
class FaceGeometry:
    """The largest face in a frame, in original-frame pixel coordinates."""

    bbox: tuple[int, int, int, int]  # x, y, w, h
    points: dict[str, np.ndarray]  # named landmarks, shape (2,)
    landmarks: np.ndarray | None  # full mesh, None for the Haar fallback
    source: str  # "mediapipe" or "haar"
    n_faces: int = 1
    blendshapes: dict[str, float] | None = None  # 52 ARKit-style scores, 0..1


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Return an 8-bit 3-channel BGR view of any common image."""
    if frame is None or frame.size == 0:
        raise ValueError("Empty frame")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _bbox_from_points(pts: np.ndarray) -> tuple[int, int, int, int]:
    """Axis-aligned box around a point cloud, padded by 8% of its size."""
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    pad_x = 0.08 * (x_max - x_min)
    pad_y = 0.08 * (y_max - y_min)
    x0 = int(max(x_min - pad_x, 0))
    y0 = int(max(y_min - pad_y, 0))
    return x0, y0, int(x_max - x_min + 2 * pad_x), int(y_max - y_min + 2 * pad_y)


def _largest(points_and_shapes: list[tuple]) -> tuple:
    """Pick the entry whose landmark cloud has the biggest area."""
    return max(
        points_and_shapes,
        key=lambda item: (item[0][:, 0].max() - item[0][:, 0].min())
        * (item[0][:, 1].max() - item[0][:, 1].min()),
    )


def _synthetic_points(bbox: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    """Approximate landmarks from a face box using average facial proportions.

    Only used by the Haar fallback. These positions do not move with the
    person's expression, so the classifier treats them as "unknown".
    """

    x, y, w, h = bbox

    def p(fx: float, fy: float) -> np.ndarray:
        return np.array([x + fx * w, y + fy * h], dtype=np.float32)

    points = {
        "right_eye_outer": p(0.24, 0.42),
        "right_eye_inner": p(0.44, 0.42),
        "right_eye_upper": p(0.34, 0.39),
        "right_eye_lower": p(0.34, 0.45),
        "left_eye_inner": p(0.56, 0.42),
        "left_eye_outer": p(0.76, 0.42),
        "left_eye_upper": p(0.66, 0.39),
        "left_eye_lower": p(0.66, 0.45),
        "right_brow_inner": p(0.45, 0.33),
        "right_brow_mid": p(0.34, 0.31),
        "right_brow_outer": p(0.24, 0.33),
        "left_brow_inner": p(0.55, 0.33),
        "left_brow_mid": p(0.66, 0.31),
        "left_brow_outer": p(0.76, 0.33),
        "nose_bridge": p(0.50, 0.46),
        "nose_tip": p(0.50, 0.63),
        "nose_left": p(0.42, 0.62),
        "nose_right": p(0.58, 0.62),
        "mouth_left": p(0.36, 0.76),
        "mouth_right": p(0.64, 0.76),
        "mouth_upper": p(0.50, 0.73),
        "mouth_lower": p(0.50, 0.79),
        "mouth_upper_inner": p(0.50, 0.755),
        "mouth_lower_inner": p(0.50, 0.765),
        "chin": p(0.50, 0.98),
    }
    return points


def _eye_centers(points: dict[str, np.ndarray]) -> None:
    """Add the midpoints between each eye's corners to the points dict."""
    points["right_eye_center"] = (points["right_eye_outer"] + points["right_eye_inner"]) / 2
    points["left_eye_center"] = (points["left_eye_outer"] + points["left_eye_inner"]) / 2


class FaceDetector:
    """Detect the largest face and expose its geometry and blendshapes.

    ``backend`` is "mediapipe" or "haar"; ``landmark_model`` is "blendshapes",
    "mesh" or "none". Create one instance per app and reuse it: model start-up
    is the slow part.
    """

    def __init__(self) -> None:
        self.backend = "unavailable"
        self.landmark_model = "none"
        self.init_error = ""
        self._landmarker = None
        self._mesh = None
        self._haar: cv2.CascadeClassifier | None = None
        self._mp = None

        self._init_landmarker()
        if self._landmarker is None:
            self._init_mesh()
        if self._landmarker is None and self._mesh is None:
            self._init_haar()

    # -- setup -----------------------------------------------------------------
    def _init_landmarker(self) -> None:
        if not MODEL_PATH.exists():
            self.init_error = f"FaceLandmarker model not found: {MODEL_PATH}"
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=5,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.5,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
            self.backend = "mediapipe"
            self.landmark_model = "blendshapes"
        except Exception as exc:
            self.init_error = f"FaceLandmarker unavailable: {exc}"
            self._landmarker = None

    def _init_mesh(self) -> None:
        try:
            import mediapipe as mp

            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,  # every frame is independent
                max_num_faces=5,
                refine_landmarks=False,  # keep the plain 468-point mesh
                min_detection_confidence=0.5,
            )
            self.backend = "mediapipe"
            self.landmark_model = "mesh"
            self._mp = mp
        except Exception as exc:  # missing package, model or incompatible numpy
            self.init_error += f" | FaceMesh unavailable: {exc}"
            self._mesh = None

    def _init_haar(self) -> None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(path)
        if clf.empty():
            self.init_error += " | Haar cascade could not be loaded"
            self.backend = "unavailable"
            return
        self._haar = clf
        self.backend = "haar"
        self.landmark_model = "none"

    # -- public API ------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> FaceGeometry | None:
        """Return geometry for the largest face, or None if no face is found."""
        frame = _ensure_bgr(frame_bgr)
        if self._landmarker is not None:
            try:
                return self._detect_landmarker(frame)
            except Exception as exc:  # runtime failure: degrade instead of crash
                self.init_error = f"FaceLandmarker failed at runtime: {exc}"
                self._landmarker = None
                self._init_mesh()
        if self._mesh is not None:
            try:
                return self._detect_mesh(frame)
            except Exception as exc:
                self.init_error = f"FaceMesh failed at runtime: {exc}"
                self._mesh = None
                self._init_haar()
        if self._haar is None:
            raise RuntimeError("No face-detection backend could be initialised")
        return self._detect_haar(frame)

    def close(self) -> None:
        """Release MediaPipe resources (harmless to call twice)."""
        for resource in (self._landmarker, self._mesh):
            if resource is not None:
                resource.close()
        self._landmarker = None
        self._mesh = None

    # -- backends --------------------------------------------------------------
    def _resize(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        scale = min(1.0, MAX_INFER_SIDE / max(height, width))
        if scale >= 1.0:
            return frame, 1.0
        resized = cv2.resize(
            frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
        return resized, scale

    def _detect_landmarker(self, frame: np.ndarray) -> FaceGeometry | None:
        small, scale = self._resize(frame)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        faces = []
        for index, landmarks in enumerate(result.face_landmarks):
            pts = np.array(
                [[lm.x * small.shape[1], lm.y * small.shape[0]] for lm in landmarks],
                dtype=np.float32,
            ) / scale  # back to original-frame pixels
            shapes = None
            if result.face_blendshapes and index < len(result.face_blendshapes):
                shapes = {
                    category.category_name: float(category.score)
                    for category in result.face_blendshapes[index]
                }
            faces.append((pts, shapes))

        pts, blendshapes = _largest(faces)
        points = {name: pts[idx].copy() for name, idx in MESH_POINTS.items()}
        _eye_centers(points)
        return FaceGeometry(
            bbox=_bbox_from_points(pts),
            points=points,
            landmarks=pts,
            source="mediapipe",
            n_faces=len(faces),
            blendshapes=blendshapes,
        )

    def _detect_mesh(self, frame: np.ndarray) -> FaceGeometry | None:
        small, scale = self._resize(frame)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None

        faces = []
        for face in result.multi_face_landmarks:
            pts = np.array(
                [[lm.x * small.shape[1], lm.y * small.shape[0]] for lm in face.landmark],
                dtype=np.float32,
            ) / scale
            faces.append((pts, None))

        pts, _ = _largest(faces)
        points = {name: pts[idx].copy() for name, idx in MESH_POINTS.items()}
        _eye_centers(points)
        return FaceGeometry(
            bbox=_bbox_from_points(pts),
            points=points,
            landmarks=pts,
            source="mediapipe",
            n_faces=len(faces),
        )

    def _detect_haar(self, frame: np.ndarray) -> FaceGeometry | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(boxes) == 0:
            return None
        x, y, w, h = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
        bbox = (int(x), int(y), int(w), int(h))
        points = _synthetic_points(bbox)
        _eye_centers(points)
        return FaceGeometry(
            bbox=bbox, points=points, landmarks=None, source="haar", n_faces=len(boxes)
        )


def assess_quality(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> dict:
    """Check the face crop for blur, darkness, blow-out and tiny faces.

    Returns ``{"sharpness": float, "brightness": float, "warnings": [str]}``.
    The warnings are plain-language hints shown in the UI; they never block a
    result, they only tell the user why the estimate may be shaky.
    """
    x, y, w, h = bbox
    crop = frame_bgr[max(y, 0) : y + h, max(x, 0) : x + w]
    warnings: list[str] = []
    if crop.size == 0:
        return {"sharpness": 0.0, "brightness": 0.0, "warnings": ["Face crop is empty."]}

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    if min(w, h) < QUALITY["min_face_side_px"]:
        warnings.append("Face is small in frame — move closer for steadier readings.")
    if sharpness < QUALITY["min_sharpness"]:
        warnings.append("Image looks blurry — hold still and improve focus.")
    if brightness < QUALITY["min_brightness"]:
        warnings.append("Face is very dark — add light facing you.")
    if brightness > QUALITY["max_brightness"]:
        warnings.append("Face is overexposed — reduce direct sunlight or backlight.")
    return {"sharpness": sharpness, "brightness": brightness, "warnings": warnings}
