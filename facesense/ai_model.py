"""Stage 2b of FaceSense: a pretrained CNN that reads the expression.

`models/emotion-ferplus-8.onnx` is the FER+ model from the ONNX Model Zoo
(Microsoft, MIT licence, 35 MB). It is a real convolutional network trained on
the FER+ crowd-labelled face dataset, and it runs on this machine through
onnxruntime — no API, no upload, no training here.

Why it is used: the blendshape scorer in `expression.py` is a transparent
mapping from MediaPipe's 52 blendshape scores to four classes. That mapping is
hand-written, so it can only be as good as the hand rules. This model was
trained end-to-end on labelled faces, so it adds an independent, learned opinion
about the expression. The two are fused in `expression.fuse_ai`.

FER+ classes (in the model's output order):
    neutral, happiness, surprise, sadness, anger, disgust, fear, contempt

It has **no pain class**. Pain is supported indirectly (fear / sadness /
disgust) and its weight is capped in CONFIG["ai"], so pain still needs the
blendshape evidence (shut eyes, raised upper lip, wrinkled nose) to appear.

If onnxruntime or the model file is missing, `ExpressionAI.available` is False
and the app silently keeps the blendshape-only path.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "emotion-ferplus-8.onnx"

# The order the FER+ network was trained with.
AI_CLASSES = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
)

INPUT_SIZE = 64
CROP_MARGIN = 0.10  # expand the face box by 10% so brows/chin are included


def _aligned_gray(frame_bgr: np.ndarray, geom, size: int = INPUT_SIZE) -> np.ndarray | None:
    """Return an eye-aligned, square, 64x64 grayscale crop of the face.

    FER+ was trained on upright, roughly square face crops. Phone video of a
    person lying down is usually rolled by 30-90 degrees, so the crop is rotated
    until the line between the eye centres is horizontal. cv2.getRectSubPix
    handles borders (it replicates edge pixels) so a face at the frame edge does
    not crash the crop.
    """
    height, width = frame_bgr.shape[:2]
    x, y, w, h = geom.bbox
    if w < 20 or h < 20:
        return None

    left_eye = geom.points.get("left_eye_center")
    right_eye = geom.points.get("right_eye_center")
    angle = 0.0
    if left_eye is not None and right_eye is not None:
        dx = float(left_eye[0]) - float(right_eye[0])
        dy = float(left_eye[1]) - float(right_eye[1])
        if abs(dx) + abs(dy) > 1.0:
            angle = math.degrees(math.atan2(dy, dx))

    centre = (x + w / 2.0, y + h / 2.0)
    if abs(angle) > 1.0:
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        frame_bgr = cv2.warpAffine(
            frame_bgr,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    side = int(max(w, h) * (1.0 + 2.0 * CROP_MARGIN))
    side = max(side, 24)
    square = cv2.getRectSubPix(frame_bgr, (side, side), centre)
    if square is None or square.size == 0:
        return None
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    values -= values.max()
    exp = np.exp(values)
    return exp / max(exp.sum(), 1e-9)


class ExpressionAI:
    """The bundled FER+ CNN, loaded once per process.

    `predict` is safe to call from several threads (onnxruntime serialises Run
    internally) and returns None on any failure instead of raising, so a bad
    crop can never break the live stream.
    """

    def __init__(self, model_path: Path | str = MODEL_PATH, threads: int = 2) -> None:
        self.model_path = Path(model_path)
        self.available = False
        self.error = ""
        self._session = None
        self._input = ""
        self._output = ""
        self._errors = 0

        if not self.model_path.exists():
            self.error = f"Expression model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.log_severity_level = 3  # warnings only: keep the console clean
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            self._input = self._session.get_inputs()[0].name
            self._output = self._session.get_outputs()[0].name
            self.available = True
        except Exception as exc:  # missing wheel, bad file, unsupported CPU
            self.error = f"Expression model unavailable: {exc}"
            self._session = None

    # -- inference -------------------------------------------------------------
    def predict_frame(self, frame_bgr: np.ndarray, geom) -> dict[str, float] | None:
        """Eight FER+ probabilities for the face in ``frame_bgr``, or None."""
        if not self.available:
            return None
        crop = _aligned_gray(frame_bgr, geom)
        if crop is None:
            return None
        return self.predict_crop(crop)

    def predict_crop(self, gray: np.ndarray) -> dict[str, float] | None:
        """Probability dict for an already-cropped 64x64 (or larger) gray face."""
        if not self.available:
            return None
        try:
            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            if gray.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                gray = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
            tensor = gray.astype(np.float32).reshape(1, 1, INPUT_SIZE, INPUT_SIZE)
            logits = self._session.run([self._output], {self._input: tensor})[0]
            probs = _softmax(logits)
            self._errors = 0
            return {name: float(value) for name, value in zip(AI_CLASSES, probs)}
        except Exception as exc:
            self._errors += 1
            self.error = f"inference failed: {exc}"
            return None

    @property
    def top_class(self) -> str:
        return AI_CLASSES[0]

    def describe(self) -> str:
        if self.available:
            return "FER+ CNN (onnxruntime, on-device)"
        return "unavailable — blendshape path only"
