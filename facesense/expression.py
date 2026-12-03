"""Stage 2 of FaceSense: expression scoring.

Primary path: MediaPipe FaceLandmarker blendshapes. Those 52 ARKit-style scores
come from a neural model trained on tens of thousands of faces, so they
generalise to new faces far better than hand-measured landmark distances. We
read the expression-relevant ones, subtract a neutral baseline, and map the
deltas to NEUTRAL / ANGRY / PAIN / UNCOMFORTABLE with transparent weights.

Three things keep the decision honest:
  * a calibrated baseline (this person's relaxed face) plus its measured noise,
    which shifts every ramp above the person's own jitter;
  * gates, which veto combinations that mean something else — an open jaw while
    talking is not a pain grimace, and a smiling mouth is not discomfort;
  * an evidence count, which requires more than one strong cue before a class is
    allowed to dominate.

Fallback path: when only FaceMesh landmarks are available, the old geometric
landmark ratios are used. The Haar fallback (box only) reports UNCERTAIN.

Honest scope note: pain and discomfort are not standard emotion classes and
there is no clinically validated model behind this. The output is an estimate
for a demo, never a medical measurement.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

CLASSES = ("NEUTRAL", "ANGRY", "PAIN", "UNCOMFORTABLE")

# Typical relaxed-face blendshape scores. Used until the user calibrates their
# own neutral in the app; a calibrated baseline is a dict of raw scores.
DEFAULT_NEUTRAL_BLENDSHAPES: dict[str, float] = {
    "browDownLeft": 0.21,
    "browDownRight": 0.21,
    "browOuterUpLeft": 0.06,
    "browOuterUpRight": 0.06,
    "eyeSquintLeft": 0.40,
    "eyeSquintRight": 0.40,
    "eyeBlinkLeft": 0.145,
    "eyeBlinkRight": 0.145,
    "eyeWideLeft": 0.03,
    "eyeWideRight": 0.03,
    "jawOpen": 0.002,
    "mouthPressLeft": 0.011,
    "mouthPressRight": 0.011,
    "mouthFrownLeft": 0.0015,
    "mouthFrownRight": 0.0015,
    "mouthStretchLeft": 0.001,
    "mouthStretchRight": 0.001,
    "mouthShrugUpper": 0.022,
    "mouthUpperUpLeft": 0.0,
    "mouthUpperUpRight": 0.0,
    "mouthRollLower": 0.004,
    "mouthDimpleLeft": 0.01,
    "mouthDimpleRight": 0.01,
    "mouthSmileLeft": 0.02,
    "mouthSmileRight": 0.02,
    "cheekSquintLeft": 0.02,
    "cheekSquintRight": 0.02,
    "browInnerUp": 0.0,
    "noseSneerLeft": 0.0,
    "noseSneerRight": 0.0,
}

# Signal name -> blendshape base name. A base name with Left/Right variants in
# the scores is read as the mean of the pair; otherwise it is read directly.
SIGNAL_BLENDSHAPES: dict[str, str] = {
    "brow_lower": "browDown",
    "squint": "eyeSquint",
    "eyes_shut": "eyeBlink",
    "eye_wide": "eyeWide",
    "mouth_open": "jawOpen",
    "lip_press": "mouthPress",
    "mouth_roll": "mouthRollLower",
    "corner_droop": "mouthFrown",
    "mouth_stretch": "mouthStretch",
    "mouth_upper_up": "mouthUpperUp",
    "mouth_shrug": "mouthShrugUpper",
    "mouth_dimple": "mouthDimple",
    "mouth_smile": "mouthSmile",
    "cheek_squint": "cheekSquint",
    "inner_brow_raise": "browInnerUp",
    "brow_outer_up": "browOuterUp",
    "nose_wrinkle": "noseSneer",
}


# =============================================================================
# CONFIG — every tunable number lives here.
#
# RAMPS map a measured signal to 0..1. Each is written as (off, on): at `off`
# the signal is 0, at `on` it is 1, linear in between. A descending pair means
# smaller values are the stronger signal.
#
# WEIGHTS combine signals into a score per expression; each row sums to 1.0.
# The blendshape section also has gates: an open mouth vetoes ANGRY (that is a
# grimace), a frowning mouth vetoes ANGRY (that is discomfort), a smile vetoes
# every negative class, and PAIN needs a grimace cue beyond just an open jaw.
#
# EVIDENCE: a class must be backed by at least `evidence_min`-strong signals;
# one lone cue keeps only `evidence_floor` of its score. That is what keeps a
# single noisy blendshape from naming an expression.
# =============================================================================
CONFIG: dict = {
    "uncertain_below": 0.35,  # confidence under this is shown as UNCERTAIN
    "smoothing_frames": 8,  # smoothing window for the live view
    "softmax_scale": 3.5,  # sharpness of the probability curve
    "neutral_suppression": 2.0,  # how strongly any expression outranks NEUTRAL
    "tier_b_weight": 0.30,  # optional model blend weight (Tier B, bottom of file)
    # -- learned model (the bundled FER+ CNN in ai_model.py) -------------------
    # The model's four-class opinion is blended with the blendshape score. Its
    # weight is scaled by how decisive it is (top1 - top2), so a flat, unsure
    # model output cannot outvote clear facial evidence.
    "ai": {
        "weight": 0.45,  # blend weight when the model is decisive
        "min_weight": 0.25,  # share kept when the model is unsure
        "decisive_span": 0.25,  # top1-top2 gap that earns the full weight
        # FER+ has no pain class, so its pain vote is scaled down: the
        # blendshape evidence (shut eyes, raised upper lip, wrinkled nose) still
        # has to agree before PAIN wins.
        "pain_trust": 0.45,
        # A pain grimace looks angry to FER+ (it has no pain class), so once the
        # blendshape evidence is a clear PAIN this high, the model's anger and
        # disgust votes are damped instead of allowed to overrule it.
        "pain_override": 0.55,
        "pain_angry_damp": 0.35,
        "pain_discomfort_damp": 0.80,
        "mapping": {
            "NEUTRAL": {"neutral": 1.0, "happiness": 0.55, "surprise": 0.15},
            "ANGRY": {"anger": 1.0, "disgust": 0.30, "contempt": 0.15},
            "PAIN": {"fear": 0.40, "sadness": 0.30, "disgust": 0.25, "anger": 0.10},
            "UNCOMFORTABLE": {
                "disgust": 0.90,
                "contempt": 0.80,
                "sadness": 0.45,
                "fear": 0.40,
                "surprise": 0.10,
            },
        },
    },
    # -- blendshape path (default) ---------------------------------------------
    "blendshapes": {
        "baseline": DEFAULT_NEUTRAL_BLENDSHAPES,
        # Ramps are shifted up by this many standard deviations of the person's
        # own calibrated jitter, so a shaky camera cannot trigger a signal.
        "noise_gain": 1.5,
        # Until someone calibrates, assume this much jitter per channel.
        "default_noise": 0.02,
        # How much the weaker side of a Left/Right pair counts (0 = plain mean,
        # 0.5 = equal mean/paired). Higher rejects one-sided jitter more strongly.
        "pair_min_weight": 0.6,
        # "geo" multiplies the two sides (a harmonic pairing): a one-sided spike
        # cannot fake a signal, but a clear two-sided expression keeps full score.
        "pair_combine": "geo",
        "ramps": {
            "brow_lower": (0.08, 0.40),  # browDown above neutral
            "squint": (0.05, 0.30),  # eyeSquint above neutral
            "eyes_shut": (0.05, 0.35),  # eyeBlink above neutral
            "eye_wide": (0.06, 0.35),  # eyeWide above neutral
            "mouth_open": (0.04, 0.35),  # jawOpen above neutral
            "lip_press": (0.008, 0.035),  # mouthPress above neutral
            "mouth_roll": (0.02, 0.14),  # mouthRollLower: lips tucked under
            "corner_droop": (0.004, 0.022),  # mouthFrown above neutral
            "mouth_stretch": (0.004, 0.030),  # mouthStretch above neutral
            "mouth_upper_up": (0.04, 0.35),  # mouthUpperUp above neutral
            "mouth_shrug": (0.008, 0.045),  # mouthShrugUpper above neutral
            "mouth_dimple": (0.02, 0.16),  # mouthDimple: disgust pull
            "mouth_smile": (0.10, 0.45),  # mouthSmile: positive, needs to be clear
            "cheek_squint": (0.10, 0.45),  # cheekSquint: genuine smile support
            "inner_brow_raise": (0.04, 0.25),  # browInnerUp above neutral
            "brow_outer_up": (0.04, 0.25),  # browOuterUp above neutral
            "nose_wrinkle": (0.02, 0.15),  # noseSneer above neutral
        },
        "weights": {
            "ANGRY": {
                # Lowered brows are the single most reliable anger cue in the
                # blendshape set, so they carry the decision.
                "brow_lower": 0.46,
                "squint": 0.28,
                "lip_press": 0.20,
                "mouth_roll": 0.06,
            },
            "PAIN": {
                "eyes_shut": 0.26,
                "mouth_open": 0.24,
                "mouth_upper_up": 0.20,
                "mouth_stretch": 0.12,
                "brow_lower": 0.10,
                "nose_wrinkle": 0.08,
            },
            "UNCOMFORTABLE": {
                "corner_droop": 0.26,
                "lip_press": 0.20,
                "mouth_shrug": 0.16,
                "squint": 0.14,
                "brow_lower": 0.10,
                "brow_outer_up": 0.08,
                "mouth_dimple": 0.06,
            },
        },
        "angry_frown_gate": 0.30,  # how much a frowning mouth cancels ANGRY
        "angry_jaw_gate": 0.80,  # how much an open mouth cancels ANGRY
        "uncomfortable_jaw_gate": 0.60,  # open mouth leans towards PAIN, not this
        # Strongly lowered brows are anger evidence, so they count against the
        # "discomfort" reading of the same pressed, downturned mouth.
        "uncomfortable_brow_gate": 0.35,
        # A smile is a positive expression: keep this fraction of each class.
        # It only counts as a smile together with cheek squint (a bared-teeth
        # grimace raises mouthSmile without it), see `smile_cheek_weight`.
        "smile_gate": {"ANGRY": 0.08, "PAIN": 0.45, "UNCOMFORTABLE": 0.15},
        "smile_cheek_weight": 0.5,  # how much cheek squint confirms a real smile
        # PAIN without shut eyes needs a grimace cue, otherwise it is talking.
        "pain_grimace_gate": 0.40,  # fraction of PAIN kept for a plain open jaw
        "pain_grimace_signals": ("mouth_upper_up", "mouth_stretch", "nose_wrinkle"),
        "evidence_min": 0.45,  # a signal counts as evidence at or above this
        "evidence_floor": 0.55,  # score kept when only one cue is strong
    },
    # -- geometric fallback (FaceMesh without blendshapes) ---------------------
    "geometry": {
        "ramps": {
            "brow_lower": (0.215, 0.155),  # brow-to-eye gap: small = brow down
            "brow_tuck": (0.10, 0.30),  # inner brow below mid brow: anger tuck
            "inner_brow_raise": (0.245, 0.300),  # brow-to-eye gap grows: worry
            "squint": (0.30, 0.18),  # eye height / width: small = narrowed
            "eyes_shut": (0.16, 0.06),  # same ratio, deep squeeze / closed eyes
            "mouth_open": (0.100, 0.280),  # inner lip gap / inter-ocular distance
            "nose_wrinkle": (1.02, 1.20),  # nose width / height: high = scrunched
            "lip_press": (0.021, 0.013),  # outer lip thickness: thin = pressed
            "corner_droop": (0.008, 0.016),  # corners below the lip centre
        },
        "weights": {
            "ANGRY": {"brow_tuck": 0.34, "brow_lower": 0.30, "lip_press": 0.24, "squint": 0.12},
            "PAIN": {
                "eyes_shut": 0.38,
                "mouth_open": 0.24,
                "nose_wrinkle": 0.18,
                "brow_lower": 0.12,
                "inner_brow_raise": 0.08,
            },
            "UNCOMFORTABLE": {
                "corner_droop": 0.28,
                "inner_brow_raise": 0.26,
                "lip_press": 0.24,
                "squint": 0.22,
            },
        },
        "angry_brow_dependency": 0.35,  # ANGRY without a tucked brow keeps 35%
        "uncomfortable_brow_penalty": 0.50,  # UNCOMFORTABLE is halved by a tuck
    },
}

# Which landmark feature feeds which geometric ramp.
_SIGNAL_FEATURES = {
    "brow_lower": "brow_gap",
    "inner_brow_raise": "brow_gap",
    "brow_tuck": "brow_tuck",
    "squint": "eye_open",
    "eyes_shut": "eye_open",
    "mouth_open": "mouth_gap",
    "nose_wrinkle": "nose_aspect",
    "lip_press": "lip_thickness",
    "corner_droop": "corner_droop",
}


class ExpressionResult(NamedTuple):
    """Outcome of one frame: label, confidence, all four probabilities, features."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    features: dict[str, float]
    # Raw eight-class FER+ probabilities when the learned model ran.
    ai: dict[str, float] | None = None


def _ramp(value: float, off: float, on: float) -> float:
    """Linearly map ``value`` from ``off`` (0.0) to ``on`` (1.0), clipped.

    Works in either direction: if ``on < off`` smaller values give more signal.
    """
    if off == on:
        return 1.0 if value >= on else 0.0
    return float(np.clip((value - off) / (on - off), 0.0, 1.0))


def compute_features(geom) -> dict[str, float]:
    """Measure landmark distances, normalised by inter-ocular distance.

    Used by the geometric fallback and shown in the debug panel even when
    blendshapes drive the decision.
    """
    p = geom.points

    def point(name: str) -> np.ndarray:
        return np.asarray(p[name], dtype=np.float64)

    scale = float(np.linalg.norm(point("left_eye_center") - point("right_eye_center")))
    if scale < 1e-3:  # degenerate eyes: fall back to face width
        scale = max(float(geom.bbox[2]), 1.0) * 0.45

    def above(low: str, high: str) -> float:
        """How far ``high`` sits above ``low`` (positive = higher on screen)."""
        return (point(low)[1] - point(high)[1]) / scale

    def eye_openness(upper: str, lower: str, outer: str, inner: str) -> float:
        width = max(abs(point(outer)[0] - point(inner)[0]), 1e-3)
        return float(point(lower)[1] - point(upper)[1]) / width

    inner_gap = (above("right_eye_upper", "right_brow_inner") + above("left_eye_upper", "left_brow_inner")) / 2
    mid_gap = (above("right_eye_upper", "right_brow_mid") + above("left_eye_upper", "left_brow_mid")) / 2
    eye_open = (
        eye_openness("right_eye_upper", "right_eye_lower", "right_eye_outer", "right_eye_inner")
        + eye_openness("left_eye_upper", "left_eye_lower", "left_eye_outer", "left_eye_inner")
    ) / 2

    mouth_left, mouth_right = point("mouth_left"), point("mouth_right")
    lip_centre = (point("mouth_upper")[1] + point("mouth_lower")[1]) / 2
    nose_width = abs(point("nose_right")[0] - point("nose_left")[0])
    nose_height = max(point("nose_tip")[1] - point("nose_bridge")[1], 1e-3)

    return {
        "brow_gap": float(mid_gap),
        # 1.0 when the inner brow end sinks toward the eye (angry tuck).
        "brow_tuck": float(np.clip(1.0 - inner_gap / max(mid_gap, 1e-3), -0.5, 0.8)),
        "eye_open": float(eye_open),
        # A wrinkled nose shortens and widens, so this ratio grows.
        "nose_aspect": float(nose_width / nose_height),
        "mouth_gap": float((point("mouth_lower_inner")[1] - point("mouth_upper_inner")[1]) / scale),
        "mouth_width": float(np.linalg.norm(mouth_right - mouth_left) / scale),
        "lip_thickness": float((point("mouth_lower")[1] - point("mouth_upper")[1]) / scale),
        "corner_droop": float(((mouth_left[1] + mouth_right[1]) / 2 - lip_centre) / scale),
        "chin_drop": float((point("chin")[1] - point("mouth_lower")[1]) / scale),
    }


# ---------------------------------------------------------------- blendshapes
def _pair(scores: dict[str, float], name: str) -> tuple[float, float] | None:
    """Return (left, right) for a Left/Right blendshape pair, or None."""
    left_key, right_key = name + "Left", name + "Right"
    if left_key in scores or right_key in scores:
        return scores.get(left_key, 0.0), scores.get(right_key, 0.0)
    return None


def _blendshape_delta(scores: dict[str, float], baseline: dict[str, float], name: str) -> float:
    """Positive change of a blendshape over baseline, hardened against noise.

    A Left/Right pair is combined as half the mean and half the smaller side.
    Sensor noise and tracking jitter usually hit one side of the face at a time,
    so requiring both sides to move keeps a stray channel from inventing a
    signal, while a genuinely symmetric expression still scores fully.
    """
    pair = _pair(scores, name)
    if pair is not None:
        left = max(0.0, pair[0] - baseline.get(name + "Left", 0.0))
        right = max(0.0, pair[1] - baseline.get(name + "Right", 0.0))
        mean = (left + right) / 2
        kind = CONFIG["blendshapes"]["pair_combine"]
        if kind == "min":
            paired = min(left, right)
        elif kind == "geo":
            paired = float(np.sqrt(left * right))
        else:
            paired = mean
        weight = CONFIG["blendshapes"]["pair_min_weight"]
        return (1.0 - weight) * mean + weight * paired
    return max(0.0, scores.get(name, 0.0) - baseline.get(name, 0.0))


def _blendshape_spread(spread: dict[str, float], name: str) -> float:
    """Mean measured jitter (standard deviation) of a blendshape over calibration."""
    pair = name + "Left", name + "Right"
    if pair[0] in spread or pair[1] in spread:
        return (spread.get(pair[0], 0.0) + spread.get(pair[1], 0.0)) / 2
    return spread.get(name, 0.0)


def blendshape_signals(
    scores: dict[str, float],
    baseline: dict[str, float] | None = None,
    spread: dict[str, float] | None = None,
) -> dict[str, float]:
    """Turn raw blendshape scores into 0..1 expression signals.

    ``baseline`` is a calibrated neutral dict from the UI; defaults are used for
    any missing entries, so a partial calibration is safe. ``spread`` is the
    measured per-blendshape jitter from that calibration: every ramp is shifted
    up by ``noise_gain`` standard deviations, so sensor noise and a shaky hand
    cannot produce a signal on their own.
    """
    cfg = CONFIG["blendshapes"]
    effective = {**cfg["baseline"], **(baseline or {})}
    signals: dict[str, float] = {}

    for signal, (off, on) in cfg["ramps"].items():
        blendshape = SIGNAL_BLENDSHAPES[signal]
        delta = _blendshape_delta(scores, effective, blendshape)
        noise = _blendshape_spread(spread, blendshape) if spread else cfg["default_noise"]
        if noise > 0:
            width = abs(on - off)
            shift = min(cfg["noise_gain"] * noise, 0.5 * width)
            direction = 1.0 if on > off else -1.0
            off += direction * shift
            on += direction * shift
        signals[signal] = _ramp(delta, off, on)
    return signals


def _evidence_factor(signals: dict[str, float], weights: dict[str, float]) -> float:
    """How many independent strong cues back this class (one cue keeps less)."""
    cfg = CONFIG["blendshapes"]
    strong = sum(1 for signal in weights if signals[signal] >= cfg["evidence_min"])
    return cfg["evidence_floor"] + (1.0 - cfg["evidence_floor"]) * min(strong, 2) / 2.0


def _score_blendshapes(signals: dict[str, float]) -> dict[str, float]:
    cfg = CONFIG["blendshapes"]
    scores = {
        name: float(sum(weight * signals[sig] for sig, weight in weights.items()))
        for name, weights in cfg["weights"].items()
    }

    # An open mouth or a frowning mouth is not anger: gate the ANGRY score.
    scores["ANGRY"] *= (1.0 - cfg["angry_frown_gate"] * signals["corner_droop"]) * (
        1.0 - cfg["angry_jaw_gate"] * signals["mouth_open"]
    )
    scores["UNCOMFORTABLE"] *= 1.0 - cfg["uncomfortable_jaw_gate"] * signals["mouth_open"]

    # A wide-open jaw alone is speech, not a grimace: PAIN also needs shut eyes
    # or one of the grimace cues (upper lip up, stretched mouth, wrinkled nose).
    grimace = max(signals[name] for name in cfg["pain_grimace_signals"])
    if signals["eyes_shut"] < 0.5 and grimace < 0.25:
        scores["PAIN"] *= cfg["pain_grimace_gate"]

    # Discomfort and anger share a pressed, downturned mouth; lowered brows tip it
    # towards anger.
    scores["UNCOMFORTABLE"] *= 1.0 - cfg["uncomfortable_brow_gate"] * signals["brow_lower"]

    # A genuinely smiling face is not in pain, angry or uncomfortable. Cheek squint
    # is what separates a real smile from a grimace that only bares the teeth.
    weight = cfg["smile_cheek_weight"]
    smile = signals["mouth_smile"] * (
        (1.0 - weight) + weight * signals["cheek_squint"]
    )
    for name, keep in cfg["smile_gate"].items():
        scores[name] *= 1.0 - (1.0 - keep) * smile

    for name, weights in cfg["weights"].items():
        scores[name] *= _evidence_factor(signals, weights)
    return scores


# ------------------------------------------------------------------ geometry
def _geometry_signals(features: dict[str, float]) -> dict[str, float]:
    ramps = CONFIG["geometry"]["ramps"]
    return {name: _ramp(features[key], *ramps[name]) for name, key in _SIGNAL_FEATURES.items()}


def _score_geometry(signals: dict[str, float]) -> dict[str, float]:
    cfg = CONFIG["geometry"]
    scores = {
        name: float(sum(weight * signals[sig] for sig, weight in weights.items()))
        for name, weights in cfg["weights"].items()
    }
    # A tucked inner brow is the classic anger cue; without it, "angry" evidence
    # (tight lips, lowered brows) usually means discomfort instead.
    tuck = signals["brow_tuck"]
    keep = cfg["angry_brow_dependency"]
    scores["ANGRY"] *= keep + (1.0 - keep) * tuck
    scores["UNCOMFORTABLE"] *= 1.0 - cfg["uncomfortable_brow_penalty"] * tuck
    return scores


def _softmax(scores: dict[str, float], scale: float) -> dict[str, float]:
    """Numerically stable softmax over the four class scores."""
    values = np.array([scores[name] for name in CLASSES], dtype=np.float64) * scale
    values -= values.max()
    exp = np.exp(values)
    probs = exp / exp.sum()
    return {name: float(prob) for name, prob in zip(CLASSES, probs)}


def _finish(scores: dict[str, float], features: dict[str, float]) -> ExpressionResult:
    """Add the NEUTRAL score, normalise, pick a label and apply the threshold."""
    scores = dict(scores)
    scores["NEUTRAL"] = float(
        np.clip(1.0 - max(scores.values()) * CONFIG["neutral_suppression"], 0.0, 1.0)
    )
    probabilities = _softmax(scores, CONFIG["softmax_scale"])
    label = max(probabilities, key=probabilities.get)
    confidence = probabilities[label]
    if confidence < CONFIG["uncertain_below"]:
        label = "UNCERTAIN"
    return ExpressionResult(label, confidence, probabilities, features)


def calibration_stats(
    frames: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Median neutral blendshapes plus each channel's robust jitter.

    The median ignores a blink or a mid-calibration twitch, and 1.4826 × MAD is
    a standard-deviation estimate that is not inflated by those outliers.
    """
    if not frames:
        return {}, {}
    keys = set().union(*frames)
    values = np.array([[frame.get(key, 0.0) for key in keys] for frame in frames], dtype=np.float64)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0) * 1.4826
    mean = values.mean(axis=0)
    # Never claim less jitter than the sensor's own quantisation.
    spread = np.maximum(mad, 0.01)
    del mean
    return (
        {key: float(value) for key, value in zip(keys, median)},
        {key: float(value) for key, value in zip(keys, spread)},
    )


def ai_class_probabilities(ai_probs: dict[str, float] | None) -> dict[str, float] | None:
    """Map the eight FER+ classes onto our four, with PAIN scaled down.

    FER+ was never trained on pain, so fear+sadness+disgust is only a weak
    proxy. ``pain_trust`` keeps that proxy from naming PAIN on its own.
    """
    if not ai_probs:
        return None
    cfg = CONFIG["ai"]
    total = sum(max(0.0, float(value)) for value in ai_probs.values()) or 1.0
    raw = {name: max(0.0, float(value)) / total for name, value in ai_probs.items()}
    scores = {
        name: float(sum(weight * raw.get(source, 0.0) for source, weight in cfg["mapping"][name].items()))
        for name in CLASSES
    }
    scores["PAIN"] *= float(cfg["pain_trust"])
    norm = sum(scores.values()) or 1.0
    return {name: value / norm for name, value in scores.items()}


def fuse_ai(result: ExpressionResult, ai_probs: dict[str, float] | None) -> ExpressionResult:
    """Blend the learned model's opinion into the blendshape result.

    The weight grows with the model's decisiveness: when its top two classes are
    close together it only nudges the score, and when it is sure it contributes
    ``weight`` of the final distribution. PAIN is capped by ``pain_trust``, so a
    "sad" face still cannot become PAIN without grimace evidence.
    """
    mapped = ai_class_probabilities(ai_probs)
    if mapped is None:
        return result
    cfg = CONFIG["ai"]
    if result.probabilities.get("PAIN", 0.0) >= float(cfg["pain_override"]):
        mapped["ANGRY"] *= float(cfg["pain_angry_damp"])
        mapped["UNCOMFORTABLE"] *= float(cfg["pain_discomfort_damp"])
        norm = sum(mapped.values()) or 1.0
        mapped = {name: value / norm for name, value in mapped.items()}
    ranked = sorted(mapped.values(), reverse=True)
    span = ranked[0] - ranked[1] if len(ranked) > 1 else 0.0
    weight = float(cfg["weight"]) * float(
        np.clip(span / max(float(cfg["decisive_span"]), 1e-6), float(cfg["min_weight"]), 1.0)
    )
    mixed = {
        name: (1.0 - weight) * result.probabilities.get(name, 0.0) + weight * mapped[name]
        for name in CLASSES
    }
    total = sum(mixed.values()) or 1.0
    mixed = {name: value / total for name, value in mixed.items()}
    label = max(mixed, key=mixed.get)
    confidence = mixed[label]
    if confidence < CONFIG["uncertain_below"]:
        label = "UNCERTAIN"
    return ExpressionResult(label, confidence, mixed, result.features, ai_probs)


def classify(
    geom,
    baseline: dict[str, float] | None = None,
    spread: dict[str, float] | None = None,
    ai_probs: dict[str, float] | None = None,
) -> ExpressionResult:
    """Score one face and return the expression estimate.

    ``baseline`` is an optional calibrated neutral blendshape dict and
    ``spread`` the jitter measured with it. ``ai_probs`` is the optional eight-
    class output of the bundled FER+ model, fused in by :func:`fuse_ai`.
    The blendshape path is used whenever the detector provides blendshape
    scores; otherwise the geometric landmark rules take over.

    Plain-language rules (blendshape path):
      * ANGRY — brows pulled down, narrowed eyes, lips pressed and tucked in,
        mouth closed.
      * PAIN — eyes squeezed shut, jaw open, upper lip pulled up, nose wrinkled.
      * UNCOMFORTABLE — mouth corners down, lips pressed, upper lip shrugged,
        outer brows raised.
      * NEUTRAL — none of those signals rise above the neutral baseline.
    """
    features = compute_features(geom)

    if geom.source == "haar":
        # Fabricated landmarks do not move with the face, so any label here
        # would be noise. Report zero confidence and let the UI show UNCERTAIN.
        return ExpressionResult("UNCERTAIN", 0.0, {name: 0.25 for name in CLASSES}, features)

    if geom.blendshapes:
        signals = blendshape_signals(geom.blendshapes, baseline, spread)
        result = _finish(_score_blendshapes(signals), features)
    else:
        result = _finish(_score_geometry(_geometry_signals(features)), features)

    return fuse_ai(result, ai_probs) if ai_probs else result


# =============================================================================
# TIER B (optional): blend a pretrained 7-class emotion model.
# Disabled unless FACESENSE_TIER_B=1 and `deepface` is installed. Even then it
# cannot detect pain: fear/sad/disgust are only re-mapped as weak proxies.
# =============================================================================
def tier_b_probabilities(frame_bgr, bbox) -> dict[str, float] | None:
    """Run DeepFace on the face crop and map its 7 classes to ours.

    Returns None if DeepFace is missing or fails, so callers can stay on Tier A.
    """
    try:
        from deepface import DeepFace
    except Exception:
        return None

    x, y, w, h = bbox
    pad = int(0.15 * max(w, h))
    crop = frame_bgr[
        max(y - pad, 0) : min(y + h + pad, frame_bgr.shape[0]),
        max(x - pad, 0) : min(x + w + pad, frame_bgr.shape[1]),
    ]
    if crop.size == 0:
        return None
    try:
        analysis = DeepFace.analyze(crop, actions=["emotion"], enforce_detection=False, silent=True)
    except Exception:
        return None
    if isinstance(analysis, list):
        analysis = analysis[0]

    emotion = analysis.get("emotion", {}) or {}
    total = float(sum(emotion.values())) or 1.0
    emotion = {key: float(value) / total for key, value in emotion.items()}
    angry = emotion.get("angry", 0.0)
    fear = emotion.get("fear", 0.0)
    sad = emotion.get("sad", 0.0)
    disgust = emotion.get("disgust", 0.0)
    neutral = emotion.get("neutral", 0.0)
    happy = emotion.get("happy", 0.0)
    surprise = emotion.get("surprise", 0.0)
    return {
        "ANGRY": angry,
        # Generic models have no pain class: fear+sad+disgust is a rough proxy.
        "PAIN": 0.5 * fear + 0.3 * sad + 0.2 * disgust,
        "UNCOMFORTABLE": 0.5 * disgust + 0.3 * sad + 0.2 * fear,
        "NEUTRAL": neutral + 0.2 * (happy + surprise),
    }


def blend_tier_b(result: ExpressionResult, model_probs: dict[str, float]) -> ExpressionResult:
    """Mix Tier A probabilities with Tier B, re-pick the label and confidence."""
    weight = CONFIG["tier_b_weight"]
    mixed = {
        name: (1 - weight) * result.probabilities.get(name, 0.0) + weight * model_probs.get(name, 0.0)
        for name in CLASSES
    }
    total = sum(mixed.values()) or 1.0
    mixed = {name: value / total for name, value in mixed.items()}
    label = max(mixed, key=mixed.get)
    confidence = mixed[label]
    if confidence < CONFIG["uncertain_below"]:
        label = "UNCERTAIN"
    return ExpressionResult(label, confidence, mixed, result.features)
