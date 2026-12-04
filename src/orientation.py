"""Offline CPU Arrow-of-Time orientation ensemble (VideoMAE-SSv2 ONNX + optical-flow physics + MNIST-12)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scipy.stats import spearmanr

from src.features import IMAGENET_MEAN, IMAGENET_STD, get_models_dir

ort.set_default_logger_severity(3)

_SESSION_CACHE: dict[str, ort.InferenceSession] = {}
_LABELS_CACHE: dict[str, dict[int, str]] = {}

# Something-Something v2 causal/irreversible physical action cues
CAUSAL_FORWARD_KEYWORDS = (
    "falling",
    "dropping",
    "pouring",
    "spilling",
    "tearing",
    "breaking",
    "collapsing",
    "throwing",
    "splashing",
    "crushing",
    "letting",
    "tipping",
    "rolling down",
    "sliding down",
    "sinking",
    "bursting",
    "exploding",
)


@dataclass(frozen=True)
class OrientationResult:
    should_reverse: bool
    confidence: float
    signals: dict[str, float]


def _get_session(model_path: Path) -> ort.InferenceSession:
    key = str(model_path)
    if key not in _SESSION_CACHE:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 4)))
        _SESSION_CACHE[key] = ort.InferenceSession(
            key, sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _SESSION_CACHE[key]


def _get_ssv2_labels(labels_path: Path) -> dict[int, str]:
    key = str(labels_path)
    if key not in _LABELS_CACHE:
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        _LABELS_CACHE[key] = {int(k): str(v).lower() for k, v in data["id2label"].items()}
    return _LABELS_CACHE[key]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _score_digits_mnist(seq: list[np.ndarray], models_dir: Path) -> float:
    """Zero-hardcoding digit/counter monotonicity scorer using 26 KB MNIST-12 ONNX."""
    model_path = models_dir / "mnist_12.onnx"
    if not model_path.exists() or len(seq) < 2:
        return 0.0

    # Sample up to 16 frames evenly
    n = len(seq)
    sample_idx = np.linspace(0, n - 1, min(n, 16), dtype=int)
    sess = _get_session(model_path)
    input_name = sess.get_inputs()[0].name

    recognized: list[tuple[int, int]] = []
    valid_glyph_frames = 0

    for pos in sample_idx:
        rgb = seq[int(pos)]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Reject natural photo textures: digit/counter frames have clean bimodal background vs glyph
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        bg_std = float(np.std(border))
        if bg_std > 28.0:
            continue

        bg_med = float(np.median(border))
        diff = np.abs(gray.astype(np.float32) - bg_med)
        max_diff = float(diff.max())
        if max_diff < 55.0:
            continue

        mask = (diff > max_diff * 0.45).astype(np.uint8)
        fill_ratio = float(mask.mean())
        if fill_ratio < 0.01 or fill_ratio > 0.45:
            continue

        ys, xs = np.nonzero(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = (mask[y0:y1, x0:x1] * 255).astype(np.uint8)

        # Fit glyph into 20x20 centered inside 28x28 canvas (standard MNIST geometry)
        h, w = crop.shape
        scale = 20.0 / max(h, w)
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), dtype=np.float32)
        off_y = (28 - nh) // 2
        off_x = (28 - nw) // 2
        canvas[off_y : off_y + nh, off_x : off_x + nw] = resized.astype(np.float32) / 255.0

        logits = sess.run(None, {input_name: canvas.reshape(1, 1, 28, 28)})[0]
        probs = _softmax(logits)[0]
        digit = int(np.argmax(probs))
        prob = float(probs[digit])
        valid_glyph_frames += 1

        if prob >= 0.70:
            recognized.append((int(pos), digit))

    if valid_glyph_frames < max(2, int(0.75 * len(sample_idx))):
        return 0.0
    if len(recognized) < max(2, int(0.75 * len(sample_idx))):
        return 0.0

    positions = [p for p, _ in recognized]
    digits = [d for _, d in recognized]
    if len(set(digits)) < min(3, len(digits)):
        return 0.0

    if len(digits) == 2:
        return 1.0 if digits[1] > digits[0] else (-1.0 if digits[1] < digits[0] else 0.0)

    corr, _ = spearmanr(positions, digits)
    if np.isnan(corr) or abs(float(corr)) < 0.80:
        return 0.0
    return float(np.clip(corr, -1.0, 1.0))


def _score_optical_flow_physics(
    seq: list[np.ndarray], cut_positions: set[int]
) -> dict[str, float]:
    """Pure-CPU Farneback optical flow physics: gravity acceleration & radial dispersion."""
    n = len(seq)
    if n < 3:
        return {"gravity": 0.0, "divergence": 0.0}

    # Valid triple centers t where neither (t-1, t) nor (t, t+1) crosses a scene cut
    valid_centers = [
        t for t in range(1, n - 1) if (t - 1) not in cut_positions and t not in cut_positions
    ]
    if not valid_centers:
        return {"gravity": 0.0, "divergence": 0.0}

    step_indices = np.linspace(0, len(valid_centers) - 1, min(len(valid_centers), 12), dtype=int)
    chosen = [valid_centers[int(i)] for i in step_indices]

    fw, fh = 128, 72
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)

    gravity_votes: list[float] = []
    divergence_votes: list[float] = []

    for t in chosen:
        g0 = cv2.cvtColor(cv2.resize(seq[t - 1], (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(cv2.resize(seq[t], (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(cv2.resize(seq[t + 1], (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

        flow1 = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 13, 3, 5, 1.1, 0)
        flow2 = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 13, 3, 5, 1.1, 0)

        # Subtract global median camera pan
        u1 = flow1[:, :, 0] - float(np.median(flow1[:, :, 0]))
        v1 = flow1[:, :, 1] - float(np.median(flow1[:, :, 1]))
        u2 = flow2[:, :, 0] - float(np.median(flow2[:, :, 0]))
        v2 = flow2[:, :, 1] - float(np.median(flow2[:, :, 1]))

        mag1 = np.hypot(u1, v1)
        mag2 = np.hypot(u2, v2)
        moving = (mag1 > 0.35) | (mag2 > 0.35)
        moving_count = int(moving.sum())
        moving_ratio = moving_count / float(fw * fh)
        # Localized foreground physics is only reliable when foreground objects move
        # against a scene (not global camera zoom/aliasing covering >55% of the frame).
        if moving_count < 18 or moving_ratio > 0.55:
            continue

        # 1. Gravity power (v_y * a_y): strictly antisymmetric under time reversal.
        # Falling & speeding up (v_y > 0, a_y > 0) -> positive; reversed rising & slowing (v_y < 0, a_y > 0) -> negative.
        v_avg_y = 0.5 * (v1[moving] + v2[moving])
        ay = v2[moving] - v1[moving]
        grav_power = v_avg_y * ay
        med_gp = float(np.median(grav_power))
        mean_abs_gp = float(np.mean(np.abs(grav_power)))
        if abs(med_gp) > 0.05:
            gravity_votes.append(float(np.clip(med_gp / (mean_abs_gp + 0.15), -1.0, 1.0)))

        # 2. Radial dispersion: outward flow relative to moving foreground centroid
        u_avg = 0.5 * (u1 + u2)
        v_avg = 0.5 * (v1 + v2)
        cx = float(xx[moving].mean())
        cy = float(yy[moving].mean())
        rx = xx[moving] - cx
        ry = yy[moving] - cy
        r = np.hypot(rx, ry) + 1e-4
        radial_vel = (rx * u_avg[moving] + ry * v_avg[moving]) / r
        med_rad = float(np.median(radial_vel))
        mean_speed = float(np.mean(np.hypot(u_avg[moving], v_avg[moving])))
        if mean_speed > 0.35 and abs(med_rad) > 0.12:
            divergence_votes.append(float(np.clip(med_rad / (mean_speed + 0.15), -1.0, 1.0)))

    gravity_score = float(np.mean(gravity_votes)) if gravity_votes else 0.0
    divergence_score = float(np.mean(divergence_votes)) if divergence_votes else 0.0
    return {"gravity": gravity_score, "divergence": divergence_score}


def _sample_continuous_clips(seq: list[np.ndarray], cut_positions: set[int], num_clips: int = 3) -> list[list[np.ndarray]]:
    """Extracts up to num_clips 16-frame clips strictly inside continuous shots."""
    n = len(seq)
    if n < 4:
        return []

    # Partition into continuous shots
    cuts = sorted(cut_positions)
    starts = [0] + [c + 1 for c in cuts]
    ends = [c + 1 for c in cuts] + [n]
    shots = [(s, e) for s, e in zip(starts, ends) if e - s >= 4]
    if not shots:
        shots = [(0, n)]

    # Pick longest shots to sample windows from
    shots.sort(key=lambda se: se[1] - se[0], reverse=True)
    clips: list[list[np.ndarray]] = []

    for s, e in shots:
        if len(clips) >= num_clips:
            break
        shot_len = e - s
        n_from_shot = min(num_clips - len(clips), max(1, shot_len // 24))
        for k in range(n_from_shot):
            if shot_len <= 16:
                idxs = np.linspace(s, e - 1, 16, dtype=int)
            else:
                # Span ~16 to 48 frames so motion is clearly visible in 16 sampled frames
                win_len = min(shot_len, 32)
                max_start = e - win_len
                win_start = s + int(round((k / max(1, n_from_shot - 1)) * (max_start - s))) if n_from_shot > 1 else s + (max_start - s) // 2
                idxs = np.linspace(win_start, win_start + win_len - 1, 16, dtype=int)
            clips.append([seq[int(i)] for i in idxs])

    return clips


def _score_videomae_temporal(
    seq: list[np.ndarray], cut_positions: set[int], models_dir: Path
) -> float:
    """Evaluates forward vs reversed 16-frame clips via quantized VideoMAE-SSv2 ONNX."""
    model_path = models_dir / "videomae_ssv2_int8.onnx"
    labels_path = models_dir / "ssv2_labels.json"
    if not model_path.exists() or not labels_path.exists() or len(seq) < 6:
        if len(seq) >= 6 and (not model_path.exists() or not labels_path.exists()):
            sys.stderr.write(f"frame-order-v2 warning: missing temporal model {model_path}\n")
        return 0.0

    clips = _sample_continuous_clips(seq, cut_positions, num_clips=2)
    if not clips:
        return 0.0

    sess = _get_session(model_path)
    input_name = sess.get_inputs()[0].name
    id2label = _get_ssv2_labels(labels_path)

    causal_mask = np.array(
        [
            any(kw in id2label.get(idx, "") for kw in CAUSAL_FORWARD_KEYWORDS)
            for idx in range(len(id2label))
        ],
        dtype=np.float32,
    )
    log_classes = float(np.log(max(2, len(id2label))))

    clip_votes: list[float] = []
    for clip in clips:
        tensor = np.empty((16, 3, 224, 224), dtype=np.float32)
        for j, frame in enumerate(clip):
            resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            tensor[j] = resized.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD

        batch = np.stack([tensor, tensor[::-1].copy()], axis=0)  # [2, 16, 3, 224, 224]
        logits = sess.run(None, {input_name: batch})[0]
        probs = _softmax(logits)
        p_fwd, p_rev = probs[0], probs[1]

        # 1. Confidence & entropy sharpness margin
        max_margin = float(p_fwd.max() - p_rev.max())
        ent_fwd = float(-np.sum(p_fwd * np.log(np.maximum(p_fwd, 1e-9))))
        ent_rev = float(-np.sum(p_rev * np.log(np.maximum(p_rev, 1e-9))))
        ent_margin = (ent_rev - ent_fwd) / log_classes

        # 2. Causal physics SSv2 class mass margin
        causal_margin = float(np.dot(p_fwd, causal_mask) - np.dot(p_rev, causal_mask))

        vote = 0.50 * max_margin + 0.30 * ent_margin + 0.80 * causal_margin
        clip_votes.append(float(np.clip(vote * 2.5, -1.0, 1.0)))

    return float(np.mean(clip_votes)) if clip_votes else 0.0


def _score_fade_in(seq: list[np.ndarray]) -> float:
    """Weak structural cue: dark fade-in at start vs bright end."""
    if len(seq) < 6:
        return 0.0
    start_luma = float(np.mean(seq[0]))
    mid_luma = float(np.mean(seq[len(seq) // 2]))
    end_luma = float(np.mean(seq[-1]))
    if start_luma < 15.0 and end_luma > 45.0 and mid_luma > 40.0:
        return 0.25
    if end_luma < 15.0 and start_luma > 45.0 and mid_luma > 40.0:
        return -0.25
    return 0.0


def determine_orientation(
    frames_rgb: list[np.ndarray],
    ordered_indices: list[int],
    cut_positions: set[int] | None = None,
    models_dir: Path | None = None,
    use_ml: bool = True,
) -> OrientationResult:
    """Decides strictly whether to keep ordered_indices or reverse it (1 -> N)."""
    if len(ordered_indices) < 2:
        return OrientationResult(should_reverse=False, confidence=0.0, signals={})

    seq = [frames_rgb[i] for i in ordered_indices]
    cuts = cut_positions or set()
    m_dir = get_models_dir(models_dir)

    digit_score = _score_digits_mnist(seq, m_dir)
    if abs(digit_score) >= 0.80:
        return OrientationResult(
            should_reverse=digit_score < 0.0,
            confidence=abs(digit_score),
            signals={"digits": digit_score},
        )

    physics = _score_optical_flow_physics(seq, cuts)
    phys_score = float(np.clip(0.65 * physics["gravity"] + 0.55 * physics["divergence"], -1.0, 1.0))
    ml_score = _score_videomae_temporal(seq, cuts, m_dir) if use_ml else 0.0
    fade_score = _score_fade_in(seq)

    if use_ml and abs(ml_score) > 1e-4:
        fused = 0.50 * ml_score + 0.45 * phys_score + 0.10 * fade_score
    else:
        fused = 0.90 * phys_score + 0.10 * fade_score

    signals = {
        "digits": digit_score,
        "gravity": physics["gravity"],
        "divergence": physics["divergence"],
        "ml_temporal": ml_score,
        "fade": fade_score,
        "fused": fused,
    }
    return OrientationResult(
        should_reverse=fused < -0.04,
        confidence=abs(fused),
        signals=signals,
    )
