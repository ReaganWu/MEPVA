from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .dynamici2v_v5 import DYNI2V_V5_CONFIG, StreamingDegradationGeneratorV5


POLYPGEN_TARGETS: Dict[str, float] = {
    "raw_iou_median": 0.733,
    "aligned_iou_median": 0.828,
    "canonical_iou_median": 0.842,
    "shift_diag_p50": 0.0167,
    "shift_diag_p75": 0.0575,
    "shift_diag_p90": 0.1414,
    "run_median": 4.0,
    "run_p90": 10.0,
}


def make_tracking_dyni2v_config(mode: str = "polypgen_calibrated") -> Dict[str, Any]:
    """Return a DynI2V-v5 config variant for mask-tracking ablations.

    The calibrated mode targets the empirical PolypGen continuity range:
    short 4-10 frame runs, moderate adjacent displacement, and occasional
    discontinuous jumps. This keeps the synthetic task closer to video tracking
    than ordinary independent image augmentation.
    """
    cfg = copy.deepcopy(DYNI2V_V5_CONFIG)
    mode_l = str(mode).lower()
    disable_motion_blur = any(k in mode_l for k in ("no_motion_blur", "w/o_motion_blur", "without_motion_blur", "no-motion-blur"))
    geometry_only = any(k in mode_l for k in ("geometry_only", "geom_only", "no_blurry", "no_blur_degradation", "cp_temporal", "temporal_only"))
    # Wrong-motion ablations should keep the same image generator as A9; only
    # the displacement used by the tracking loss is corrupted in collate.
    base_mode = "polypgen_calibrated" if any(k in mode_l for k in ("shuffle_delta", "shuffled_delta", "zero_delta", "wrong_delta")) else mode
    motion_scale = 1.0
    # Trajectory-sensitivity variants: keep the calibrated Markov
    # transition matrix, degradation operators, T, and losses unchanged; only
    # multiply per-state displacement std ranges.
    if any(k in mode_l for k in ("motion_0.75x", "motion075", "motion_075", "scale075", "scale_075")):
        base_mode = "polypgen_calibrated"
        motion_scale = 0.75
    elif any(k in mode_l for k in ("motion_1.25x", "motion125", "motion_125", "scale125", "scale_125")):
        base_mode = "polypgen_calibrated"
        motion_scale = 1.25
    base_mode = "polypgen_calibrated" if disable_motion_blur or geometry_only else base_mode

    def _disable_low_quality_degradations() -> None:
        """Keep trajectory/geometry and masks, remove blurry/low-quality appearance ops."""
        # Anchor should not inject environment/digital degradation.
        cfg["anchor_diversity"]["pristine_prob"] = 1.0
        cfg["anchor_diversity"]["light_prob"] = 0.0
        cfg["anchor_diversity"]["moderate_prob"] = 0.0
        # No speed-coupled motion blur or defocus boost.
        cfg["motion"]["min_speed_for_blur"] = 1e9
        cfg["motion"]["blur_scale"] = 0.0
        cfg["causality"]["speed_defocus_boost"] = 0.0
        # No optical blur/distortion.
        for key in ("defocus", "distortion"):
            cfg["optical"][key]["enabled"] = False
            cfg["optical"][key]["probability"] = 0.0
        # No brightness/fog/light spot shifts.
        for key in ("brightness_contrast", "fog", "light_spots"):
            cfg["environmental"][key]["enabled"] = False
            cfg["environmental"][key]["probability"] = 0.0
        # No JPEG/compression artifacts.
        cfg["digital"]["compression"]["enabled"] = False
        cfg["digital"]["compression"]["probability"] = 0.0

    def _apply_motion_scale() -> None:
        if motion_scale == 1.0:
            return
        for state_name in ("stable", "transit", "turbulent", "recovery"):
            lo, hi = cfg["states"][state_name]["step_std"]
            cfg["states"][state_name]["step_std"] = (float(lo) * motion_scale, float(hi) * motion_scale)

    if base_mode == "v5_default":
        if disable_motion_blur:
            cfg["motion"]["min_speed_for_blur"] = 1e9
            cfg["causality"]["speed_defocus_boost"] = 0.0
        if geometry_only:
            _disable_low_quality_degradations()
        return cfg

    if base_mode == "local_smooth":
        cfg["sequence"]["default_num_frames"] = 8
        cfg["sequence"]["num_frames_range"] = (4, 8)
        cfg["trajectory"]["center_pull"] = 0.10
        cfg["trajectory"]["max_radius"] = 35.0
        cfg["trajectory"]["max_offset_per_frame"] = 18.0
        cfg["states"]["stable"]["step_std"] = (1.0, 1.6)
        cfg["states"]["transit"]["step_std"] = (3.0, 4.5)
        cfg["states"]["turbulent"]["step_std"] = (7.0, 10.0)
        cfg["states"]["recovery"]["step_std"] = (1.5, 2.2)
        cfg["state_transition"]["matrix"] = np.array([
            [0.62, 0.20, 0.03, 0.15],
            [0.36, 0.30, 0.10, 0.24],
            [0.28, 0.24, 0.18, 0.30],
            [0.68, 0.18, 0.02, 0.12],
        ])
        cfg["state_transition"]["initial_probs"] = [0.70, 0.15, 0.02, 0.13]
        if disable_motion_blur:
            cfg["motion"]["min_speed_for_blur"] = 1e9
            cfg["causality"]["speed_defocus_boost"] = 0.0
        if geometry_only:
            _disable_low_quality_degradations()
        return cfg

    if base_mode == "jumpy_negatives":
        cfg["sequence"]["default_num_frames"] = 8
        cfg["sequence"]["num_frames_range"] = (4, 10)
        cfg["trajectory"]["center_pull"] = 0.04
        cfg["trajectory"]["max_radius"] = 70.0
        cfg["trajectory"]["max_offset_per_frame"] = 55.0
        cfg["states"]["stable"]["step_std"] = (1.5, 2.4)
        cfg["states"]["transit"]["step_std"] = (8.0, 12.0)
        cfg["states"]["turbulent"]["step_std"] = (22.0, 32.0)
        cfg["states"]["recovery"]["step_std"] = (3.0, 5.0)
        cfg["state_transition"]["matrix"] = np.array([
            [0.38, 0.30, 0.16, 0.16],
            [0.20, 0.30, 0.30, 0.20],
            [0.10, 0.25, 0.36, 0.29],
            [0.48, 0.26, 0.10, 0.16],
        ])
        cfg["state_transition"]["initial_probs"] = [0.48, 0.24, 0.10, 0.18]
        if disable_motion_blur:
            cfg["motion"]["min_speed_for_blur"] = 1e9
            cfg["causality"]["speed_defocus_boost"] = 0.0
        if geometry_only:
            _disable_low_quality_degradations()
        return cfg

    if base_mode != "polypgen_calibrated":
        raise ValueError(f"unknown tracking DynI2V mode: {mode}")

    cfg["sequence"]["default_num_frames"] = 8
    cfg["sequence"]["num_frames_range"] = (4, 10)

    # On 224x224 training inputs, PolypGen p50/p75/p90 normalized shifts map to
    # roughly 5/18/45 pixels. The calibrated config samples many local steps and
    # a smaller number of jump-like steps within that range.
    cfg["trajectory"]["center_pull"] = 0.055
    cfg["trajectory"]["max_radius"] = 78.0
    cfg["trajectory"]["max_offset_per_frame"] = 58.0
    cfg["states"]["stable"]["step_std"] = (1.5, 2.3)
    cfg["states"]["transit"]["step_std"] = (8.0, 11.5)
    cfg["states"]["turbulent"]["step_std"] = (24.0, 34.0)
    cfg["states"]["recovery"]["step_std"] = (2.8, 4.2)
    cfg["state_transition"]["matrix"] = np.array([
        [0.44, 0.30, 0.10, 0.16],
        [0.22, 0.32, 0.26, 0.20],
        [0.12, 0.26, 0.32, 0.30],
        [0.54, 0.24, 0.08, 0.14],
    ])
    cfg["state_transition"]["initial_probs"] = [0.58, 0.20, 0.05, 0.17]

    # Slightly reduce zoom-in aggressiveness. Very tight local crops create
    # synthetic mask IoU that is too low compared with PolypGen median runs.
    cfg["zoom_crop"]["probability"] = 0.50
    cfg["zoom_crop"]["scale_range"] = (0.82, 0.98)
    cfg["zoom_crop"]["target_safe_margin_px"] = 8.0
    cfg["zoom_crop"]["min_safe_radius"] = 6.0
    if disable_motion_blur:
        # Keep pseudo-video geometry, non-motion degradations, and correct
        # tracking supervision, but remove the speed-coupled blur pathway.
        cfg["motion"]["min_speed_for_blur"] = 1e9
        cfg["causality"]["speed_defocus_boost"] = 0.0
    if geometry_only:
        _disable_low_quality_degradations()
    _apply_motion_scale()
    return cfg


class TrackingDynI2VGenerator:
    """DynI2V-v5 wrapper with explicit mask-tracking metadata."""

    def __init__(self, mode: str = "polypgen_calibrated", config: Optional[Dict[str, Any]] = None):
        self.mode = mode
        self.config = copy.deepcopy(config) if config is not None else make_tracking_dyni2v_config(mode)
        self.generator = StreamingDegradationGeneratorV5(self.config)

    def _shape_jitter_params(self) -> Tuple[float, float, float]:
        mode_l = str(self.mode).lower()
        if self.mode == "polypgen_calibrated" or any(k in mode_l for k in ("no_motion_blur", "shuffle_delta", "shuffled_delta", "zero_delta", "wrong_delta")):
            return 6.0, 0.075, 0.45
        if self.mode == "jumpy_negatives":
            return 11.0, 0.130, 0.95
        return 0.0, 0.0, 0.0

    @staticmethod
    def _mask_center(mask: np.ndarray) -> Tuple[float, float]:
        ys, xs = np.where(mask > 127)
        if len(xs) == 0:
            h, w = mask.shape[:2]
            return w / 2.0, h / 2.0
        return float(xs.mean()), float(ys.mean())

    def _apply_frame_shape_jitter(self, seq: Dict[str, Any]) -> None:
        angle_sd, scale_sd, morph_prob = self._shape_jitter_params()
        if angle_sd <= 0 and scale_sd <= 0:
            return
        images = seq["images"].astype(np.uint8)
        masks = seq["masks"].astype(np.uint8)
        t, h, w = masks.shape[:3]
        for idx in range(1, t):
            cx, cy = self._mask_center(masks[idx])
            angle = float(np.random.normal(0.0, angle_sd))
            scale = float(np.clip(np.random.normal(1.0, scale_sd), 0.82, 1.18))
            mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
            images[idx] = cv2.warpAffine(
                images[idx],
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            masks[idx] = cv2.warpAffine(
                masks[idx],
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            if np.random.random() < morph_prob:
                k = 3 if np.random.random() < 0.75 else 5
                kernel = np.ones((k, k), dtype=np.uint8)
                iterations = 1 if np.random.random() < 0.75 else 2
                if np.random.random() < 0.5:
                    masks[idx] = cv2.erode(masks[idx], kernel, iterations=iterations)
                else:
                    masks[idx] = cv2.dilate(masks[idx], kernel, iterations=iterations)
            if np.random.random() < morph_prob * 0.35:
                # Small boundary-level visibility changes approximate real
                # frame-to-frame annotation/visibility variation without
                # changing the track identity.
                cx, cy = self._mask_center(masks[idx])
                radius = int(np.random.randint(4, max(5, min(h, w) // 14)))
                ox = int(cx + np.random.normal(0, max(3.0, w * 0.06)))
                oy = int(cy + np.random.normal(0, max(3.0, h * 0.06)))
                color = 0 if np.random.random() < 0.65 else 255
                cv2.ellipse(
                    masks[idx],
                    (int(np.clip(ox, 0, w - 1)), int(np.clip(oy, 0, h - 1))),
                    (radius, max(2, radius // 2)),
                    float(np.random.uniform(0, 180)),
                    0,
                    360,
                    color,
                    -1,
                )
        seq["images"] = images.astype(np.float32)
        seq["masks"] = masks.astype(np.uint8)

    def generate_sequence(self, image: np.ndarray, mask: np.ndarray, num_frames: Optional[int] = None) -> Dict[str, Any]:
        seq = self.generator.generate_sequence(image, mask, num_frames=num_frames)
        self._apply_frame_shape_jitter(seq)
        trajectory = np.asarray(seq["trajectory"], dtype=np.float32)
        if len(trajectory) == 0:
            pair_delta = np.zeros((0, 2), dtype=np.float32)
            pair_valid = np.zeros((0,), dtype=bool)
        else:
            pair_delta = np.zeros_like(trajectory, dtype=np.float32)
            pair_delta[1:] = trajectory[1:] - trajectory[:-1]
            pair_valid = np.ones((trajectory.shape[0],), dtype=bool)
            pair_valid[0] = False
        seq["pair_dxdy"] = pair_delta
        seq["pair_valid"] = pair_valid
        seq["track_id"] = "same_foreground"
        seq["tracking_mode"] = self.mode
        return seq
