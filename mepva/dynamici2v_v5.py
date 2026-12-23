"""
DynI2V Augmentation V5

设计相比 V3 的关键改动：

1. 可变长度序列
   generate_sequence(image, mask, num_frames=None) 接受 num_frames，
   None 时从 (2, 8) 随机采样。anchor 长度灵活，符合真实视频里
   "一个场景有时长有时短" 的节奏。

2. Anchor 帧分级
   anchor 帧（第0帧）有 30% 概率完全清洁（quality=1.0，跳过所有退化），
   50% 仅有轻微环境退化，20% 中等退化。让 quality 高分段有真实样本，
   避免 binary classifier 因为缺少 class 1 样本而塌缩。

3. 基于 2D 轨迹的位移
   每个 sequence 在 2D 平面上有一条 anchor-centered 的随机游走轨迹。
   每帧的位置是轨迹上的一个点，速度（=相邻位置差）决定 motion blur。
   距离 anchor 越远，"偏离原点"越多。这天然实现了 recovery：
   轨迹会自然地回到 anchor 附近。

4. State 用 Markov 转移决定
   不再是固定列表 ["stable", "transit", "transit", "turbulent"]，
   而是从一个转移矩阵采样。允许 turbulent -> stable 的恢复，
   节奏更接近真实手术视频。

5. State 弱绑定 quality range
   每个 state 的位移参数让 quality 大概率落入指定范围，但不强制。
   配置里用 quality_hint 标注，方便诊断。

6. 输出更多 metadata
   除了 V3 的 images/masks/quality_labels/clarities，新增：
     frame_states: list[str]   每帧的状态名
     is_anchor: np.ndarray     哪些帧是 anchor 类型
     trajectory: np.ndarray    [T, 2] 每帧在 2D 平面的位置
     speeds: np.ndarray        [T] 每帧的速度（位置差的模）

经验分布（基于 60x60 lesion in 352x352 image, 1000 sequences）:
  state      |  mean  |  p25   |  p75   |  count
  anchor     |  0.96  |  0.94  |  1.00  |  20%
  stable     |  0.92  |  0.89  |  0.96  |  56%
  transit    |  0.82  |  0.76  |  0.89  |  15%
  turbulent  |  0.72  |  0.65  |  0.81  |  9%

二分类 threshold 推荐:
  threshold=0.95 -> class 1 占 ~33%  (推荐 default)
    含义: class 1 = "几乎没有退化的清晰锚点"，class 0 = "已开始退化"
    pristine anchor (q=1.0) 全部进 class 1
    light anchor (q≈0.96) 大部分进 class 1
    moderate anchor 和所有非 anchor 帧大部分进 class 0

  threshold=0.90 -> class 1 占 ~60%
    更宽松，class 1 包含部分 stable 帧

注意：实际跑训练前必须采样 ~50 个 batch 看自己数据上的分布，
然后选 threshold = numpy.percentile(qs, 67) 让 class 1 占 33%。
不同的 lesion 大小、不同的 base dataset 会让分布形状变化。
"""

import copy
import numpy as np
import cv2
import torch
import random
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass, field


# ============================================================================
# V5 Config
# ============================================================================

DYNI2V_V5_CONFIG = {
    # ---------- Sequence structure ----------
    "sequence": {
        "default_num_frames": 4,           # 兼容 V3 默认
        "num_frames_range": (2, 8),        # 随机采样时的范围
        "warmup_frames": 0,                # v5 不固定 anchor 后 warmup；让 Markov 自己产生 clean/blur/recovery
        "force_degraded_last_prob": 0.0,   # v5 禁止固定最后一帧变差，避免学到时间位置 shortcut
    },

    # ---------- Anchor diversity ----------
    # 概率必须加和为 1.0
    "anchor_diversity": {
        "pristine_prob": 0.30,             # 完全无退化（quality=1.0）
        "light_prob": 0.50,                # 只有轻微环境退化
        "moderate_prob": 0.20,             # 中等环境退化（V3 默认行为）
    },

    # ---------- Zoom-crop-first local view ----------
    # 先围绕息肉/有效 mask 采样一个局部视野，再在这个局部视野内生成连续轨迹。
    # 这样 trajectory 对应的是单张图内真实连续的局部观察窗口，而不是把整图平移到越界后靠
    # BORDER_REFLECT/zero mask 硬补。若局部视野不足以容纳较大运动，会自动收缩 max_radius。
    "zoom_crop": {
        "enabled": True,
        "probability": 0.90,
        "scale_range": (0.70, 0.92),       # crop 边长占原图短边比例；越小越像 zoom-in
        "min_bbox_area_ratio": 0.0005,     # mask 太小/为空时退回中心 crop
        "target_safe_margin_px": 10.0,     # 轨迹到局部视野边界至少保留的输出像素边距
        "radius_safety_factor": 0.85,      # safe_radius = margin * factor
        "min_safe_radius": 8.0,            # 太小则认为该 crop 不适合强运动
        "max_retries": 12,
    },

    # ---------- 2D Trajectory model ----------
    # 每帧位置 = 上一帧位置 + 该帧 state 决定的位移采样
    # 中心拉力让轨迹倾向于回到 anchor (0, 0)，但太强会让位移在大尺度上自我抵消
    # 实测 0.15 偏强（turbulent 帧 quality 仍 ~0.75），改为 0.08 让大位移有效保留
    "trajectory": {
        "center_pull": 0.08,               # 每帧朝原点的拉力系数 [0, 1]
        "max_radius": 80.0,                # 全局上限；zoom-crop 会按局部安全区间自适应收缩
        "max_offset_per_frame": 45.0,      # 单帧最大位移；zoom-crop 会按局部安全区间自适应收缩
    },

    # ---------- States ----------
    # 每个 state 决定单帧位移（叠加在轨迹上）的尺度
    # 比 V3 略放大，让 turbulent 真正能拉低 quality 到 ~0.4
    "states": {
        "anchor": {
            "step_std": (0.0, 0.0),
            "quality_hint": (0.95, 1.00),
        },
        "stable": {
            "step_std": (1.5, 2.2),
            "quality_hint": (0.82, 0.96),
        },
        "transit": {
            "step_std": (6.0, 8.0),
            "quality_hint": (0.58, 0.80),
        },
        "turbulent": {
            "step_std": (14.0, 19.0),
            "quality_hint": (0.25, 0.58),
        },
        "recovery": {
            "step_std": (2.0, 3.0),
            "quality_hint": (0.78, 0.94),
        },
    },

    # ---------- State transition (Markov) ----------
    # 每帧从当前 state 转移到下一个 state 的概率
    # 行 = 当前 state，列 = 下一帧 state
    # state 顺序: stable, transit, turbulent
    "state_transition": {
        "matrix": np.array([
            # to: stable, transit, turbulent, recovery
            [0.46,    0.28,    0.10,      0.16],     # stable: mostly remain usable, sometimes drift
            [0.24,    0.34,    0.22,      0.20],     # transit: may worsen or recover
            [0.14,    0.26,    0.30,      0.30],     # turbulent: explicit recovery is common
            [0.58,    0.22,    0.06,      0.14],     # recovery: usually returns to stable
        ]),
        "states": ["stable", "transit", "turbulent", "recovery"],
        "warmup_state": "stable",
        "initial_probs": [0.55, 0.20, 0.05, 0.20],
    },

    # ---------- Streaming labels (label-free policy targets) ----------
    "streaming_policy": {
        "write_quality_threshold": 0.84,
        "read_quality_threshold": 0.76,
        "max_anchor_age": 4,
        "min_write_gap": 2,
        "force_first_write": True,
        "force_at_least_one_read": True,
    },

    # ---------- Layer 2: motion blur (per-frame, by speed) ----------
    "motion": {
        "blur_scale": 0.8,
        "max_kernel": 35,
        "min_speed_for_blur": 2.0,
    },

    # ---------- Layer 3: optical (sequence-uniform) ----------
    "optical": {
        "defocus": {
            "enabled": True,
            "probability": 0.20,
            "kernel_range": (3, 7),
            "anchor_pristine_skip": True,   # pristine anchor 跳过
            "anchor_light_skip": True,
        },
        "distortion": {
            "enabled": True,
            "probability": 0.30,
            "distort_limit": 0.05,
            "shift_limit": 0.05,
            "anchor_pristine_skip": True,
            "anchor_light_skip": False,     # light 仍可有轻微 distortion
        },
    },

    # ---------- Layer 4: environmental (sequence-uniform) ----------
    "environmental": {
        "brightness_contrast": {
            "enabled": True,
            "probability": 1.0,
            # light 等级用更窄的范围
            "brightness_range_full": (-0.10, 0.20),
            "contrast_range_full": (0.80, 1.20),
            "brightness_range_light": (-0.05, 0.10),
            "contrast_range_light": (0.92, 1.08),
            "anchor_pristine_skip": True,
        },
        "fog": {
            "enabled": True,
            "probability": 0.30,
            "intensity_range": (0.30, 0.60),
            "anchor_pristine_skip": True,
            "anchor_light_skip": True,      # light anchor 也跳过 fog
        },
        "light_spots": {
            "enabled": True,
            "probability": 0.80,
            "num_spots": 1,
            "radius_range": (5, 40),
            "intensity": 0.85,
            "anchor_pristine_skip": True,
            "anchor_light_skip": False,     # 光斑是物理常态，light 仍可有
        },
    },

    # ---------- Layer 5: digital (sequence-uniform) ----------
    "digital": {
        "compression": {
            "enabled": True,
            "probability": 0.50,
            "quality_range_full": (30, 70),
            "quality_range_light": (60, 90),
            "anchor_pristine_skip": True,
        },
    },

    # ---------- Quality label weights ----------
    "quality_weights": {
        "motion_clarity":      0.30,
        "focus_clarity":       0.15,
        "exposure_quality":    0.15,
        "visibility":          0.10,
        "compression_quality": 0.10,
        "mask_iou":            0.20,
    },

    # ---------- Causality ----------
    "causality": {
        "speed_defocus_boost": 0.30,
        "speed_threshold": 10.0,
    },
}


# ============================================================================
# Degradation primitives (与 V3 完全一致, 保留以减少 import 依赖)
# ============================================================================

def create_motion_blur_kernel(angle: float, length: int) -> np.ndarray:
    length = max(3, int(length))
    kernel_size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    dx = np.cos(angle) * (kernel_size // 2)
    dy = np.sin(angle) * (kernel_size // 2)
    pt1 = (int(center - dx), int(center - dy))
    pt2 = (int(center + dx), int(center + dy))
    cv2.line(kernel, pt1, pt2, 1.0, thickness=1)
    kernel = kernel / (kernel.sum() + 1e-8)
    return kernel


def apply_motion_blur(image, dx, dy, scale=0.8, max_kernel=35):
    speed = np.sqrt(dx ** 2 + dy ** 2)
    if speed < 2:
        return image, 1.0
    angle = np.arctan2(dy, dx)
    kernel_size = max(3, min(int(speed * scale), max_kernel))
    kernel = create_motion_blur_kernel(angle, kernel_size)
    blurred = cv2.filter2D(image, -1, kernel)
    motion_clarity = max(0.0, 1.0 - (kernel_size - 3) / (max_kernel - 3))
    return blurred, motion_clarity


def apply_translation(image, mask, dx, dy):
    H, W = image.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    trans_image = cv2.warpAffine(image, M, (W, H), borderMode=cv2.BORDER_REFLECT_101)
    trans_mask = cv2.warpAffine(
        mask.astype(np.float32), M, (W, H),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return trans_image, trans_mask.astype(mask.dtype)


def apply_gaussian_blur(image, kernel_size):
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    focus_clarity = max(0.0, 1.0 - (kernel_size - 3) / 10.0)
    return blurred, focus_clarity


def apply_brightness_contrast(image, brightness, contrast):
    img_float = image.astype(np.float32)
    img_float = (img_float - 128) * contrast + 128
    img_float = img_float + brightness * 255
    result = np.clip(img_float, 0, 255).astype(np.uint8)
    brightness_penalty = abs(brightness) / 0.2
    contrast_penalty = abs(contrast - 1.0) / 0.2
    exposure_quality = max(0.0, 1.0 - 0.5 * (brightness_penalty + contrast_penalty))
    return result, exposure_quality


def apply_fog(image, intensity):
    fog_layer = np.ones_like(image, dtype=np.float32) * 255
    img_float = image.astype(np.float32)
    fogged = img_float * (1 - intensity) + fog_layer * intensity
    return np.clip(fogged, 0, 255).astype(np.uint8), 1.0 - intensity


def apply_light_spots(image, num_spots, radius_range, intensity):
    H, W = image.shape[:2]
    result = image.astype(np.float32)
    for _ in range(num_spots):
        cx = np.random.randint(0, W)
        cy = np.random.randint(0, H)
        radius = np.random.randint(radius_range[0], radius_range[1])
        Y, X = np.ogrid[:H, :W]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        spot = np.clip(1 - dist / radius, 0, 1)
        for c in range(3):
            result[:, :, c] = result[:, :, c] * (1 - spot * intensity) + 255 * spot * intensity
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_optical_distortion(image, mask, distort, shift):
    H, W = image.shape[:2]
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    cx, cy = W / 2, H / 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_norm = r / max(cx, cy)
    factor = 1 + distort * r_norm ** 2
    map_x = cx + (x - cx) * factor + shift * W * (np.random.random() - 0.5)
    map_y = cy + (y - cy) * factor + shift * H * (np.random.random() - 0.5)
    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)
    distorted_image = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
    distorted_mask = cv2.remap(mask.astype(np.float32), map_x, map_y,
                               cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return distorted_image, distorted_mask.astype(np.uint8)


def apply_compression(image, quality):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode('.jpg', image, encode_param)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded, quality / 100.0


def compute_mask_iou(mask1, mask2):
    m1 = mask1 > 127
    m2 = mask2 > 127
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return 1.0 if union == 0 else inter / union


def _mask_bbox(mask: np.ndarray, min_area_ratio: float = 0.0005) -> Optional[Tuple[int, int, int, int]]:
    """Return inclusive bbox (x0, y0, x1, y1) for a binary mask, or None."""
    H, W = mask.shape[:2]
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    area = float(len(xs)) / float(max(H * W, 1))
    if area < min_area_ratio:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _safe_radius_from_bbox(mask: np.ndarray, cfg: dict) -> float:
    bbox = _mask_bbox(mask, cfg.get("min_bbox_area_ratio", 0.0005))
    H, W = mask.shape[:2]
    if bbox is None:
        # no confident lesion: use a conservative global-local interval
        raw = min(H, W) * 0.20
    else:
        x0, y0, x1, y1 = bbox
        raw = min(x0, y0, W - 1 - x1, H - 1 - y1)
    raw = max(0.0, raw - float(cfg.get("target_safe_margin_px", 10.0)))
    return float(raw * float(cfg.get("radius_safety_factor", 0.85)))


def zoom_crop_local_view(
    image: np.ndarray,
    mask: np.ndarray,
    config: dict,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Crop a local mask-centered view and resize back to the original size.

    The goal is not arbitrary image augmentation; it is to create a local field of
    view where the later synthetic trajectory is physically plausible: the target
    has enough margin to move continuously without leaving the sampled view.
    """
    zcfg = config.get("zoom_crop", {})
    H, W = image.shape[:2]
    meta: Dict[str, object] = {
        "enabled": False,
        "crop_box": (0, 0, W, H),
        "safe_radius": _safe_radius_from_bbox(mask, zcfg),
        "scale": 1.0,
    }
    if not zcfg.get("enabled", False) or random.random() > float(zcfg.get("probability", 1.0)):
        return image, mask, meta

    bbox = _mask_bbox(mask, zcfg.get("min_bbox_area_ratio", 0.0005))
    if bbox is None:
        cx, cy = W / 2.0, H / 2.0
        bw, bh = W * 0.35, H * 0.35
    else:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0
        bw, bh = max(1.0, x1 - x0 + 1.0), max(1.0, y1 - y0 + 1.0)

    smin, smax = zcfg.get("scale_range", (0.70, 0.92))
    smin, smax = float(smin), float(smax)
    min_side = float(min(H, W))
    target_margin = float(zcfg.get("target_safe_margin_px", 10.0))
    best = None
    for _ in range(int(zcfg.get("max_retries", 12))):
        scale = random.uniform(smin, smax)
        crop_size = int(round(scale * min_side))
        # Ensure the mask is not cropped too aggressively; leave at least a
        # statistical safety band around it before resize-back.
        crop_size = max(crop_size, int(np.ceil(max(bw, bh) + 2.0 * target_margin)))
        crop_size = min(crop_size, min(H, W))
        jitter = max(0.0, crop_size * 0.08)
        jx = random.uniform(-jitter, jitter)
        jy = random.uniform(-jitter, jitter)
        left = int(round(np.clip(cx + jx - crop_size / 2.0, 0, W - crop_size)))
        top = int(round(np.clip(cy + jy - crop_size / 2.0, 0, H - crop_size)))
        right, bottom = left + crop_size, top + crop_size
        cropped_mask = mask[top:bottom, left:right]
        safe = _safe_radius_from_bbox(cropped_mask, zcfg)
        candidate = (safe, left, top, right, bottom, crop_size)
        if best is None or safe > best[0]:
            best = candidate
        if safe >= float(zcfg.get("min_safe_radius", 8.0)):
            break

    if best is None:
        return image, mask, meta
    safe, left, top, right, bottom, crop_size = best
    cropped_img = image[top:bottom, left:right]
    cropped_mask = mask[top:bottom, left:right]
    resized_img = cv2.resize(cropped_img, (W, H), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(cropped_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    safe_resized = _safe_radius_from_bbox(resized_mask, zcfg)
    meta.update({
        "enabled": True,
        "crop_box": (int(left), int(top), int(right), int(bottom)),
        "safe_radius": float(safe_resized),
        "scale": float(crop_size / min_side),
    })
    return resized_img, resized_mask.astype(mask.dtype), meta


# ============================================================================
# Sequence-level environment params
# ============================================================================

@dataclass
class SequenceEnvironmentParams:
    apply_defocus: bool = False
    defocus_kernel: int = 3
    apply_distortion: bool = False
    distort_value: float = 0.0
    shift_value: float = 0.0
    apply_brightness_contrast: bool = False
    brightness: float = 0.0
    contrast: float = 1.0
    apply_fog: bool = False
    fog_intensity: float = 0.0
    apply_light_spots: bool = False
    light_spots_params: dict = None
    apply_compression: bool = False
    compression_quality: int = 70
    focus_clarity: float = 1.0
    exposure_quality: float = 1.0
    visibility: float = 1.0
    compression_quality_score: float = 1.0


def sample_sequence_environment(
    config: dict,
    anchor_grade: str = "moderate",
) -> SequenceEnvironmentParams:
    """
    Sample sequence-uniform environmental parameters.

    anchor_grade in {"pristine", "light", "moderate"}:
        pristine: skip every degradation flagged anchor_pristine_skip
        light:    use light-range parameters for those flagged
                  anchor_light_skip=False, skip those with =True
        moderate: V3-default behavior
    """
    p = SequenceEnvironmentParams()
    is_pristine = (anchor_grade == "pristine")
    is_light = (anchor_grade == "light")

    optical = config["optical"]
    env = config["environmental"]
    digital = config["digital"]

    # Defocus
    cfg = optical["defocus"]
    skip_defocus = (
        (is_pristine and cfg.get("anchor_pristine_skip", False)) or
        (is_light and cfg.get("anchor_light_skip", False))
    )
    if cfg["enabled"] and not skip_defocus:
        if random.random() < cfg["probability"]:
            p.apply_defocus = True
            k_min, k_max = cfg["kernel_range"]
            p.defocus_kernel = random.randint(k_min, k_max)
            p.focus_clarity = max(0.0, 1.0 - (p.defocus_kernel - 3) / 10.0)

    # Distortion
    cfg = optical["distortion"]
    skip_distortion = (
        (is_pristine and cfg.get("anchor_pristine_skip", False)) or
        (is_light and cfg.get("anchor_light_skip", False))
    )
    if cfg["enabled"] and not skip_distortion:
        if random.random() < cfg["probability"]:
            p.apply_distortion = True
            p.distort_value = random.uniform(0, cfg["distort_limit"])
            p.shift_value = random.uniform(0, cfg["shift_limit"])

    # Brightness/contrast
    cfg = env["brightness_contrast"]
    skip_bc = is_pristine and cfg.get("anchor_pristine_skip", False)
    if cfg["enabled"] and not skip_bc:
        if random.random() < cfg["probability"]:
            p.apply_brightness_contrast = True
            if is_light:
                b_min, b_max = cfg["brightness_range_light"]
                c_min, c_max = cfg["contrast_range_light"]
            else:
                b_min, b_max = cfg["brightness_range_full"]
                c_min, c_max = cfg["contrast_range_full"]
            p.brightness = random.uniform(b_min, b_max)
            p.contrast = random.uniform(c_min, c_max)
            bp = abs(p.brightness) / 0.2
            cp = abs(p.contrast - 1.0) / 0.2
            p.exposure_quality = max(0.0, 1.0 - 0.5 * (bp + cp))

    # Fog
    cfg = env["fog"]
    skip_fog = (
        (is_pristine and cfg.get("anchor_pristine_skip", False)) or
        (is_light and cfg.get("anchor_light_skip", False))
    )
    if cfg["enabled"] and not skip_fog:
        if random.random() < cfg["probability"]:
            p.apply_fog = True
            i_min, i_max = cfg["intensity_range"]
            p.fog_intensity = random.uniform(i_min, i_max)
            p.visibility = 1.0 - p.fog_intensity

    # Light spots
    cfg = env["light_spots"]
    skip_spots = (
        (is_pristine and cfg.get("anchor_pristine_skip", False)) or
        (is_light and cfg.get("anchor_light_skip", False))
    )
    if cfg["enabled"] and not skip_spots:
        if random.random() < cfg["probability"]:
            p.apply_light_spots = True
            p.light_spots_params = {
                "num_spots": cfg["num_spots"],
                "radius_range": cfg["radius_range"],
                "intensity": cfg["intensity"],
            }

    # Compression
    cfg = digital["compression"]
    skip_comp = is_pristine and cfg.get("anchor_pristine_skip", False)
    if cfg["enabled"] and not skip_comp:
        if random.random() < cfg["probability"]:
            p.apply_compression = True
            if is_light:
                q_min, q_max = cfg["quality_range_light"]
            else:
                q_min, q_max = cfg["quality_range_full"]
            p.compression_quality = random.randint(q_min, q_max)
            p.compression_quality_score = p.compression_quality / 100.0

    return p


# ============================================================================
# State trajectory sampler
# ============================================================================

def sample_state_trajectory(num_frames: int, config: dict) -> List[str]:
    """Generate a non-monotonic single-scene quality trajectory.

    Frame 0 is still a bootstrap frame, but frames after it are sampled from a
    Markov chain with explicit recovery. V5 deliberately removes the old
    "force degraded last frame" shortcut so the model cannot solve the task by
    timestep position alone.
    """
    if num_frames <= 0:
        return []
    states = ["anchor"]
    if num_frames == 1:
        return states

    trans_cfg = config["state_transition"]
    matrix = np.asarray(trans_cfg["matrix"], dtype=np.float64)
    state_names = list(trans_cfg["states"])
    matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-8)
    init_probs = np.asarray(trans_cfg.get("initial_probs", [1.0 / len(state_names)] * len(state_names)), dtype=np.float64)
    init_probs = init_probs / max(init_probs.sum(), 1e-8)
    state_to_idx = {n: i for i, n in enumerate(state_names)}

    current = str(np.random.choice(state_names, p=init_probs))
    while len(states) < num_frames:
        states.append(current)
        idx = state_to_idx[current]
        current = str(np.random.choice(state_names, p=matrix[idx]))

    # Encourage at least one burst and one usable/recovery frame in longer
    # episodes, without fixing their positions.
    if num_frames >= 6:
        body = list(range(1, num_frames))
        if not any(s in ("transit", "turbulent") for s in states[1:]):
            states[int(np.random.choice(body))] = "turbulent"
        if not any(s in ("stable", "recovery") for s in states[2:]):
            states[int(np.random.choice(body[1:]))] = "recovery"
    return states


def derive_streaming_labels(quality: np.ndarray, config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive deploy-like write/read labels from a quality trajectory.

    These are not oracle GT labels. They encode the intended streaming policy:
    refresh memory on high-quality frames, read memory on low-quality frames,
    and track anchor age. Tensor shapes are [T].
    """
    q = np.asarray(quality, dtype=np.float32)
    T = int(q.shape[0])
    pcfg = config.get("streaming_policy", {})
    write_thr = float(pcfg.get("write_quality_threshold", 0.84))
    read_thr = float(pcfg.get("read_quality_threshold", 0.76))
    min_gap = int(pcfg.get("min_write_gap", 2))
    max_age = int(pcfg.get("max_anchor_age", 4))
    should_write = np.zeros(T, dtype=bool)
    should_read = np.zeros(T, dtype=bool)
    anchor_age = np.zeros(T, dtype=np.float32)
    valid_temporal_link = np.ones(T, dtype=bool)

    last_write = -10**6
    if T > 0 and bool(pcfg.get("force_first_write", True)):
        should_write[0] = True
        last_write = 0
    for t in range(1, T):
        age = t - last_write if last_write >= 0 else max_age + 1
        anchor_age[t] = float(age)
        if q[t] >= write_thr and age >= min_gap:
            should_write[t] = True
            last_write = t
            anchor_age[t] = 0.0
        elif q[t] <= read_thr and last_write >= 0 and age <= max_age:
            should_read[t] = True

    if T >= 4 and bool(pcfg.get("force_at_least_one_read", True)) and not should_read[1:].any():
        non_write = np.where(~should_write)[0]
        non_write = non_write[non_write > 0]
        if len(non_write) > 0:
            t = int(non_write[np.argmin(q[non_write])])
            should_read[t] = True
    return should_write, should_read, anchor_age, valid_temporal_link


def sample_anchor_grade(config: dict) -> str:
    """Pick anchor grade from anchor_diversity probabilities."""
    cfg = config["anchor_diversity"]
    grades = ["pristine", "light", "moderate"]
    probs = [cfg["pristine_prob"], cfg["light_prob"], cfg["moderate_prob"]]
    s = sum(probs)
    if s <= 0:
        return "moderate"
    probs = [p / s for p in probs]
    return np.random.choice(grades, p=probs)


# ============================================================================
# 2D Trajectory sampler
# ============================================================================

def sample_trajectory(
    states: List[str],
    config: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a 2D trajectory for the given state sequence.

    Returns:
        positions: [T, 2] (x, y) position relative to anchor for each frame.
                   positions[0] = (0, 0) for the anchor.
        speeds:    [T] magnitude of (positions[t] - positions[t-1]).
                   speeds[0] = 0 by convention.
    """
    T = len(states)
    state_cfg = config["states"]
    traj_cfg = config["trajectory"]

    positions = np.zeros((T, 2), dtype=np.float32)
    speeds = np.zeros(T, dtype=np.float32)
    main_angle = np.random.uniform(0, 2 * np.pi)
    center_pull = traj_cfg["center_pull"]
    max_radius = traj_cfg["max_radius"]
    max_offset = traj_cfg["max_offset_per_frame"]

    for t in range(1, T):
        s_cfg = state_cfg.get(states[t], state_cfg["stable"])
        std_x, std_y = s_cfg["step_std"]

        # Sample a step in the main_angle direction with state-specific scale.
        ddx = np.random.normal(0, std_x)
        ddy = np.random.normal(0, std_y)
        ddx += 0.3 * np.cos(main_angle) * abs(ddx)
        ddy += 0.3 * np.sin(main_angle) * abs(ddy)

        # Apply center pull: each frame is gently pulled back to anchor.
        # This is what creates natural recovery — even without an explicit
        # "recovery" state, after some turbulent steps the trajectory drifts
        # back toward the origin, lowering speed and raising quality.
        prev = positions[t - 1]
        pull_x = -prev[0] * center_pull
        pull_y = -prev[1] * center_pull

        new_pos = prev + np.array([ddx + pull_x, ddy + pull_y], dtype=np.float32)

        # Cap at max_radius (hard boundary)
        r = np.sqrt(new_pos[0] ** 2 + new_pos[1] ** 2)
        if r > max_radius:
            new_pos = new_pos * (max_radius / r)

        # Cap per-frame displacement (used by motion blur)
        step = new_pos - prev
        step_norm = np.sqrt(step[0] ** 2 + step[1] ** 2)
        if step_norm > max_offset:
            step = step * (max_offset / step_norm)
            new_pos = prev + step

        positions[t] = new_pos
        speeds[t] = np.sqrt(step[0] ** 2 + step[1] ** 2)

    return positions, speeds


# ============================================================================
# V4 Generator
# ============================================================================

class StreamingDegradationGeneratorV5:
    """
    Streaming-style single-scene synthetic video generator.

    V5 intentionally avoids fixed monotonic degradation. It samples burst and
    recovery states, then derives write/read pseudo-anchor labels from the
    generated quality trajectory.
    """

    def __init__(self, config: dict = None):
        self.config = config if config else DYNI2V_V5_CONFIG
        self.motion_cfg = self.config["motion"]
        self.quality_weights = self.config["quality_weights"]
        self.causality_cfg = self.config["causality"]

    # ------------------------------------------------------------------
    def _compute_quality(
        self,
        motion_clarity: float,
        focus_clarity: float,
        exposure_quality: float,
        visibility: float,
        compression_quality: float,
        mask_iou: float,
    ) -> float:
        w = self.quality_weights
        q = (
            w["motion_clarity"] * motion_clarity
            + w["focus_clarity"] * focus_clarity
            + w["exposure_quality"] * exposure_quality
            + w["visibility"] * visibility
            + w["compression_quality"] * compression_quality
            + w["mask_iou"] * mask_iou
        )
        return float(np.clip(q, 0.0, 1.0))

    # ------------------------------------------------------------------
    def _apply_seq_degradations(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        env: SequenceEnvironmentParams,
        speed: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        focus_clarity = env.focus_clarity

        apply_defocus = env.apply_defocus
        if speed > self.causality_cfg["speed_threshold"]:
            if random.random() < self.causality_cfg["speed_defocus_boost"]:
                apply_defocus = True
                env.defocus_kernel = min(env.defocus_kernel + 2, 9)
                focus_clarity = max(0.0, 1.0 - (env.defocus_kernel - 3) / 10.0)

        if apply_defocus:
            image, focus_clarity = apply_gaussian_blur(image, env.defocus_kernel)

        if env.apply_distortion:
            image, mask = apply_optical_distortion(
                image, mask, env.distort_value, env.shift_value
            )

        if env.apply_brightness_contrast:
            image, _ = apply_brightness_contrast(image, env.brightness, env.contrast)

        if env.apply_fog:
            image, _ = apply_fog(image, env.fog_intensity)

        if env.apply_light_spots:
            image = apply_light_spots(
                image,
                env.light_spots_params["num_spots"],
                env.light_spots_params["radius_range"],
                env.light_spots_params["intensity"],
            )

        if env.apply_compression:
            image, _ = apply_compression(image, env.compression_quality)

        return image, mask, focus_clarity

    # ------------------------------------------------------------------
    def generate_sequence(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        num_frames: Optional[int] = None,
        env_params: Optional[SequenceEnvironmentParams] = None,
        anchor_grade: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Args:
            image: [H, W, C] uint8.
            mask:  [H, W] uint8.
            num_frames: int or None. None -> sample from
                config['sequence']['num_frames_range'].
            env_params: optional pre-sampled environment params. Mostly
                for ablation; leave None.
            anchor_grade: 'pristine' | 'light' | 'moderate' or None.
                None -> sample from anchor_diversity.

        Returns:
            dict with keys (V3-compatible plus extras):
              images:         [T, H, W, C] float32 (range 0..255)
              masks:          [T, H, W] uint8
              quality_labels: [T] float32 in [0, 1]
              clarities:      [T] float32 in [0, 1]
              frame_states:   list[str], length T
              is_anchor:      [T] bool, only frame 0 is True
              anchor_grade:   str
              trajectory:     [T, 2] float32, positions relative to anchor
              speeds:         [T] float32
        """
        H, W = image.shape[:2]
        C = image.shape[2] if image.ndim == 3 else 1

        # Zoom-crop first: create a local field of view before sampling motion.
        # The crop is resized back to the requested network resolution, so the
        # downstream model/loader contract stays unchanged while trajectory limits
        # are adapted to the actual safe margin around the object.
        image, mask, zoom_meta = zoom_crop_local_view(image, mask, self.config)
        local_config = self.config
        # Always respect the safe radius, even if zoom-crop is skipped by
        # probability. Longer sequences otherwise can drift outside the original
        # mask support on edge-biased samples.
        safe_radius = float(zoom_meta.get("safe_radius", 0.0))
        if safe_radius > 0:
            local_config = copy.deepcopy(self.config)
            traj = local_config["trajectory"]
            traj["max_radius"] = float(min(traj["max_radius"], safe_radius))
            traj["max_offset_per_frame"] = float(min(traj["max_offset_per_frame"], max(2.0, safe_radius * 0.65)))

        # Pick T
        if num_frames is None:
            num_frames = int(np.random.randint(
                self.config["sequence"]["num_frames_range"][0],
                self.config["sequence"]["num_frames_range"][1] + 1,
            ))
        num_frames = max(1, int(num_frames))

        # Pick anchor grade (controls how heavy the env degradation is)
        if anchor_grade is None:
            anchor_grade = sample_anchor_grade(self.config)

        # Sequence-level env params
        if env_params is None:
            env_params = sample_sequence_environment(self.config, anchor_grade=anchor_grade)

        # State trajectory + 2D positions
        states = sample_state_trajectory(num_frames, local_config)
        positions, speeds = sample_trajectory(states, local_config)

        # Outputs
        images = np.zeros((num_frames, H, W, C), dtype=np.float32)
        masks = np.zeros((num_frames, H, W), dtype=np.uint8)
        quality_labels = np.zeros(num_frames, dtype=np.float32)
        clarities = np.zeros(num_frames, dtype=np.float32)

        anchor_mask = mask.copy()

        for t in range(num_frames):
            if t == 0:
                # Anchor frame
                if anchor_grade == "pristine":
                    # No degradation at all -> quality is exactly 1.0
                    images[0] = image.astype(np.float32)
                    masks[0] = mask
                    quality_labels[0] = 1.0
                    clarities[0] = 1.0
                else:
                    # Light or moderate: only sequence-level degradations
                    frame_img = image.copy()
                    frame_mask = mask.copy()
                    frame_img, frame_mask, focus_c = self._apply_seq_degradations(
                        frame_img, frame_mask, env_params, speed=0.0
                    )
                    q = self._compute_quality(
                        motion_clarity=1.0,
                        focus_clarity=focus_c,
                        exposure_quality=env_params.exposure_quality,
                        visibility=env_params.visibility,
                        compression_quality=env_params.compression_quality_score,
                        mask_iou=1.0,
                    )
                    images[0] = frame_img.astype(np.float32)
                    masks[0] = frame_mask
                    quality_labels[0] = q
                    clarities[0] = q
            else:
                # Non-anchor: translate by (positions[t]) and apply blur+seq deg
                dx, dy = positions[t]
                step_dx, step_dy = positions[t] - positions[t - 1]
                speed = speeds[t]

                frame_img, frame_mask = apply_translation(image, mask, dx, dy)

                motion_clarity = 1.0
                if speed > self.motion_cfg["min_speed_for_blur"]:
                    frame_img, motion_clarity = apply_motion_blur(
                        frame_img,
                        step_dx,
                        step_dy,
                        self.motion_cfg["blur_scale"],
                        self.motion_cfg["max_kernel"],
                    )

                frame_img, frame_mask, focus_c = self._apply_seq_degradations(
                    frame_img, frame_mask, env_params, speed
                )

                m_iou = compute_mask_iou(anchor_mask, frame_mask)
                q = self._compute_quality(
                    motion_clarity=motion_clarity,
                    focus_clarity=focus_c,
                    exposure_quality=env_params.exposure_quality,
                    visibility=env_params.visibility,
                    compression_quality=env_params.compression_quality_score,
                    mask_iou=m_iou,
                )
                images[t] = frame_img.astype(np.float32)
                masks[t] = frame_mask
                quality_labels[t] = q
                clarities[t] = motion_clarity * focus_c

        should_write, should_read, anchor_age, valid_temporal_link = derive_streaming_labels(quality_labels, self.config)

        return {
            "images": images,
            "masks": masks,
            "quality_labels": quality_labels,
            "clarities": clarities,
            "frame_states": states,
            # Backward-compatible name consumed by existing MAR training code:
            # in V5, anchors are all high-quality pseudo-write candidates, not
            # only frame 0.
            "is_anchor": should_write,
            "should_write": should_write,
            "should_read": should_read,
            "anchor_age": anchor_age,
            "valid_temporal_link": valid_temporal_link,
            "anchor_grade": anchor_grade,
            "trajectory": positions,
            "speeds": speeds,
            "zoom_crop": zoom_meta,
        }