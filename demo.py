"""Animate MEPVA on one polyp image and its mask, in the style of the paper figures.

    python demo.py --image polyp.jpg --mask polyp_mask.jpg --output assets

Writes two GIFs, both made with the training-time generator in ``mepva/``:

  episode.gif   one still image becomes a pseudo-video (animated Figure 1)
  tracking.gif  the previous prediction is warped by the known motion and
                compared with the current mask (animated ME-Loss of Figure 2)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mepva.losses import soft_dice_loss, translate
from mepva.model import build_segformer_b0, load_checkpoint
from mepva.tracking import TrackingDynI2VGenerator

SIZE, SS = 224, 2  # network input; everything is drawn at SS x and reduced at the end
WHITE, BLACK, GREY, GRID = (255, 255, 255), (0, 0, 0), (120, 120, 120), (243, 226, 205)
LILAC, SKY, CREAM = (246, 243, 255), (243, 251, 255), (255, 247, 232)
RED, PINK, ORANGE, BLUE = (240, 60, 60), (255, 153, 153), (249, 115, 22), (37, 99, 235)
GREEN, PURPLE, ARROW = (130, 200, 165), (168, 85, 230), (96, 165, 250)
FLAT = [WHITE, BLACK, GREY, GRID, LILAC, SKY, CREAM, RED, PINK, ORANGE, BLUE, GREEN, PURPLE, ARROW, (252, 208, 200)]
FONTS = ("LiberationMono-Bold.ttf", "Courier New Bold.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf")


def font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size * SS)
        except OSError:
            continue
    return ImageFont.load_default()


class Canvas:
    """PIL drawing in final-pixel coordinates."""

    def __init__(self, width, height):
        self.image = Image.new("RGB", (width * SS, height * SS), WHITE)
        self.draw = ImageDraw.Draw(self.image)

    def panel(self, x0, y0, x1, y1, fill):
        self.draw.rounded_rectangle([v * SS for v in (x0, y0, x1, y1)], 14 * SS, fill=fill, outline=BLACK, width=2 * SS)

    def text(self, x, y, value, size=16, fill=BLACK, anchor="mm", box=None):
        f = font(size)
        if box:
            a, b, c, d = self.draw.textbbox((x * SS, y * SS), value, font=f, anchor=anchor)
            self.draw.rectangle((a - 5 * SS, b - 4 * SS, c + 5 * SS, d + 4 * SS), fill=box)
        self.draw.text((x * SS, y * SS), value, font=f, fill=fill, anchor=anchor)

    def picture(self, x, y, array, side, border=None):
        method = cv2.INTER_AREA if side * SS < array.shape[0] else cv2.INTER_CUBIC
        self.image.paste(Image.fromarray(cv2.resize(array, (side * SS, side * SS), interpolation=method)), (x * SS, y * SS))
        if border:
            self.draw.rectangle([v * SS for v in (x - 2, y - 2, x + side + 1, y + side + 1)], outline=border, width=3 * SS)

    def line(self, points, fill, width):
        self.draw.line([(x * SS, y * SS) for x, y in points], fill=fill, width=round(width * SS), joint="curve")

    def dot(self, x, y, radius, fill, outline=None):
        self.draw.ellipse([v * SS for v in (x - radius, y - radius, x + radius, y + radius)], fill=fill, outline=outline, width=SS)

    def block_arrow(self, x0, x1, y, double=False):
        h, w, tip = 11, 21, 18
        start = x0 + tip if double else x0
        shape = [(start, y - h), (x1 - tip, y - h), (x1 - tip, y - w), (x1, y), (x1 - tip, y + w), (x1 - tip, y + h), (start, y + h)]
        if double:
            shape += [(start, y + w), (x0, y), (start, y - w)]
        points = [(x * SS, y * SS) for x, y in shape]
        self.draw.polygon(points, fill=WHITE)
        self.draw.line(points + points[:2], fill=BLACK, width=2 * SS, joint="curve")

    def done(self):
        return self.image.resize((self.image.width // SS, self.image.height // SS), Image.Resampling.LANCZOS)


def overlay(image, mask, color, edge=WHITE, alpha=0.45):
    """Smooth mask overlay at 3x, so outlines stay clean when resized."""
    side = SIZE * 3
    result = cv2.resize(image, (side, side), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    soft = cv2.GaussianBlur(cv2.resize(mask.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    if color is not None:
        weight = np.clip((soft - 0.4) / 0.2, 0, 1)[..., None] * alpha
        result = result * (1 - weight) + np.array(color, np.float32) * weight
    result = result.round().clip(0, 255).astype(np.uint8).copy()
    contours, _ = cv2.findContours((soft > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(result, contours, -1, edge, 6, cv2.LINE_AA)


def save_gif(frames, durations, path):
    """One palette for the whole GIF, with the flat drawing colours reserved."""
    sample = Image.new("RGB", (frames[0].width, frames[0].height * min(len(frames), 12)))
    for row, index in enumerate(np.linspace(0, len(frames) - 1, min(len(frames), 12)).astype(int)):
        sample.paste(frames[index], (0, row * frames[0].height))
    learned = sample.quantize(colors=256 - len(FLAT), method=Image.Quantize.MEDIANCUT).getpalette()[:3 * (256 - len(FLAT))]
    palette = Image.new("P", (1, 1))
    palette.putpalette(learned + [v for color in FLAT for v in color])
    flat = np.array(FLAT, np.int32) @ (65536, 256, 1)
    indexed = []
    for frame in frames:
        # Dither the photographs only; panels, lines and text stay clean.
        smooth = np.array(frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG))
        exact = np.asarray(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        keep = np.isin(np.asarray(frame, np.int32) @ (65536, 256, 1), flat)
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        smooth[keep] = exact[keep]
        image = Image.fromarray(smooth, "P")
        image.putpalette(palette.getpalette())
        indexed.append(image)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations, loop=0, optimize=False)


def plot_axes(c, x0, y0, x1, y1):
    c.draw.rectangle([v * SS for v in (x0, y0, x1, y1)], fill=WHITE)
    for i in range(1, 4):
        c.line([(x0 + (x1 - x0) * i / 4, y0), (x0 + (x1 - x0) * i / 4, y1)], GRID, 1)
        c.line([(x0, y0 + (y1 - y0) * i / 4), (x1, y0 + (y1 - y0) * i / 4)], GRID, 1)
    c.draw.rectangle([v * SS for v in (x0, y0, x1, y1)], outline=BLACK, width=2 * SS)


def partial(points, progress):
    """Polyline from the first point up to a fractional index."""
    whole = int(progress)
    result = list(points[:whole + 1])
    if progress > whole:
        a, b = np.array(points[whole]), np.array(points[whole + 1])
        result.append(tuple(a + (b - a) * (progress - whole)))
    return result


def ease(k, n):
    return 0.5 - 0.5 * np.cos(np.pi * k / n)


def render_episode(source, source_mask, episode):
    images = episode["images"].round().clip(0, 255).astype(np.uint8)
    masks = (episode["masks"] > 127).astype(np.float32)
    states, count = episode["frame_states"], len(images)
    views = [overlay(images[t], masks[t], GREEN) for t in range(count)]
    static, binary = overlay(source, source_mask / 255.0, RED, alpha=0.25), np.repeat(source_mask[..., None], 3, 2)

    px0, py0, px1, py1 = 730, 62, 966, 238
    path = np.asarray(episode["trajectory"], np.float32)
    low, high = path.min(0), path.max(0)
    scale = min((px1 - px0 - 44) / max(high[0] - low[0], 1), (py1 - py0 - 44) / max(high[1] - low[1], 1))
    middle = (low + high) / 2
    path = [((px0 + px1) / 2 + (x - middle[0]) * scale, (py0 + py1) / 2 + (y - middle[1]) * scale) for x, y in path]
    qx0, qy0, qx1, qy1 = 754, 306, 966, 452
    quality = np.asarray(episode["quality_labels"], np.float32)
    floor = min(0.4, float(np.floor(quality.min() * 10) / 10))
    curve = [(qx0 + 10 + (qx1 - qx0 - 20) * t / (count - 1), qy1 - (qy1 - qy0 - 12) * (q - floor) / (1 - floor)) for t, q in enumerate(quality)]

    def draw(t, progress):
        c = Canvas(1000, 500)
        c.panel(8, 8, 188, 492, LILAC)
        c.text(98, 34, "Static Sample", 17)
        c.picture(26, 58, static, 144)
        c.text(98, 218, "Image", 16)
        c.picture(26, 246, binary, 144)
        c.text(98, 406, "Mask", 16)
        c.text(98, 446, "1 annotated", 14, GREY)
        c.text(98, 466, "pair", 14, GREY)
        c.panel(200, 8, 700, 492, SKY)
        c.text(450, 34, "Pseudo-Video Episode", 20)
        c.picture(218, 62, views[t], 314)
        rough = states[t] == "turbulent"
        c.text(616, 92, f"t{t + 1}", 34, BLACK, box=PINK if rough else None)
        c.text(616, 138, f"[{states[t].capitalize()}]", 17, box=PINK if rough else None)
        if t:
            dx, dy = np.round(episode["pair_dxdy"][t]) + 0.0
            c.text(616, 192, "Known motion", 15, GREY)
            c.text(616, 218, f"dx {dx:+.0f} px", 17)
            c.text(616, 242, f"dy {dy:+.0f} px", 17)
        else:
            c.text(616, 192, "First frame", 15, GREY)
        c.text(616, 300, "Mask moves", 15, RED)
        c.text(616, 322, "with image", 15, RED)
        step = 482 / count
        for i in range(count):
            side, x = int(step) - 8, 212 + round(i * step)
            if i <= t:
                c.picture(x, 398, views[i], side, border=RED if i == t else None)
            else:
                c.draw.rectangle([v * SS for v in (x, 398, x + side, 398 + side)], outline=GREY, width=SS)
            c.text(x + side / 2, 398 + side + 16, f"t{i + 1}", 13, BLACK if i <= t else GREY)
        c.panel(712, 8, 992, 492, CREAM)
        c.text(852, 34, "Camera Trajectory", 18)
        plot_axes(c, px0, py0, px1, py1)
        c.line(path, (252, 208, 200), 1.5)
        for x, y in path:
            c.dot(x, y, 3, (252, 208, 200))
        walked = partial(path, progress)
        if len(walked) > 1:
            c.line(walked, ORANGE, 3.5)
        for i in range(int(progress) + 1):
            c.dot(*path[i], 5, RED if states[i] == "turbulent" else PINK, BLACK)
        c.dot(*walked[-1], 8, RED, BLACK)
        c.text(852, 278, "Frame Quality", 18)
        plot_axes(c, qx0, qy0, qx1, qy1)
        c.text(qx0 - 6, qy0 + 12, "1.0", 12, anchor="rm")
        c.text(qx0 - 6, qy1 - 2, f"{floor:.1f}", 12, anchor="rm")
        drawn = partial(curve, progress)
        if len(drawn) > 1:
            c.line(drawn, BLUE, 3.5)
        for i in range(int(progress) + 1):
            c.dot(*curve[i], 4.5, BLUE)
        for i, (x, _) in enumerate(curve):
            c.text(x, qy1 + 14, str(i + 1), 12, BLACK if i <= t else GREY)
        c.text((qx0 + qx1) / 2, qy1 + 30, "frame", 12, GREY)
        return c.done()

    frames, durations = [draw(0, 0)], [900]
    for t in range(1, count):
        for k in range(1, 6):
            frames.append(draw(t - 1, t - 1 + min(ease(k, 6), 0.999)))
            durations.append(50)
        frames.append(draw(t, t))
        durations.append(650 if t < count - 1 else 2000)
    return frames, durations


def render_tracking(episode, probabilities):
    images = episode["images"].round().clip(0, 255).astype(np.uint8)
    masks = torch.from_numpy((episode["masks"] > 127).astype(np.float32))[:, None]
    delta = torch.from_numpy(np.asarray(episode["pair_dxdy"])).float()
    frames, durations, losses = [], [], []
    for t in range(1, len(images)):
        before = overlay(images[t - 1], (probabilities[t - 1, 0].numpy() > 0.5), PURPLE)
        target = overlay(images[t], masks[t, 0].numpy(), GREEN)
        dx, dy = delta[t].tolist()
        loss = float(soft_dice_loss(translate(probabilities[t - 1:t], delta[t:t + 1, 0], delta[t:t + 1, 1]), masks[t:t + 1]))
        losses.append(loss)

        def draw(amount, final):
            c = Canvas(1000, 410)
            c.panel(8, 8, 992, 402, LILAC)
            c.text(28, 34, "ME-Loss: the mask must follow the known motion", 19, anchor="lm")
            c.text(972, 34, f"t = {t + 1}", 19, RED, anchor="rm")
            moved = translate(probabilities[t - 1:t], delta[t:t + 1, 0] * amount, delta[t:t + 1, 1] * amount)[0, 0].numpy() > 0.5
            middle = overlay(images[t], moved, PURPLE)
            if final:
                contours, _ = cv2.findContours(cv2.resize(masks[t, 0].numpy(), (SIZE * 3, SIZE * 3)).round().astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                middle = cv2.drawContours(middle.copy(), contours, -1, GREEN, 7, cv2.LINE_AA)
            for x, view in ((34, before), (370, middle), (706, target)):
                c.picture(x, 62, view, 260)
            c.block_arrow(300, 364, 192)
            c.block_arrow(636, 700, 192, double=True)
            c.text(164, 344, f"Prediction at t{t}", 17)
            c.text(500, 344, f"Warped to t{t + 1}", 17)
            c.text(836, 344, f"Reference at t{t + 1}", 17)
            c.text(164, 372, "single frame in", 14, GREY)
            c.text(500, 372, f"dx {round(dx * amount):+d}  dy {round(dy * amount):+d} px", 15, BLUE)
            c.text(836, 372, f"tracking loss {loss:.3f}" if final else "from the generator", 15, RED if final else GREY)
            return c.done()

        frames.append(draw(0.0, False))
        durations.append(500)
        for k in range(1, 7):
            frames.append(draw(float(ease(k, 7)), False))
            durations.append(60)
        frames.append(draw(1.0, True))
        durations.append(1100)
    return frames, durations, losses


@torch.no_grad()
def predict(model, images, device):
    # Every frame is segmented independently: no memory, no flow, no neighbours.
    batch = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255)
    return torch.cat([model(frame[None].to(device)).cpu() for frame in batch])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--checkpoint", default="weights/reference_weight.pt")
    parser.add_argument("--output", default="assets")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=8)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")

    random.seed(args.seed)
    np.random.seed(args.seed)
    image = cv2.resize(np.array(Image.open(args.image).convert("RGB")), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(np.array(Image.open(args.mask).convert("L")), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    mask = ((mask > 127) * 255).astype(np.uint8)
    episode = TrackingDynI2VGenerator().generate_sequence(image, mask, num_frames=args.frames)
    model = build_segformer_b0(pretrained=False)
    load_checkpoint(model, args.checkpoint)
    model.to(args.device).eval()
    probabilities = predict(model, episode["images"], args.device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_gif(*render_episode(image, mask, episode), output / "episode.gif")
    frames, durations, losses = render_tracking(episode, probabilities)
    save_gif(frames, durations, output / "tracking.gif")
    print(json.dumps({
        "seed": args.seed, "states": episode["frame_states"],
        "dxdy": np.round(episode["pair_dxdy"], 1).tolist(),
        "quality": np.round(episode["quality_labels"], 2).tolist(), "tracking_loss": np.round(losses, 3).tolist(),
    }))


if __name__ == "__main__":
    main()
