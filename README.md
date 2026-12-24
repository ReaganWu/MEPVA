<div align="center">

# MEPVA

### Motion-Equivariant Pseudo-Video Augmentation: Video-Style Generalization from a Single Static Polyp Dataset

Zhuoyu Wu, Wenhui Ou, Qinchen Wu, Mingze Sun, Pei-Sze Tan, Wenqi Fang, Raphaël C.-W. Phan

[![arXiv](https://img.shields.io/badge/arXiv-2612.39286-b31b1b.svg)](https://arxiv.org/abs/2612.39286)

**BMVC 2026** · [arXiv](https://arxiv.org/abs/2612.39286) · [Paper (PDF)](https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01413.pdf) · [Paper page](https://bmvc2026.bmva.org/proceedings/papers/paper_01413/) · [Quick start](#quick-start) · [Results](#results) · [Citation](#citation)

<img src="assets/episode.gif" width="900" alt="One static polyp image and mask become an eight-frame pseudo-video, with the camera trajectory and frame quality drawn alongside">

<sub>One annotated image becomes an 8-frame pseudo-video. The mask moves with the image, and the camera motion is known exactly.</sub>

</div>

## In short

Polyp segmentation models learn from still images but run on video, where the camera moves, frames blur and quality drifts. MEPVA closes part of that gap **without any video labels**: it turns each image–mask pair into a short pseudo-video whose motion is known exactly, and trains on it.

- **Train on motion.** Every episode has a camera path, motion-dependent blur and a mask for every frame.
- **Supervise with known displacement.** The generator knows how far each frame moved, so no optical flow has to be estimated.
- **Deploy as before.** At test time it is an ordinary single-frame segmenter: no extra parameters, memory, flow or multi-frame input.

Trained only on Kvasir-SEG, MEPVA raises Dice on degraded images from **0.652** (AugMix) to **0.725** (SegFormer-B0, three seeds).

## How it works

<div align="center">
<img src="assets/fig2_overview.png" width="820" alt="Overview of MEPVA: trajectory sampling, degradation operators, pseudo-video training and the motion-equivariant loss">

<sub>Figure 2 of the paper. The generator and the tracking loss are used only for training.</sub>
</div>

### 1. Render a pseudo-video from one image

A camera path is sampled from four motion states. Geometric changes (zoom, translation, lens distortion) move the image and the mask together; blur, defocus, lighting, haze, highlights and JPEG artefacts change only the image. Faster motion gives stronger motion blur.

| State | Step size (σ, px) | What it imitates |
|---|:---:|---|
| Stable | 1.5–2.3 | Small motion, mostly clear frames |
| Transit | 8.0–11.5 | Moderate camera movement |
| Turbulent | 24–34 | Abrupt motion with strong blur |
| Recovery | 2.8–4.2 | Return to a steady view |

<details>
<summary><b>Figure 1 of the paper: all eight frames of one episode</b></summary>
<div align="center">
<img src="assets/fig1_teaser.png" width="900" alt="A static sample, its eight pseudo-video frames, the trajectory and the blur level">
</div>
</details>

### 2. Use the known motion as supervision

<div align="center">
<img src="assets/tracking.gif" width="900" alt="The prediction at the previous frame is shifted by the known displacement and compared with the reference mask of the current frame">
</div>

The prediction for frame *t−1* is warped by the known displacement Δ and compared with the generated mask of frame *t*. No optical flow is estimated. This tracking term is added to the usual per-frame segmentation loss, with λ = 0.35:

```math
\mathcal{L} = \mathcal{L}_{\text{seg}} + \lambda\,\mathcal{L}_{\text{track}}, \qquad \mathcal{L}_{\text{track}} = 1 - \text{Dice}\big(\mathcal{W}(\hat m_{t-1}; \Delta_t),\, m_t\big)
```

### 3. Deploy a normal single-frame model

At test time the generator and the tracking loss are gone. The architecture, parameter count and per-image latency do not change. Training takes 1.35× as long per epoch as basic augmentation.

## Results

Trained on Kvasir-SEG only and tested on the other datasets without adaptation. All values are Dice.

<div align="center">
<img src="assets/fig3_profiles.png" width="900" alt="Augmented samples from MixUp, CutMix, CopyPaste and MEPVA, and a scatter plot of image-domain Dice against out-of-domain Dice">

<sub>Figure 3 of the paper. Left: what each augmentation produces. Right: image-domain Dice against the mean of PolypGen (PG) and ETIS; percentages are the share of training images used.</sub>
</div>

**SegFormer-B0, mean ± standard deviation over three seeds** (Table 2)

| Augmentation | Clean | Blur | PolypGen | ETIS | Avg8 |
|---|:---:|:---:|:---:|:---:|:---:|
| Basic | 0.839 ± 0.008 | 0.630 ± 0.019 | 0.568 ± 0.018 | 0.684 ± 0.027 | 0.707 ± 0.010 |
| AugMix | 0.822 ± 0.006 | 0.652 ± 0.010 | 0.568 ± 0.013 | 0.681 ± 0.022 | 0.709 ± 0.004 |
| CopyPaste | 0.800 ± 0.014 | 0.608 ± 0.012 | **0.577 ± 0.026** | 0.648 ± 0.042 | 0.681 ± 0.006 |
| **MEPVA** | **0.851 ± 0.005** | **0.725 ± 0.007** | 0.552 ± 0.014 | **0.696 ± 0.020** | **0.747 ± 0.003** |

*Clean* and *Blur* average Kvasir-SEG, CVC-ClinicDB and CVC-ColonDB, without and with synthetic degradation. *Avg8* is the mean of those six sets, PolypGen and ETIS.

**Where it helps, and where it does not.** MEPVA is strongest on blurred images and on ETIS. On PolypGen, CopyPaste remains better: that shift is more about appearance and context than about camera motion.

### The gain is not tied to one backbone

<div align="center">
<img src="assets/fig4_backbones.png" width="900" alt="Radar charts of Dice on eight test sets for CFFormer, CMUNeXt-L, UNet and SegFormer-B0">
</div>

| Backbone | Blur: best static → MEPVA | ETIS: best static → MEPVA |
|---|:---:|:---:|
| CFFormer | 0.614 → **0.713** | 0.685 → **0.734** |
| CMUNeXt-L | 0.477 → **0.565** | 0.393 → **0.406** |
| UNet | 0.478 → **0.571** | 0.452 → **0.477** |
| SegFormer-B0 | 0.653 → **0.720** | 0.643 → **0.718** |

<sub>One seed. "Best static" is the best static augmentation for that backbone and column (Tables 1 and 3).</sub>

### It holds up with few labels

<div align="center">
<img src="assets/fig5_data_efficiency.png" width="900" alt="Dice against the share of training data for MEPVA, MixUp and CopyPaste">
</div>

With 12.5% of the training images, MEPVA reaches an Avg8 of 0.705, above MixUp (0.682) and CopyPaste (0.645) trained on all of them (one seed, Table 4).

<details>
<summary><b>Ablation</b> (one seed, Table 5)</summary>

| Setting | Clean | Blur | PolypGen | ETIS | Avg8 |
|---|:---:|:---:|:---:|:---:|:---:|
| 4 frames instead of 8 | 0.841 | 0.732 | 0.535 | 0.689 | 0.743 |
| No tracking loss | 0.848 | 0.725 | 0.564 | 0.680 | 0.745 |
| Learned motion instead of known motion | 0.849 | 0.709 | 0.542 | 0.668 | 0.736 |
| **MEPVA** (8 frames, λ = 0.35) | 0.847 | 0.720 | 0.560 | **0.718** | **0.747** |

Most of the robustness comes from the pseudo-video itself. The known-motion loss mainly helps ETIS.

</details>

<details>
<summary><b>Which Dice is this?</b> Averaging changes the number</summary>

The released weight on ETIS (196 images, threshold 0.3) gives:

| Averaging | Dice | IoU | Recall |
|---|:---:|:---:|:---:|
| Original project evaluator, batch of 16 (used in the tables above) | 0.718 | 0.604 | 0.792 |
| `evaluate.py`, per batch of 16 | 0.715 | 0.580 | 0.801 |
| `evaluate.py`, per image | 0.648 | 0.562 | 0.719 |
| `evaluate.py`, per batch of 32 | 0.742 | 0.603 | 0.805 |
| `evaluate.py`, whole dataset | 0.805 | 0.674 | 0.876 |

When comparing with these results, use the same averaging, batch size and threshold. The degraded sets are generated with random blur, so repeated evaluations differ slightly. Full records are in [`results/`](results) and [`reproduction_manifest.json`](reproduction_manifest.json).

</details>

## Quick start

```bash
git clone https://github.com/ReaganWu/MEPVA.git
cd MEPVA
pip install -r requirements.txt
```

**Make the animations from your own image.** Runs on a CPU.

```bash
python demo.py --image polyp.jpg --mask polyp_mask.jpg --output my_demo
```

**Segment one image**

```python
import cv2, torch
from mepva.model import build_segformer_b0, load_checkpoint

model = build_segformer_b0(pretrained=False)
load_checkpoint(model, "weights/reference_weight.pt")
model.eval()

image = cv2.cvtColor(cv2.imread("polyp.jpg"), cv2.COLOR_BGR2RGB)
x = torch.from_numpy(cv2.resize(image, (224, 224))).permute(2, 0, 1)[None].float() / 255
with torch.no_grad():
    mask = model(x)[0, 0] > 0.3
```

**Train.** Expects `images/` and `masks/` inside the dataset folder.

```bash
python train.py --data-root /path/to/Kvasir-SEG --output runs/mepva_seed42
```

**Evaluate**

```bash
python evaluate.py --data-root /path/to/ETIS-LaribPolypDB --repo-metric-batch-size 16
```

<details>
<summary><b>Training settings</b></summary>

| | |
|---|---|
| Model | SegFormer-B0, 3.71 M parameters, ImageNet encoder |
| Input | 224 × 224 |
| Data | Kvasir-SEG, 800 training / 200 validation images |
| Batch | 4 episodes × 8 frames |
| Optimiser | AdamW, learning rate 1e-4, weight decay 5e-7 |
| Schedule | 200 epochs of 50 batches, 20 warm-up epochs, then cosine |
| Tracking weight | 0.35 |

</details>

<details>
<summary><b>Repository layout</b></summary>

```text
demo.py       image + mask -> the animations on this page
train.py      training
evaluate.py   evaluation with three ways of averaging Dice
mepva/        pseudo-video generator, losses, data loading, model
weights/      released weight (seed 42)
runs/         a full retraining with this code, with logs
results/      recorded evaluation results
tests/        shape, loss and checkpoint tests
```

</details>

## Data

Datasets are not included; please download them from their owners and follow their terms: Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB and PolypGen.

The two animations use a Kvasir-SEG training image that also appears in Figure 3 of the paper. The random seed was picked to show all four motion states clearly, without the small random mask cut-outs that some training episodes contain. They illustrate the method; they are not a performance example.

## Citation

```bibtex
@inproceedings{wu2026mepva,
  title     = {Motion-Equivariant Pseudo-Video Augmentation: Video-Style Generalization from a Single Static Polyp Dataset},
  author    = {Wu, Zhuoyu and Ou, Wenhui and Wu, Qinchen and Sun, Mingze and Tan, Pei-Sze and Fang, Wenqi and Phan, Rapha{\"e}l C.-W.},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026},
  doi       = {10.5244/C.40.334},
  url       = {https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01413.pdf},
  eprint    = {2612.39286},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

Code is released under the [MIT License](LICENSE). This is research software and is not intended for clinical use.
