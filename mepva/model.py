from __future__ import annotations
import torch


def build_segformer_b0(pretrained: bool = True) -> torch.nn.Module:
    """Exact experiment model: SMP SegFormer/MiT-B0 with probability output."""
    import segmentation_models_pytorch as smp
    return smp.Segformer(
        encoder_name="mit_b0", encoder_depth=5,
        encoder_weights="imagenet" if pretrained else None,
        decoder_segmentation_channels=256, in_channels=3, classes=1,
        activation="sigmoid", upsampling=4,
    )


def load_checkpoint(model, path: str, device: str = "cpu"):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    result = model.load_state_dict(state, strict=True)
    return result
