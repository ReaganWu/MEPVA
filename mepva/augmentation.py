from __future__ import annotations
from typing import Any, List, Tuple
import random
import cv2
import numpy as np
import torch
from .tracking import TrackingDynI2VGenerator


def _image(x: Any, size: int) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x=x.detach().cpu()
        if x.ndim==3 and x.shape[0] in (1,3): x=x.permute(1,2,0)
        x=x.numpy()
    x=np.asarray(x)
    if x.ndim==2: x=np.repeat(x[...,None],3,-1)
    if x.dtype!=np.uint8:
        if x.max()<=1: x=x*255
        x=np.clip(x,0,255).round().astype(np.uint8)
    return cv2.resize(x,(size,size),interpolation=cv2.INTER_LINEAR) if x.shape[:2]!=(size,size) else x


def _mask(x: Any, size: int) -> np.ndarray:
    if isinstance(x,torch.Tensor): x=x.detach().cpu().numpy()
    x=np.asarray(x).squeeze()
    if x.dtype!=np.uint8:
        if x.max()<=1: x=x*255
        x=np.clip(x,0,255).round().astype(np.uint8)
    if x.shape!=(size,size): x=cv2.resize(x,(size,size),interpolation=cv2.INTER_NEAREST)
    return x


def _unpack(sample: Any) -> Tuple[Any,Any]:
    if isinstance(sample,dict): return sample.get("clean",sample.get("image")),sample["mask"]
    return (sample[1],sample[2]) if len(sample)>=3 else (sample[0],sample[1])


class MEPVAA9Collate:
    """Reference MEPVA/A9: four source images -> four independent 8-frame episodes."""
    def __init__(self, episodes: int=4, frames: int=8, image_size: int=224):
        self.episodes=int(episodes); self.frames=int(frames); self.image_size=int(image_size)
        self.generator=TrackingDynI2VGenerator(mode="polypgen_calibrated")

    def __call__(self,batch: List[Any]):
        if len(batch)<self.episodes:
            raise ValueError(f"MEPVA A9 requires at least {self.episodes} source samples, got {len(batch)}")
        seqs=[]
        for sample in batch[:self.episodes]:
            image,mask=_unpack(sample)
            im=_image(image,self.image_size); ma=_mask(mask,self.image_size)
            seqs.append(self.generator.generate_sequence(im,ma,num_frames=self.frames))
        b,t=self.episodes,self.frames; s=self.image_size
        images=torch.empty((b,t,3,s,s)); masks=torch.empty((b,t,1,s,s)); delta=torch.empty((b,t,2)); valid=torch.ones((b,t),dtype=torch.bool); pair=torch.empty((b,t),dtype=torch.bool)
        for i,q in enumerate(seqs):
            images[i]=torch.from_numpy(q["images"].copy()).permute(0,3,1,2).float()/255
            masks[i]=torch.from_numpy(q["masks"].copy()).unsqueeze(1).float()/255
            delta[i]=torch.from_numpy(q["pair_dxdy"].copy()).float(); pair[i]=torch.from_numpy(q["pair_valid"].copy()).bool()
        return {"images":images,"masks":masks,"pair_dxdy":delta,"pair_valid":pair,"valid_mask":valid,"mode":"polypgen_calibrated_a9_mask_tracking"}
