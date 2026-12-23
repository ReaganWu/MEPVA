import random
import numpy as np
import torch
from mepva.augmentation import MEPVAA9Collate
from mepva.model import build_segformer_b0,load_checkpoint
from mepva.losses import dice_loss, soft_dice_loss

def batch():
 out=[]
 for i in range(16):
  im=np.full((224,224,3),20+i*5,np.uint8); ma=np.zeros((224,224),np.uint8); ma[70:150,80:160]=255; out.append((im,im,torch.from_numpy(ma[...,None].astype(np.float32))))
 return out

def test_a9_shapes_and_first_pair_invalid():
 random.seed(42);np.random.seed(42);torch.manual_seed(42); q=MEPVAA9Collate()(batch()[:4]); assert q["images"].shape==(4,8,3,224,224); assert q["masks"].shape==(4,8,1,224,224); assert not q["pair_valid"][:,0].any(); assert q["pair_valid"][:,1:].all()

def test_tracking_loss_is_per_sample_mean():
 inputs=torch.tensor([[[[1.,1.]]],[[[1.,1.]]]])
 targets=torch.tensor([[[[1.,1.]]],[[[0.,0.]]]])
 assert not torch.isclose(dice_loss(inputs,targets),soft_dice_loss(inputs,targets))
 assert torch.isclose(soft_dice_loss(inputs,targets),torch.tensor(1/3))

def test_reference_checkpoint_strict_load():
 m=build_segformer_b0(pretrained=False); load_checkpoint(m,"weights/reference_weight.pt"); y=m(torch.zeros(1,3,224,224)); assert y.shape==(1,1,224,224); assert float(y.min())>=0 and float(y.max())<=1
