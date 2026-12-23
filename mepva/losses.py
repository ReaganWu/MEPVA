import torch
import torch.nn.functional as F

def dice_loss(inputs,targets,smooth=1.0):
    inputs=inputs.reshape(-1); targets=targets.reshape(-1); inter=(inputs*targets).sum()
    return 1-(2*inter+smooth)/(inputs.sum()+targets.sum()+smooth)

def soft_dice_loss(inputs, targets, smooth=1.0):
    inputs = inputs.reshape(inputs.shape[0], -1)
    targets = targets.reshape(targets.shape[0], -1)
    intersection = (inputs * targets).sum(dim=1)
    dice = (2 * intersection + smooth) / (inputs.sum(dim=1) + targets.sum(dim=1) + smooth)
    return 1 - dice.mean()

def translate(mask,dx,dy):
    b,_,h,w=mask.shape; yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=mask.device,dtype=mask.dtype),torch.linspace(-1,1,w,device=mask.device,dtype=mask.dtype),indexing="ij"); grid=torch.stack([xx,yy],-1)[None].repeat(b,1,1,1); grid[...,0]-=2*dx[:,None,None]/max(w-1,1); grid[...,1]-=2*dy[:,None,None]/max(h-1,1); return F.grid_sample(mask,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
