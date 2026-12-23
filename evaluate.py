from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from mepva.data import EvalDataset
from mepva.model import build_segformer_b0,load_checkpoint

def aggregate(stats,batch_size):
 out=[]
 for i in range(0,len(stats),batch_size):
  z=stats[i:i+batch_size]; inter=sum(a for a,_,_ in z); pred=sum(b for _,b,_ in z); gt=sum(c for _,_,c in z)
  out.append(((2*inter+1e-6)/(pred+gt+1e-6),(inter+1e-6)/(pred+gt-inter+1e-6),(inter+1e-6)/(gt+1e-6)))
 return {"dice":float(np.mean([x[0] for x in out])),"iou":float(np.mean([x[1] for x in out])),"recall":float(np.mean([x[2] for x in out])),"batches":len(out)}

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data-root",required=True); p.add_argument("--checkpoint",default="weights/reference_weight.pt"); p.add_argument("--device",default="cuda:0"); p.add_argument("--inference-batch-size",type=int,default=32); p.add_argument("--repo-metric-batch-size",type=int,default=32); p.add_argument("--threshold",type=float,default=.3); p.add_argument("--output",default=""); a=p.parse_args()
 ds=EvalDataset(a.data_root); dl=DataLoader(ds,batch_size=a.inference_batch_size,shuffle=False,num_workers=0); m=build_segformer_b0(pretrained=False).to(a.device); load_checkpoint(m,a.checkpoint); m.eval(); stats=[]
 with torch.no_grad():
  for x,y,_ in dl:
   x=x.to(a.device); y=y.to(a.device); q=(m(x)>a.threshold).float(); stats += list(zip((q*y).sum((1,2,3)).cpu().tolist(),q.sum((1,2,3)).cpu().tolist(),y.sum((1,2,3)).cpu().tolist()))
 r={"data_root":str(Path(a.data_root).resolve()),"checkpoint":str(Path(a.checkpoint).resolve()),"frames":len(ds),"image_size":224,"threshold":a.threshold,"frame_macro":aggregate(stats,1),"repo_batch_macro":{**aggregate(stats,a.repo_metric_batch_size),"batch_size":a.repo_metric_batch_size},"global_dataset":aggregate(stats,len(stats))}; print(json.dumps(r,indent=2))
 if a.output:
  op=Path(a.output); op.parent.mkdir(parents=True,exist_ok=True); op.write_text(json.dumps(r,indent=2))
if __name__=="__main__":main()
