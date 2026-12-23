"""Synthetic model only; exercise real SAM worker and IPC without weights."""
import sys
import time
import numpy as np
from zhengdao import sam_worker

class Fixture:
    def __init__(self,root,device):
        if root.endswith('oom') and device=='cuda':
            raise RuntimeError('out of memory: synthetic CUDA failure')
        if root.endswith('sleep'):
            time.sleep(30)
        self.root=root
    def set_image(self,rgb): self.rgb=rgb
    def predict(self,point_coords,point_labels,box,multimask_output):
        mask=self.rgb[:,:,0]>200
        if self.root.endswith('reject'):
            mask[:]=True
        return np.stack([mask,np.ones_like(mask)]),np.array([.7,.99]),None
    def reset_predictor(self): self.rgb=None

if __name__=='__main__':
    sam_worker.TransformersSAM2=Fixture
    sys.exit(sam_worker.main(sys.argv[1]))
