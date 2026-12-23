"""Synthetic generation only, real worker IPC and resource-failure reporting."""
import sys
import numpy as np
from zhengdao.xl import XL
from zhengdao.xl_retry import StageError
from zhengdao import xl_worker


def sample(self,rgb,mask,prompt,negative,seed,mode='full',offload_dir=None):
    if mode=='full':
        raise StageError('synthetic CUDA resource failure',resource=True)
    self.policies=['fixture:'+mode]
    return np.full_like(rgb,80 if prompt=='natural texture' else 70)


if __name__=='__main__':
    XL._generate_local=sample
    sys.exit(xl_worker.main(sys.argv[1]))
