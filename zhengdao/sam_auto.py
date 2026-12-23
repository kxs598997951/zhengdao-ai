"""Default isolated segmentation with resource-based GPU/CPU dispatch."""
from pathlib import Path
import numpy as np


def device_candidates(resources):
    if resources.free_ram < 4.5:
        raise ValueError('SAM2 可用内存不足 4.5 GiB，请释放资源后重试')
    if resources.device=='cuda' and (resources.free_vram or 0)>=2.5:
        return ('cuda','cpu')
    if resources.device=='mps' and resources.free_ram>=6:
        return ('mps','cpu')
    return ('cpu',)


class AutoSAM2:
    def __init__(self, models):
        self.root=Path(models)/'sam2.1-tiny'

    def refine_mask(self, rgb, proposal):
        from .sam_assets import verified
        from .hardware import probe_isolated
        from .isolated import run_stage
        from .xl_retry import StageError
        from .cancellation import check
        if not verified(self.root):
            raise ValueError('SAM2 模型缺失或校验不通过，请使用启动器补齐模型；未修改原图。')
        errors=[]
        for attempt,device in enumerate(device_candidates(probe_isolated())):
            check()
            if attempt and device not in device_candidates(probe_isolated()):
                raise StageError('SAM2 降级前资源不足',resource=True)
            print('SAM2 分割独立进程：'+device,flush=True)
            try:
                _,mask=run_stage('zhengdao.sam_worker',{'model':str(self.root.resolve()),'device':device},
                                 {'rgb':rgb,'mask':proposal},timeout=900)
            except StageError as exc:
                if exc.code=='mask_rejected':
                    from .sam_segmentation import SegmentationRejected
                    raise SegmentationRejected(str(exc)) from exc
                if not exc.resource:
                    raise
                errors.append(str(exc));continue
            if mask is None or mask.dtype!=np.bool_ or mask.shape!=proposal.shape or not mask.any() or mask.all():
                raise ValueError('SAM2 子进程返回无效选区')
            return mask
        raise StageError('SAM2 所有资源策略失败：'+'；'.join(errors),resource=True)
