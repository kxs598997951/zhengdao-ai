"""Explicit local SAM2 checkpoint, loaded only for the duration of segmentation."""
from pathlib import Path


class LocalSAM2:
    def __init__(self, checkpoint, config, device='cpu'):
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        if not self.checkpoint.is_file() or not config or device not in ('cpu', 'cuda', 'mps'):
            raise ValueError('无效的 SAM2 本地配置')
        self.config, self.device = config, device
        self.predictor = None

    def set_image(self, rgb):
        self.reset_predictor()
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            model = build_sam2(self.config, str(self.checkpoint), device=self.device,
                               mode='eval', apply_postprocessing=True)
            self.predictor = SAM2ImagePredictor(model)
            self.predictor.set_image(rgb)
        except BaseException:
            self.reset_predictor()
            raise

    def predict(self, **kwargs):
        if self.predictor is None:
            raise RuntimeError('SAM2 尚未加载')
        return self.predictor.predict(**kwargs)

    def reset_predictor(self):
        predictor, self.predictor = self.predictor, None
        if predictor is not None:
            try:
                predictor.reset_predictor()
            finally:
                del predictor
                from .hardware import release
                release()
