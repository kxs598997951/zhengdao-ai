"""Disposable SAM2.1 process: no model tensors retained by the desktop."""
import json
import sys
from pathlib import Path
import numpy as np
from .sam_segmentation import bounded_refine, SegmentationRejected


class TransformersSAM2:
    def __init__(self, root, device):
        import torch
        from transformers import Sam2Model, Sam2Processor
        self.torch, self.device = torch, device
        self.model = Sam2Model.from_pretrained(str(root), local_files_only=True, use_safetensors=True).to(device).eval()
        self.processor = Sam2Processor.from_pretrained(str(root), local_files_only=True)
        self.rgb = None

    def set_image(self, rgb):
        self.rgb = rgb

    def predict(self, point_coords, point_labels, box, multimask_output):
        inputs = self.processor(images=self.rgb, input_points=[[point_coords.tolist()]],
                                input_labels=[[point_labels.tolist()]], return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=multimask_output)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs['original_sizes'].cpu())[0][0]
        scores = outputs.iou_scores[0,0].detach().float().cpu().numpy()
        return masks.bool().numpy(), scores, None

    def reset_predictor(self):
        self.rgb = None


def main(root):
    from .xl_retry import resource_failure
    root=Path(root)
    try:
        request=json.loads((root/'request.json').read_text(encoding='utf-8'))
        model=TransformersSAM2(request['model'],request['device'])
        rgb=np.load(root/'rgb.npy',allow_pickle=False,mmap_mode='r')
        mask=np.load(root/'mask.npy',allow_pickle=False,mmap_mode='r')
        result=bounded_refine(rgb,mask,model)
        np.save(root/'result.npy',result,allow_pickle=False)
        report={'ok':True,'device':request['device']}
    except Exception as exc:
        report={'ok':False,'error':str(exc),'resource':resource_failure(exc),
                'code':'mask_rejected' if isinstance(exc,SegmentationRejected) else 'runtime_failure'}
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8')
    return 0 if report['ok'] else 1


if __name__=='__main__':
    sys.exit(main(sys.argv[1]))
