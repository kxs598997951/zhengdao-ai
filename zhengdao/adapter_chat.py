"""Local PEFT inference bridge for candidate evaluation, not automatic activation."""
import base64
import io
from pathlib import Path
from PIL import Image


def conversation(payload):
    result = []
    for message in payload['messages']:
        content = message['content']
        if isinstance(content, str):
            result.append(dict(role=message['role'], content=content))
            continue
        parts = []
        for part in content:
            if part['type'] == 'text':
                parts.append(dict(type='text', text=part['text']))
            elif part['type'] == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/jpeg;base64,'):
                    raise ValueError('仅支持本地图像数据')
                with Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1], validate=True))) as im:
                    parts.append(dict(type='image', image=im.convert('RGB')))
            else:
                raise ValueError('不支持的视觉输入')
        result.append(dict(role=message['role'], content=parts))
    return result


class CandidateVision:
    semantic_grounding = True
    def __init__(self, base, adapter):
        from .vision_validation import base_snapshot, verify_candidate, adapter_snapshot
        self.base, self.adapter = Path(base), Path(adapter)
        self.base_files = base_snapshot(self.base)
        verify_candidate(self.adapter, self.base_files)
        self.adapter_files = adapter_snapshot(self.adapter)

    def chat(self, payload, context=8192):
        from .vision_validation import base_snapshot, adapter_snapshot
        from .adaptive_training import run_adaptive, vision_footprint
        from .vision_learning import runtime, encode
        import torch
        def check():
            if self.base_files != base_snapshot(self.base) or self.adapter_files != adapter_snapshot(self.adapter):
                raise ValueError('候选模型权重已变化')
        check()
        messages = conversation(payload)
        limit = int(payload.get('max_tokens', 640))
        if not 1 <= limit < context:
            raise ValueError('无效生成预算')
        def attempt(plan):
            model, processor, device = runtime(self.base, self.adapter, plan=plan)
            model.eval()
            with torch.inference_mode():
                batch = encode(processor, messages, True, context-limit).to(device)
                n = batch['input_ids'].shape[1]
                ids = model.generate(**batch, do_sample=False, max_new_tokens=limit)
                return processor.batch_decode(ids[:, n:], skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
        reply = run_adaptive(vision_footprint(self.base), attempt)
        check()
        return reply
