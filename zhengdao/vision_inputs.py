"""Strict Qwen3-VL image alignment and assistant-only supervision."""
import json
from PIL import Image, ImageOps
from .semantic_tasks import task_spec


def messages(row, include_answer=False):
    content = [{'type': 'text', 'text': row['question']}]
    for item in row['images']:
        with Image.open(item['path']) as im:
            photo = ImageOps.exif_transpose(im).convert('RGB')
            photo.thumbnail((768, 768), Image.Resampling.LANCZOS)
        content.extend([{'type': 'text', 'text': item['label']}, {'type': 'image', 'image': photo}])
    result = [{'role': 'system', 'content': task_spec(row['task']).system},
              {'role': 'user', 'content': content}]
    if include_answer:
        result.append({'role': 'assistant', 'content': json.dumps(row['answer'], ensure_ascii=False)})
    return result


def encode(processor, conversation, generation, max_tokens):
    import torch
    batch = processor.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                          return_tensors='pt', add_generation_prompt=generation)
    ids, mask = batch['input_ids'], batch['attention_mask']
    if ids.ndim != 2 or ids.shape[0] != 1 or mask.shape != ids.shape or not torch.all(mask == 1):
        raise ValueError('单样本聊天模板形状或注意力掩码异常。')
    if ids.shape[1] > max_tokens:
        raise ValueError('样本超过视觉上下文预算；不静默截断答案或图像。')
    if 'pixel_values' not in batch or 'image_grid_thw' not in batch:
        raise ValueError('处理器未提供多模态图像输入。')
    grid, pixels = batch['image_grid_thw'], batch['pixel_values']
    count = sum(item.get('type') == 'image' for message in conversation
                if isinstance(message['content'], list) for item in message['content'])
    if (count < 1 or grid.shape != (count, 3) or not torch.all(grid > 0)
            or pixels.ndim != 2 or pixels.shape[0] != int(grid.prod(dim=1).sum().item())
            or not torch.isfinite(pixels).all()):
        raise ValueError('图像数量、网格或像素张量不一致。')
    return batch


def assistant_batch(processor, row, max_tokens):
    import torch
    full = messages(row, True)
    prompt = encode(processor, full[:-1], True, max_tokens)
    batch = encode(processor, full, False, max_tokens)
    n = prompt['input_ids'].shape[1]
    ids = batch['input_ids']
    if n >= ids.shape[1] or not torch.equal(ids[:, :n], prompt['input_ids']):
        raise ValueError('聊天模板前缀不一致，拒绝错误监督。')
    for key in ('pixel_values', 'image_grid_thw'):
        if not torch.equal(prompt[key], batch[key]):
            raise ValueError('训练与提示图像张量不一致。')
    # Verify the actual supervised suffix, not just its length. Qwen's end-of-turn
    # special token remains supervised, but is excluded from the JSON round trip.
    decoded = processor.tokenizer.decode(ids[0, n:].tolist(), skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
    try:
        answer = json.loads(decoded)
    except (ValueError, TypeError) as exc:
        raise ValueError('助手监督无法还原为完整JSON。') from exc
    if answer != row['answer']:
        raise ValueError('助手监督与原始答案不一致。')
    labels = ids.clone()
    labels[:, :n] = -100
    if not (labels[:, 1:] != -100).any():
        raise ValueError('没有助手监督 token。')
    batch['labels'] = labels
    return batch
