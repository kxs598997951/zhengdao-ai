"""Preserve natural language; only visual inference may propose an operation."""

OPERATIONS = frozenset(('lama', 'fill', 'outpaint', 'clone'))


def validate_instruction(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
        raise ValueError('请输入 1–1000 字的修图指令。')
    return text.strip()


def interpret(text):
    """Text-only validation, not a semantic classifier or authorization."""
    return dict(mode=None, prompt=validate_instruction(text), protect=None,
                requires_review=True, source='unresolved')


def resolve_intent(text, frame, planner):
    """Pass the actual image and complete instruction, without a forced mode."""
    result = interpret(text)
    if frame is None or not callable(planner):
        raise ValueError('需要原图和视觉模型才能理解编辑意图。')
    inferred = planner(frame, result['prompt'])
    if not isinstance(inferred, dict):
        raise ValueError('视觉模型未返回有效编辑建议。')
    mode = inferred.get('model_mode')
    mode = mode if isinstance(mode, str) and mode in OPERATIONS else None
    description = inferred.get('description')
    prompt = inferred.get('generation_prompt')
    result.update(mode=mode, model_mode=mode,
                  description=description if isinstance(description, str) else '',
                  generation_prompt=prompt if mode in ('fill', 'outpaint') and isinstance(prompt, str) else '',
                  source='vision' if mode else 'unresolved')
    return result
