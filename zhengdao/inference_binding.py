"""Resolve stable model selections and isolate experimental feedback."""
from pathlib import Path
from .model_registry import Registry, read_json
from .vision_registry import VisionRegistry
from .checkpoint import fingerprint, tree_snapshot


def selection(models, root, generation_registry=None, generation_override=None,
              vision_override=None, worker_factory=None):
    models, root = Path(models), Path(root)
    gen = Registry(generation_registry or root/'generation_registry.json', models/'sdxl')
    gen_state = gen.read()
    adapter = Path(generation_override).resolve() if generation_override else gen.checked(gen_state, gen_state['active'])
    vision = VisionRegistry(root/'vision_registry.json', models)
    state = vision.read()
    worker = None
    vision_mode = 'base_gguf'
    if vision_override:
        base, va = map(Path, vision_override)
        vision_mode = 'experimental_peft'
    elif state['active'] is not None:
        record = state['versions'][state['active']]
        meta = read_json(Path(record['adapter'])/'training.json')
        vision.base = Path(meta['base'])
        va = vision.checked(state, state['active'])
        base = vision.base
        vision_mode = 'approved_peft'
    if vision_mode != 'base_gguf':
        if worker_factory is None:
            from .adapter_chat import CandidateVision
            worker_factory = CandidateVision
        worker = worker_factory(base, va)
    experimental = bool(generation_override or vision_override)
    feedback = root/'experimental-models' if experimental else root
    identity = dict(generation='experimental' if generation_override else gen_state['active'],
                    vision='experimental' if vision_override else state['active'])
    return dict(adapter=adapter, adapter_mode='experimental' if generation_override else 'approved' if adapter else 'base',
                vision_worker=worker, vision_mode=vision_mode, data_dir=feedback, model_versions=identity)


def learning_record(job):
    """Read existing training artifacts; never infer completion from directory names."""
    job = Path(job)
    result = {'job': str(job.resolve()), 'identity': read_json(job/'job.json'), 'models': {}}
    from .learning_run import selected_models
    selected = selected_models(result['identity'].get('mode','joint'))
    strict = 'commands' in result['identity'] or 'mode' in result['identity'] or result['identity'].get('isolate_failures') is True
    published = {}
    if strict and (job/'published.json').is_file():
        receipt = read_json(job/'published.json')
        if receipt.get('job') != fingerprint(job/'job.json') or not isinstance(receipt.get('models'),dict) or not set(receipt['models'])<=set(selected):
            raise ValueError('候选发布记录与任务不匹配')
        published = receipt['models']
    for kind, weight, key in [('vision','adapter_model.safetensors','weights_sha256'),
                              ('generation','pytorch_lora_weights.safetensors','adapter_sha256')]:
        if kind not in selected:
            continue
        folder = job/kind
        if strict and kind in published and tree_snapshot(folder)!=published[kind]:
            raise ValueError('候选发布后发生变化：'+kind)
        if (strict and kind not in published) or not (folder/'training.json').is_file():
            result['models'][kind] = {'status':'not_published'}
            continue
        meta = read_json(folder/'training.json')
        if meta.get('status') != 'candidate_unverified' or meta.get('parameter_evidence',{}).get('changed') is not True or meta.get(key) != fingerprint(folder/weight):
            raise ValueError('Invalid training artifact: '+kind)
        result['models'][kind] = dict(status=meta['status'], weight=meta[key], parent=meta.get('parent_snapshot'),
                                      steps=meta.get('steps'), training_hash=fingerprint(folder/'training.json'))
    return result
