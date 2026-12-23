"""Sequential local training entry point; preserve corpus resolution and model identity."""
import json
import os
import tempfile
from .checkpoint import tree_snapshot, fingerprint
import subprocess
import sys
from pathlib import Path
from .learning_corpus import files
from .model_registry import atomic_json


def selected_models(mode):
    modes = {'joint': ('vision', 'generation'), 'vision': ('vision',), 'generation': ('generation',)}
    if mode not in modes:
        raise ValueError('未知训练模式')
    return modes[mode]


def commands(corpus, models, vision_base, output, epochs=1, nf4=False, vision_parent=None, generation_parent=None, accumulation=4, resume=False, mode='joint'):
    selected = selected_models(mode)
    corpus, models, output = map(lambda p: Path(p).resolve(), (corpus, models, output))
    vision_base = Path(vision_base).resolve() if vision_base else None
    if (output.exists() and not resume) or corpus in output.parents or output in corpus.parents:
        raise ValueError('训练输出必须是独立的新目录')
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError('训练轮次无效')
    meta = json.loads((corpus/'manifest.json').read_text(encoding='utf-8'))
    if meta['files'] != files(corpus):
        raise ValueError('训练快照文件发生变化')
    side = meta['settings']['side']
    if 'generation' in selected and side not in (512, 768):
        raise ValueError('当前生成训练器不支持该分辨率，不自动降低')
    if 'vision' in selected and (vision_base is None or not (vision_base/'config.json').is_file() or not list(vision_base.glob('*.safetensors'))):
        raise ValueError('缺少可训练视觉原始权重，GGUF不可用于此训练')
    if 'generation' in selected and not list((models/'sdxl'/'unet').glob('*.fp16.safetensors')):
        raise ValueError('缺少生成模型权重')
    if ('vision' in selected and not (corpus/'vision'/'dataset.jsonl').is_file()) or ('generation' in selected and not all(list((corpus/'generation'/s).glob('*/edit.json')) for s in ('train','holdout'))):
        raise ValueError('缺少视觉或生成训练/留出数据')
    v = [sys.executable,'-m','zhengdao.vision_learning','--base',str(vision_base),'--manifest',str(corpus/'vision'/'dataset.jsonl'),'--output',str(output/'vision'),'--epochs',str(epochs)]
    g = [sys.executable,'-m','zhengdao.train','--models',str(models),'--corpus',str(corpus/'generation'),'--output',str(output/'generation'),'--epochs',str(epochs),'--side',str(side)]
    if type(accumulation) is not int or not 1<=accumulation<=64: raise ValueError('梯度累积参数错误')
    for cmd in (v,g): cmd.extend(['--accumulation',str(accumulation)])
    if nf4: v.append('--nf4')
    if vision_parent: v.extend(['--parent',str(Path(vision_parent).resolve())])
    if generation_parent: g.extend(['--parent',str(Path(generation_parent).resolve())])
    return tuple({'vision':v,'generation':g}[name] for name in selected)


def run(corpus, models, vision_base, output, *, runner=subprocess.run, resume=False, **options):
    selected = selected_models(options.get('mode','joint'))
    cmds = commands(corpus,models,vision_base,output,resume=resume,**options)
    output=Path(output).resolve()
    bases = {'vision':vision_base,'generation':Path(models)/'sdxl'}
    identity=dict(commands=list(cmds),corpus=fingerprint(Path(corpus)/'manifest.json'),
                  **{k:tree_snapshot(bases[k]) for k in selected},
                  parents={k+'_parent':tree_snapshot(options[k+'_parent']) for k in selected if options.get(k+'_parent')})
    if selected != ('vision','generation'):
        identity['mode'] = options['mode']
    journal=output/'job.json'
    # Old callers and existing journals keep their fail-fast contract.
    isolated = options.get('mode') == 'joint' and (not resume or json.loads(journal.read_text(encoding='utf-8')).get('isolate_failures') is True)
    if isolated:
        identity['isolate_failures'] = True
    if resume:
        if json.loads(journal.read_text(encoding='utf-8'))!=identity:
            raise ValueError('恢复任务配置或权重已变化')
    else:
        output.mkdir(parents=True,exist_ok=False)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as f:
            tmp=Path(f.name)
            json.dump(identity,f,ensure_ascii=False); f.flush(); os.fsync(f.fileno())
        try:
            os.replace(tmp,journal)
        finally:
            tmp.unlink(missing_ok=True)
    def verify_inputs():
        commands(corpus,models,vision_base,output,resume=True,**options)
        if (fingerprint(Path(corpus)/'manifest.json')!=identity['corpus']
                or any(tree_snapshot(bases[k])!=identity[k] for k in selected)
                or any(tree_snapshot(options[k])!=h for k,h in identity['parents'].items())):
            raise ValueError('训练期间任务输入已变化')
    def verify_candidate(name):
        folder=output/name
        meta=json.loads((folder/'training.json').read_text(encoding='utf-8'))
        weight=folder/('adapter_model.safetensors' if name=='vision' else 'pytorch_lora_weights.safetensors')
        expected=meta.get('weights_sha256' if name=='vision' else 'adapter_sha256')
        if meta.get('status')!='candidate_unverified' or meta.get('parameter_evidence',{}).get('changed') is not True or not expected or fingerprint(weight)!=expected:
            raise ValueError('训练器未发布有效候选记录：'+name)
    receipt = output/'published.json'
    if receipt.exists():
        record = json.loads(receipt.read_text(encoding='utf-8'))
        if record.get('job') != fingerprint(journal) or not isinstance(record.get('models'), dict):
            raise ValueError('候选发布记录与任务不匹配')
        published = record['models']
        if not set(published)<=set(selected) or (not isolated and set(published) not in tuple(set(selected[:i]) for i in range(len(selected)+1))):
            raise ValueError('候选发布顺序无效')
    else:
        published = {}
    for name in selected:
        folder = output/name
        if name in published:
            verify_candidate(name)
            if tree_snapshot(folder) != published[name]:
                raise ValueError('恢复时候选权重或配置发生变化：'+name)
        elif folder.exists():
            raise ValueError('已有候选缺少发布记录，禁止自动继承：'+name)
    failed = {}
    states = {name: {'status':'candidate_unverified' if name in published else 'pending'} for name in selected}
    def save_states():
        atomic_json(output/'stage_status.json', dict(job=fingerprint(journal), models=states))
    save_states()
    for name,cmd in zip(selected,cmds):
        verify_inputs()
        if not (output/name).exists():
            states[name] = {'status':'running'}
            save_states()
            try:
                runner(cmd,check=True)
            except subprocess.CalledProcessError as exc:
                failed[name] = {'status':'failed','exit_code':exc.returncode}
                states[name] = failed[name]
                save_states()
                if not isolated or (output/name).exists():
                    raise
                verify_inputs()
                print(f'训练阶段 {name} 失败（{exc.returncode}）；继续其他独立模型。',flush=True)
                continue
        verify_inputs()
        verify_candidate(name)
        if name not in published:
            published[name] = tree_snapshot(output/name)
            atomic_json(receipt, dict(job=fingerprint(journal), models=published))
        states[name] = {'status':'candidate_unverified'}
        save_states()
    # A later trainer must not invalidate an earlier candidate.
    for name in published:
        verify_candidate(name)
        if tree_snapshot(output/name) != published[name]:
            raise ValueError('候选权重或配置在发布后发生变化：'+name)
    result = {**{name:str(output/name) for name in published},'status':'candidate_unverified' if not failed else 'partial' if published else 'failed'}
    if failed:
        result['failed_models'] = failed
    return result


def prepare_and_run(database, corpus, models, vision_base, output, *, auditor=None,
                    previous=None, seed=42, side=768, variants=3, runner=subprocess.run, **options):
    """One entry point for new corpus construction and sequential training."""
    from .learning_corpus import prepare
    if Path(output).exists():
        raise ValueError('新任务不能覆盖已有输出')
    if side not in (512,768):
        raise ValueError('当前生成训练器不支持该分辨率')
    prepare(database,corpus,previous=previous,seed=seed,side=side,variants=variants,auditor=auditor,**({'mode':options['mode']} if options.get('mode','joint')!='joint' else {}))
    if 'vision' in selected_models(options.get('mode','joint')):
        from .vision_learning import load_dataset
        load_dataset(Path(corpus)/'vision'/'dataset.jsonl')
    return run(corpus,models,vision_base,output,runner=runner,**options)
