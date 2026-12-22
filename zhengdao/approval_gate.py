"""Fail closed on incomplete comprehensive evaluation evidence."""
import json
from pathlib import Path
from .checkpoint import fingerprint


def primary_for(adapter, report, kind):
    adapter, report = Path(adapter), Path(report).resolve()
    result = json.loads(report.read_text(encoding='utf-8'))
    names = ('adapter_config.json', 'adapter_model.safetensors') if kind == 'vision' else ('pytorch_lora_weights.safetensors',)
    if (result.get('schema') != 1 or result.get('kind') != kind
            or result.get('screen_passed') is not True
            or result.get('approved_for_activation') is not False
            or result.get('comparable_policy') is not True):
        raise ValueError('Comprehensive evaluation required')
    from .reviewer_provenance import validate
    validate(result.get('reviewer', {}), json.loads((adapter/'training.json').read_text(encoding='utf-8')))
    external = result['external_snapshot']
    semantic = result['semantic']
    rows = external['rows']
    reviews = semantic['rows']
    expected = {r['id']: r['group'] for r in rows}
    actual = {r['id']: r['group'] for r in reviews}
    if (external['minimum'] < 20 or len(rows) < external['minimum']
            or len(expected) != len(rows) or len(actual) != len(reviews)
            or expected != actual or len(set(expected.values())) < 2
            or semantic.get('semantic_screen_passed') is not True
            or any(r['kind'] != kind or r['candidate']['verdict'] == 'uncertain'
                   or (r['baseline']['verdict'] == 'supported' and r['candidate']['verdict'] != 'supported') for r in reviews)
            or not any(r['baseline']['verdict'] != 'supported' and r['candidate']['verdict'] == 'supported' for r in reviews)):
        raise ValueError('External semantic coverage or regression check failed')
    primary = Path(result['primary_report']).resolve()
    binding = dict(training=fingerprint(adapter/'training.json'),
                   weights={n:fingerprint(adapter/n) for n in names}, primary=fingerprint(primary))
    if result['binding'] != binding:
        raise ValueError('Comprehensive evidence changed')
    return primary
