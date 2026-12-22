"""Bind external paired evidence to a candidate; explicit human approval remains required."""
import json
from pathlib import Path
from .checkpoint import fingerprint
from .generalization import verify
from .semantic_evaluation import screen


def evaluate(snapshot, corpus, root, kind, adapter, primary_report, judge, reviewer,
             evaluated_model_hashes, paired, output):
    """paired(row, path) returns (baseline, candidate, comparable_policy).

    The caller must use the recorded parent/base and candidate. This is an
    orchestration boundary, not proof of the caller's inference implementation.
    """
    if kind not in ('vision', 'generation'):
        raise ValueError('Invalid model kind')
    sha = reviewer.get('model_sha256', '')
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha) or not evaluated_model_hashes or sha in evaluated_model_hashes:
        raise ValueError('Reviewer must have distinct model weights')
    adapter, root, output = Path(adapter), Path(root), Path(output)
    primary_report = Path(primary_report).resolve()
    verify(snapshot, corpus, root)
    weight_names = ('adapter_config.json', 'adapter_model.safetensors') if kind == 'vision' else ('pytorch_lora_weights.safetensors',)
    def binding():
        return dict(training=fingerprint(adapter/'training.json'), weights={n:fingerprint(adapter/n) for n in weight_names}, primary=fingerprint(primary_report))
    before = binding()
    primary = json.loads(primary_report.read_text(encoding='utf-8'))
    meta = json.loads((adapter/'training.json').read_text(encoding='utf-8'))
    if kind == 'vision':
        bound = primary.get('adapter_snapshot') == before['weights'] == meta.get('adapter_snapshot')
        passed = primary.get('control_screen_passed') is True
    else:
        bound = primary.get('adapter_sha256') == before['weights'][weight_names[0]] == meta.get('adapter_sha256')
        passed = primary.get('reconstruction_screen_passed') is True
    if not bound or meta.get('status') != 'candidate_unverified':
        raise ValueError('Primary evaluation not bound to candidate')
    cases = []; policies = []
    for row in snapshot['rows']:
        path = root/row['path']
        a, b, comparable = paired(row, path)
        policies.append(comparable is True)
        cases.append(dict(id=row['id'], group=row['group'], kind=kind, question=row['question'], images=[path]+([root/row['mask']] if kind=='generation' and 'mask' in row else []), baseline=a, candidate=b))
    semantic = screen(cases, judge, snapshot['minimum'])
    verify(snapshot, corpus, root)
    if binding() != before:
        raise ValueError('Candidate or primary report changed')
    report = dict(schema=1, kind=kind, binding=before, primary_report=str(primary_report),
                  reviewer=reviewer, external_snapshot=snapshot, semantic=semantic,
                  comparable_policy=all(policies),
                  screen_passed=passed and all(policies) and semantic['semantic_screen_passed'],
                  approved_for_activation=False)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def approve_evaluated(registry, version, adapter, report, reviewer, notes):
    """Explicit approval using the comprehensive report."""
    report = Path(report)
    result = json.loads(report.read_text(encoding='utf-8'))
    adapter = Path(adapter)
    primary = Path(result['primary_report'])
    binding = result['binding']
    if (result.get('schema') != 1 or result.get('screen_passed') is not True
            or result.get('approved_for_activation') is not False
            or result.get('external_snapshot', {}).get('minimum', 0) < 20
            or result.get('semantic', {}).get('semantic_screen_passed') is not True
            or result.get('comparable_policy') is not True
            or binding['training'] != fingerprint(adapter/'training.json')
            or binding['primary'] != fingerprint(primary)
            or any(fingerprint(adapter/n) != sha for n, sha in binding['weights'].items())):
        raise ValueError('Comprehensive evaluation not passed or changed')
    registry.approve(version, adapter, report, reviewer, notes)
