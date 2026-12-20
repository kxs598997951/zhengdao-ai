"""Paired holdout gate for generation adapters; never activates a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(corpus):
    folders = sorted(p for p in (corpus / 'holdout').iterdir() if p.is_dir())
    if not folders:
        raise ValueError('No held-out samples')
    return {p.name: {name: sha256(p / name) for name in
                     ('source.png', 'target.png', 'mask.png', 'edit.json')} for p in folders}


def scores(report, ids):
    rows = report['rows']
    if report['total'] != len(ids) or report['evaluated'] != len(ids) or len(rows) != len(ids):
        raise ValueError('Incomplete evaluation')
    result = {}
    for row in rows:
        key = row['id']
        if key not in ids or key in result or row['status'] != 'ok':
            raise ValueError('Missing, duplicate or invalid evaluation sample')
        if row['protected_equal'] is not True:
            raise ValueError('Protected pixels changed')
        value = row['masked_mae']
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 255:
            raise ValueError('Invalid masked MAE')
        result[key] = value
    return result


def compare(corpus, baseline, candidate, adapter, minimum=20):
    """Evaluate paired predictions against the current holdout, not stored metrics."""
    from .evaluate_corpus import evaluate
    if type(minimum) is not int or minimum < 1:
        raise ValueError('Invalid minimum sample count')
    if baseline.resolve() == candidate.resolve():
        raise ValueError('Baseline and candidate must be separate prediction directories')
    snapshot = manifest(corpus)
    weight = adapter / 'pytorch_lora_weights.safetensors'
    weight_hash = sha256(weight)
    a = scores(evaluate(corpus, baseline), snapshot)
    b = scores(evaluate(corpus, candidate), snapshot)
    if snapshot != manifest(corpus) or weight_hash != sha256(weight):
        raise ValueError('Holdout or weights changed during evaluation')
    n = len(a)
    mean_a, mean_b = math.fsum(a.values()) / n, math.fsum(b.values()) / n
    wins = sum(b[k] < a[k] for k in a)
    losses = sum(b[k] > a[k] for k in a)
    # Conservative reconstruction screen, not a semantic quality certificate.
    passed = n >= minimum and mean_b < mean_a and wins > losses
    return {'schema': 1, 'adapter_sha256': weight_hash, 'holdout': snapshot,
            'samples': n, 'minimum': minimum, 'baseline_mae': mean_a,
            'candidate_mae': mean_b, 'wins': wins, 'losses': losses,
            'ties': n-wins-losses, 'reconstruction_screen_passed': passed,
            'semantic_review_required': True, 'approved_for_activation': False,
            'rows': [{'id': k, 'baseline_mae': a[k], 'candidate_mae': b[k]} for k in sorted(a)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('corpus', 'baseline', 'candidate', 'adapter', 'report'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--minimum', type=int, default=20)
    args = p.parse_args()
    report = compare(args.corpus, args.baseline, args.candidate, args.adapter, args.minimum)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k not in ('holdout', 'rows')}))
    return 0 if report['reconstruction_screen_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
