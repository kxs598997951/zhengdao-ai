"""Paired semantic diagnostics; agreement is not proof of visual correctness."""
import json
from collections import defaultdict
from .semantic_tasks import validate_task_answer


def semantic_agreement(rows, baseline, candidate):
    if not rows or len(rows) != len(baseline) or len(rows) != len(candidate):
        raise ValueError('留出集对照结果不完整')
    groups = defaultdict(lambda: dict(samples=0, baseline_exact=0, candidate_exact=0, gained=0, lost=0))
    details = []
    for row, old, new in zip(rows, baseline, candidate):
        task = row['task']
        if not task.startswith('photo_field_') and task not in ('photo_labels', 'scene'):
            continue
        def exact(reply):
            try:
                return validate_task_answer(task, json.loads(reply)) == row['answer']
            except (ValueError, TypeError):
                return False
        a, b = exact(old), exact(new)
        provenance = 'automatic' if 'automatic_review' in row else 'human'
        item = dict(task=task, group=row['group'], provenance=provenance,
                    baseline_exact=a, candidate_exact=b)
        details.append(item)
        g = groups[(task, provenance)]
        g['samples'] += 1
        g['baseline_exact'] += int(a)
        g['candidate_exact'] += int(b)
        g['gained'] += int(b and not a)
        g['lost'] += int(a and not b)
    return dict(groups=[dict(task=k[0], provenance=k[1], **v) for k,v in sorted(groups.items())],
                rows=details, metric='exact_reference_agreement', semantic_review_required=True,
                approved_for_activation=False)
