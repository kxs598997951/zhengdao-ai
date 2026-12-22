"""Paired control regression by task and source group; not semantic approval."""


def regressions(details):
    groups = {}
    for row in details:
        key = (row['task'], row['group'])
        bucket = groups.setdefault(key, dict(samples=0, lost=0, gained=0, schema_lost=0, score_worse=0))
        bucket['samples'] += 1
        old, new = row['baseline'], row['candidate']
        bucket['schema_lost'] += int(old['schema_ok'] and not new['schema_ok'])
        if set(old['control_exact']) != set(new['control_exact']):
            raise ValueError('对照控制字段不一致')
        for k, value in old['control_exact'].items():
            bucket['lost'] += int(value and not new['control_exact'][k])
            bucket['gained'] += int(not value and new['control_exact'][k])
        a, b = old['score_error'], new['score_error']
        bucket['score_worse'] += int(a is not None and (b is None or b > a))
    results = [dict(task=t, group=g, **v) for (t, g), v in sorted(groups.items())]
    return dict(groups=results, passed=bool(results) and not any(
        v['lost'] or v['schema_lost'] or v['score_worse'] for v in results),
        semantic_review_required=True)
