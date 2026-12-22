"""Structural holdout eligibility; semantic improvement is a separate gate."""


def eligible(summary, regression, minimum):
    if type(minimum) is not int or minimum < 1 or not summary:
        return False
    return regression.get('passed') is True and all(
        s['samples'] >= minimum and s['groups'] >= 2
        and s['candidate']['schema_ok'] == s['samples']
        and (s['semantic_only'] or s['candidate']['all_controls_correct'] >= s['baseline']['all_controls_correct'])
        for s in summary.values())
