"""Read-only report presentation; missing evidence stays unknown."""


def summary(report):
    semantic = report.get('semantic', {})
    rows = report.get('external_snapshot', {}).get('rows', [])
    def status(value):
        return '通过' if value is True else '未通过' if value is False else '未提供'
    return [
        ['综合评估筛选', status(report.get('screen_passed'))],
        ['独立语义评估', status(semantic.get('semantic_screen_passed'))],
        ['推理策略一致性', status(report.get('comparable_policy'))],
        ['独立测试案例数', len(rows) if 'rows' in report.get('external_snapshot', {}) else '未提供'],
        ['正式激活', '需通过注册审批，不由此报告决定'],
    ]
