"""Validate desktop edit settings without loading a model or GUI."""
def edit_options(mode, values, feather, match):
    if mode not in ('edit', 'expand'):
        raise ValueError('未知编辑模式')
    feather = int(feather)
    if not 0 <= feather <= 48:
        raise ValueError('羽化范围为0至48像素')
    padding = None
    if mode == 'expand':
        padding = [int(v) for v in values]
        if len(padding) != 4 or min(padding) < 0 or not any(padding):
            raise ValueError('请输入有效的左上右下扩展像素')
    return dict(padding=padding, feather=feather, match=bool(match))
