"""Read-only assistant-token holdout measurement for vision SFT."""
import math


def measure(model, batches, device):
    import torch
    previous = model.training
    rows = []
    model.eval()
    try:
        with torch.no_grad():
            for factory in batches:
                batch = {k: v.to(device) for k, v in factory().items()}
                labels = batch['labels']
                # Causal language models predict the next token, not the first token.
                tokens = int((labels[:, 1:] != -100).sum().item())
                if tokens < 1:
                    raise ValueError('Holdout sample has no supervised assistant tokens')
                loss = float(model(**batch).loss.detach().float().item())
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError('Invalid holdout loss')
                rows.append({'tokens': tokens, 'loss': loss})
    finally:
        model.train(previous)
    if not rows:
        raise ValueError('Holdout cannot be empty')
    total = sum(row['tokens'] for row in rows)
    return {'samples': len(rows), 'tokens': total,
            'loss': math.fsum(row['tokens']*row['loss'] for row in rows)/total,
            'rows': rows}


def compare(before, after):
    if (before['samples'] != after['samples'] or before['tokens'] != after['tokens']
            or [x['tokens'] for x in before['rows']] != [x['tokens'] for x in after['rows']]):
        raise ValueError('Holdout samples or token counts changed')
    return {'before': before, 'after': after,
            'loss_improved': after['loss'] < before['loss'],
            'semantic_review_required': True, 'approved_for_activation': False}
