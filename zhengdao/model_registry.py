"""Local SDXL candidate approval, activation and rollback; never auto-approve."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from .checkpoint import fingerprint, tree_snapshot
from .registry_binding import require_training_weight

WEIGHT = 'pytorch_lora_weights.safetensors'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.registry-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class Registry:
    def __init__(self, path, base):
        self.path, self.base = Path(path), Path(base)

    def read(self):
        if not self.path.exists():
            return dict(schema=1, versions={}, active=None, history=[])
        state = read_json(self.path)
        if state.get('schema') != 1:
            raise ValueError('Unsupported model registry schema')
        return state

    def inspect_candidate(self, adapter, report):
        adapter, report = Path(adapter).resolve(), Path(report).resolve()
        from .approval_gate import primary_for
        primary = primary_for(adapter, report, 'generation')
        meta = read_json(adapter/'training.json')
        result = read_json(primary)
        weight = fingerprint(adapter/WEIGHT)
        require_training_weight(meta, weight)
        if meta.get('status') != 'candidate_unverified' or meta.get('base_snapshot') != tree_snapshot(self.base):
            raise ValueError('Candidate base or training metadata mismatch')
        if (result.get('schema') != 1 or result.get('adapter_sha256') != weight
                or result.get('reconstruction_screen_passed') is not True
                or result.get('samples', 0) < 20 or result.get('semantic_review_required') is not True):
            raise ValueError('Candidate lacks a passing bound reconstruction report')
        return dict(adapter=str(adapter), report=str(report), weight=weight,
                    training_hash=fingerprint(adapter/'training.json'), report_hash=fingerprint(report), primary_hash=fingerprint(primary))

    def approve(self, version, adapter, report, reviewer, notes):
        if not all(isinstance(x, str) and x.strip() for x in (version, reviewer, notes)):
            raise ValueError('Version, reviewer and independent semantic review notes required')
        state = self.read()
        if version in state['versions']:
            raise ValueError('Version already exists')
        record = self.inspect_candidate(adapter, report)
        state['versions'][version] = dict(record, reviewer=reviewer, notes=notes)
        atomic_json(self.path, state)

    def checked(self, state, version):
        if version is None:
            return None
        record = state['versions'][version]
        actual = self.inspect_candidate(record['adapter'], record['report'])
        if any(record[k] != v for k,v in actual.items()):
            raise ValueError('Approved model or report changed')
        return Path(record['adapter'])

    def activate(self, version):
        state = self.read()
        if version not in state['versions']:
            raise ValueError('Version has not been approved')
        self.checked(state, version)
        if state['active'] != version:
            state['history'].append(state['active'])
            state['active'] = version
            atomic_json(self.path, state)

    def rollback(self):
        state = self.read()
        if not state['history']:
            raise ValueError('No previous active version')
        previous = state['history'][-1]
        self.checked(state, previous)
        state['active'] = state['history'].pop()
        atomic_json(self.path, state)

    def current(self):
        state = self.read()
        return self.checked(state, state['active'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, help='生成模型注册表（默认使用统一学习数据目录）')
    p.add_argument('--base', type=Path, required=True)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('approve')
    a.add_argument('version'); a.add_argument('--adapter',type=Path,required=True)
    a.add_argument('--report',type=Path,required=True); a.add_argument('--reviewer',required=True)
    a.add_argument('--notes',required=True,help='Independent human semantic comparison, including regressions')
    sub.add_parser('activate').add_argument('version')
    sub.add_parser('rollback'); sub.add_parser('status')
    args = p.parse_args()
    from .storage import data_root
    registry = Registry(args.registry or data_root()/'generation_registry.json',args.base)
    if args.command == 'approve':
        registry.approve(args.version,args.adapter,args.report,args.reviewer,args.notes)
    elif args.command == 'activate': registry.activate(args.version)
    elif args.command == 'rollback': registry.rollback()
    print(json.dumps(registry.read(),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
