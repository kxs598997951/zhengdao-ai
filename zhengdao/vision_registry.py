"""Independent vision registry using the existing atomic activation lifecycle."""
from pathlib import Path
from .model_registry import Registry, read_json
from .checkpoint import fingerprint
from .vision_validation import base_snapshot, adapter_snapshot, verify_candidate


class VisionRegistry(Registry):
    def inspect_candidate(self, adapter, report):
        adapter, report = Path(adapter).resolve(), Path(report).resolve()
        from .approval_gate import primary_for
        primary = primary_for(adapter, report, 'vision')
        base = base_snapshot(self.base)
        meta = verify_candidate(adapter, base)
        weights = adapter_snapshot(adapter)
        result = read_json(primary)
        if (meta.get('status') != 'candidate_unverified'
                or not meta.get('data_snapshot')
                or result.get('base_snapshot') != base
                or result.get('adapter_snapshot') != weights
                or result.get('data_snapshot') != meta['data_snapshot']
                or result.get('baseline_adapter_snapshot') != meta.get('parent_snapshot')
                or result.get('control_screen_passed') is not True
                or result.get('semantic_review_required') is not True
                or result.get('approved_for_activation') is not False
                or result.get('minimum_per_task', 0) < 20):
            raise ValueError('Vision candidate lacks a bound passing evaluation')
        return dict(adapter=str(adapter), report=str(report), weight=weights,
                    training_hash=fingerprint(adapter/'training.json'), report_hash=fingerprint(report), primary_hash=fingerprint(primary))


class ModelVersions:
    """One access point, separate stable pointers and rollback histories."""
    def __init__(self, root, generation_base, vision_base):
        root = Path(root)
        self.generation = Registry(root/'generation_registry.json', generation_base)
        self.vision = VisionRegistry(root/'vision_registry.json', vision_base)

    def current(self):
        return dict(generation=self.generation.current(), vision=self.vision.current())
