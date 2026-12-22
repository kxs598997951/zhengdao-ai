"""Offline paired vision evaluation and artifact fingerprints; never activates weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from .semantic_tasks import TASKS, task_spec, validate_task_answer
from .scene_semantics import control_result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_snapshot(base):
    extensions = {".json", ".safetensors", ".txt", ".model", ".jinja"}
    files = {p.name: sha256(p) for p in sorted(base.iterdir())
             if p.is_file() and p.suffix in extensions}
    if "config.json" not in files or not any(p.endswith(".safetensors") for p in files):
        raise ValueError("基础模型文件不完整。")
    return files


def data_snapshot(manifest, rows):
    root = manifest.resolve().parent
    paths = {Path(item["path"]) for split in rows.values() for row in split for item in row["images"]}
    result = {"manifest_sha256": sha256(manifest),
              "images": {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}}
    ledger = root / "corrections.json"
    if ledger.exists():
        result["corrections_sha256"] = sha256(ledger)
    return result


def adapter_snapshot(adapter):
    return {name: sha256(adapter / name) for name in
            ("adapter_config.json", "adapter_model.safetensors")}


def verify_candidate(adapter, base, data=None):
    meta = json.loads((adapter / "training.json").read_text(encoding="utf-8"))
    if (meta.get("kind") != "qwen3-vl-lora" or meta.get("base_snapshot") != base
            or meta.get("adapter_snapshot") != adapter_snapshot(adapter)):
        raise ValueError("基础模型或适配器指纹不匹配。")
    if data is not None and meta.get("data_snapshot") != data:
        raise ValueError("训练/留出数据与候选记录不一致。")
    return meta


def score_reply(row, reply):
    spec = task_spec(row["task"])
    try:
        value = validate_task_answer(row["task"], json.loads(reply))
        valid = True
    except (ValueError, TypeError):
        value = None
        valid = False
    keys = spec.controls
    exact = {k: bool(valid and value[k] == row["answer"][k]) for k in keys}
    score_error = abs(value["score"] - row["answer"]["score"]) if valid and row["task"] == "review" else None
    return {"schema_ok": bool(valid), "control_exact": exact,
            "all_controls_correct": control_result(exact), "score_error": score_error}


def paired_metrics(rows, baseline, candidate, minimum=20):
    if minimum < 1 or len(rows) != len(baseline) or len(rows) != len(candidate):
        raise ValueError("留出集对照结果不完整。")
    details = [{"id": i, "task": row["task"], "group": row["group"],
                "baseline": score_reply(row, a), "candidate": score_reply(row, b)}
               for i, (row, a, b) in enumerate(zip(rows, baseline, candidate))]
    summary = {}
    # Keep the original plan/review coverage requirement; include any added task present.
    for task in (name for name in TASKS if name in ("plan", "review") or any(d["task"] == name for d in details)):
        part = [d for d in details if d["task"] == task]
        entry = {"samples": len(part), "groups": len({d["group"] for d in part}),
                 "semantic_only": not TASKS[task].controls}
        for side in ("baseline", "candidate"):
            scores = [d[side] for d in part]
            errors = [s["score_error"] for s in scores if s["score_error"] is not None]
            entry[side] = {"schema_ok": sum(s["schema_ok"] for s in scores),
                           "all_controls_correct": None if entry["semantic_only"] else sum(s["all_controls_correct"] for s in scores),
                           "score_mae": math.fsum(errors)/len(errors) if errors else None}
        summary[task] = entry
    # This screen evaluates only structured control fields, not visual semantics.
    enough = all(s["samples"] >= minimum and s["groups"] >= 2 for s in summary.values())
    no_regression = all(s["candidate"]["schema_ok"] == s["samples"] and
                        (s["semantic_only"] or s["candidate"]["all_controls_correct"] >= s["baseline"]["all_controls_correct"])
                        for s in summary.values())
    improvement = any(s["candidate"]["all_controls_correct"] > s["baseline"]["all_controls_correct"]
                      for s in summary.values() if not s["semantic_only"])
    from .regression import regressions
    regression = regressions(details)
    return {"regression": regression, "tasks": summary, "minimum_per_task": minimum, "rows": details,
            "control_screen_passed": enough and no_regression and improvement and regression["passed"],
            "semantic_review_required": True, "approved_for_activation": False}


def predict(base, adapter, rows, max_tokens, plan):
    import torch
    from .vision_learning import runtime, messages, encode
    from .hardware import release
    model, processor, device = runtime(base, adapter, plan=plan)
    model.eval()
    outputs = []
    try:
        with torch.inference_mode():
            for row in rows:
                batch = encode(processor, messages(row), True, max_tokens).to(device)
                n = batch["input_ids"].shape[1]
                ids = model.generate(**batch, do_sample=False, max_new_tokens=640)
                outputs.append(processor.batch_decode(ids[:, n:], skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)[0])
    finally:
        del model, processor
        release()
    return outputs


def main():
    from .vision_learning import load_dataset
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "manifest", "adapter", "report"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="续训时必须提供父适配器目录")
    p.add_argument("--minimum", type=int, default=20)
    a = p.parse_args()
    if a.report.exists():
        p.error("禁止覆盖已有评估报告。")
    rows = load_dataset(a.manifest)
    base, data = base_snapshot(a.base), data_snapshot(a.manifest, rows)
    meta = verify_candidate(a.adapter, base, data)
    snapshot = adapter_snapshot(a.adapter)
    parent = meta.get("parent_snapshot")
    if parent is not None:
        if a.baseline is None or adapter_snapshot(a.baseline) != parent:
            raise ValueError("续训对照必须使用训练记录中的父适配器。")
        parent_meta = verify_candidate(a.baseline, base)
        from .replay import require_corrected_history
        require_corrected_history(parent_meta.get("replay_snapshot"), meta.get("replay_snapshot"), a.manifest.resolve().parent)
    elif a.baseline is not None:
        raise ValueError("首次训练必须与基础模型对照。")
    from .adaptive_training import run_adaptive, vision_footprint
    def paired(plan):
        a0 = predict(a.base, a.baseline, rows["holdout"], meta["max_tokens"], plan)
        a1 = predict(a.base, a.adapter, rows["holdout"], meta["max_tokens"], plan)
        return a0, a1, plan.status()
    a0, a1, policy = run_adaptive(vision_footprint(a.base), paired)
    if (base != base_snapshot(a.base) or data != data_snapshot(a.manifest, rows)
            or snapshot != adapter_snapshot(a.adapter)
            or (a.baseline is not None and parent != adapter_snapshot(a.baseline))):
        raise ValueError("评估期间文件发生变化。")
    report = paired_metrics(rows["holdout"], a0, a1, a.minimum)
    from .vision_comparison import semantic_agreement
    report["semantic_agreement"] = semantic_agreement(rows["holdout"], a0, a1)
    report.update(base_snapshot=base, data_snapshot=data, adapter_snapshot=snapshot,
                  baseline_replies=a0, candidate_replies=a1, evaluation_policy=policy,
                  baseline_adapter_snapshot=parent)
    with a.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return 0 if report["control_screen_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
