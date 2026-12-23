"""User-controlled areas, local vision planning and a bounded visual review loop."""
from __future__ import annotations

import base64
import io
import json
import secrets
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .core import Frame, bounds, checked_mask, compose, expand
from .intent import validate_instruction
from .cancellation import check
from .scene_context import scene_context, planning_request

from .semantic_tasks import PLAN, JUDGE, PLANNER, REVIEWER, task_spec, validate_image_count, response_schema, validate_answer, validate_task_answer


def thumbnail(rgb, limit=768):
    h, w = rgb.shape[:2]
    if max(h, w) <= limit:
        return rgb
    k = limit/max(h, w)
    return cv2.resize(rgb, (max(1, round(w*k)), max(1, round(h*k))), interpolation=cv2.INTER_AREA)


def marked(rgb, mask):
    small = thumbnail(rgb).copy()
    m = cv2.resize(mask.astype(np.float32), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 0
    small[m] = small[m]*0.5 + np.array([127, 0, 0])
    return small


def structured(worker, system, text, images, fields):
    schema = response_schema(fields)
    # Only change the llama.cpp wire format. Keep training and saved answers stable.
    array_mode = "polygons" in fields and getattr(worker, "structured_polygons", False) is True
    if array_mode:
        point = {"type": "array", "minItems": 2, "maxItems": 2,
                 "items": {"type": "integer", "minimum": 0, "maximum": 1000}}
        schema["properties"]["polygons"] = {
            "type": "array", "maxItems": 8,
            "items": {"type": "array", "minItems": 3, "maxItems": 40, "items": point}}
        system = system.replace("polygons 是 JSON 字符串", "polygons 是三层整数数组，不加引号")
        system += " 每点为[x,y]，最多8个轮廓，每个最多40点。无法确定时返回空数组并设置safe=false。"
    content = [{"type": "text", "text": text}]
    for label, pixels in images:
        out = io.BytesIO()
        Image.fromarray(thumbnail(pixels)).save(out, format="JPEG", quality=93)
        url = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()
        content.extend([{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": url}}])
    payload = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
               "temperature": 0.1, "max_tokens": 3072 if array_mode else 640, "stream": False,
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "photography", "strict": True, "schema": schema}}}
    try:
        raw = worker.chat(payload, context=8192)
        if "polygons" in fields:
            print("视觉定位响应（不含原图）：", str(raw)[:8192], flush=True)
        reply = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("看图模型未返回有效 JSON。") from exc
    if array_mode and isinstance(reply, dict) and isinstance(reply.get("polygons"), list):
        reply["polygons"] = json.dumps(reply["polygons"], separators=(",", ":"))
    return validate_answer(fields, reply)


def run_task(worker, task, text, images):
    check()
    spec = task_spec(task)
    validate_image_count(task, len(images))
    return validate_task_answer(task, structured(worker, spec.system, text, images, spec.fields))


def protected_equal(before, after, mask):
    if before.shape != after.shape or before.dtype != after.dtype:
        return False
    for y in range(0, len(mask), 256):
        rows = slice(y, y+256)
        outside = ~mask[rows]
        if not np.array_equal(before[rows][outside], after[rows][outside]):
            return False
    return True


@dataclass
class Outcome:
    base: Frame
    mask: np.ndarray
    result: Frame
    report: dict


class Editor:
    def __init__(self, worker, generator, predictor=None):
        self.worker = worker
        self.generator = generator
        self.predictor = predictor

    def run(self, frame, instruction, mask=None, *, padding=None, reference=None, feather=0, match=True):
        check()
        instruction = validate_instruction(instruction)
        if type(feather) is not int or not 0 <= feather <= 48:
            raise ValueError("内侧羽化须为 0–48 像素。")
        original = thumbnail(frame.rgb)
        localization = None
        if padding is None and mask is None:
            from .locator import locate
            notify = getattr(self.generator, "show", None)
            mask, localization = locate(self.worker, frame, instruction, self.predictor,
                                        retry_notify=notify if callable(notify) else None)
        if padding is not None:
            frame, mask = expand(frame, padding)
            allowed = {"outpaint"}
        else:
            mask = checked_mask(mask, frame.rgb.shape[:2])
            if mask.all():
                raise ValueError("请保留一部分背景作为生成依据。")
            allowed = {"remove", "fill"}
        region = bounds(mask, max(160, min(frame.rgb.shape[:2])//10))
        src, area = frame.rgb[region], mask[region]
        images = [("原图", original), ("编辑前局部", thumbnail(src)), ("红色授权区域", marked(src, area))]
        plan_images = list(images)
        if reference is not None:
            plan_images.append(("个人风格参考", reference))
        request = ("仅扩展画布，左上右下像素 " + str(padding) if padding is not None
                   else "仅在红色授权区去物或填充") + "。摄影师需求：" + instruction
        evidence = scene_context(run_task, self.worker, original, instruction)
        plan = run_task(self.worker, "plan", planning_request(request, evidence), plan_images)
        if plan["operation"] not in allowed:
            raise ValueError("操作与选区不一致，请核对指令或扩图设置。" + plan["shadow"][:120])
        if getattr(self.generator, "enhanced_quality", False) is True:
            from .reconstruction import enhanced_generate
            return enhanced_generate(self,frame,mask,instruction,plan,evidence,request,images,original,localization,
                                     padding=padding,reference=reference,feather=feather,match=match)
        prompt, negative = plan["prompt"], plan["negative"]
        history, best = [], None
        remove = plan["operation"] == "remove"
        for attempt in range(2):
            check()
            if not prompt.strip() or not prompt.isascii():
                raise ValueError("看图模型未给出可用的英文生成提示。")
            seed = secrets.randbits(48)
            negative = "watermark, visible seam, duplicate texture, artifacts, " + negative
            if remove:
                from .removal import proposal_area, retained_contours
                work_area = proposal_area(area, attempt)
            else:
                work_area = area.copy()
            candidate = self.generator.generate(src.copy(), work_area, prompt, negative, seed)
            del work_area
            after = frame.rgb.copy()
            after[region] = compose(src, candidate, area, feather=feather, match=match)
            del candidate
            if not protected_equal(frame.rgb, after, mask):
                raise ValueError("遮罩外像素校验失败，已阻止导出。")
            views = images + [("结果局部", thumbnail(after[region])), ("结果全图", thumbnail(after))]
            judge = run_task(self.worker, "review", request, views)
            changed = not np.array_equal(src, after[region])
            residual = remove and changed and retained_contours(src, after[region], area)
            passed = changed and not residual and judge["score"] >= 80 and all(
                judge[k] for k in ("intent", "shadow_ok", "seam_ok"))
            if not changed:
                judge.update(score=0, reason="遮罩内像素没有变化。")
            if residual:
                judge = dict(judge, intent=False, score=min(49, judge["score"]),
                             reason="原目标轮廓可能仍在，请检查残影及选区边缘。")
                if attempt == 0 and callable(getattr(self.generator, "show", None)):
                    self.generator.show("检测到疑似残影，正在重新修复，保留原选区边界")
            history.append({"seed": seed, "prompt": prompt, "negative": negative, "judge": judge,
                            "passed": passed, "offload": list(self.generator.policies)})
            if best is None or passed or judge["score"] > history[best[0]]["judge"]["score"]:
                best = (len(history)-1, after[region].copy())
            del after, views
            if passed:
                break
            prompt = judge["revised_prompt"].strip() or prompt
            negative = judge["negative"]
        check()
        choice, patch = best
        result = Frame(frame.rgb.copy(), frame.icc)
        result.rgb[region] = patch
        return Outcome(frame, mask, result, {"instruction": instruction, "scene_evidence": evidence, "plan": plan,
                        "attempts": history, "selected": choice, "padding": padding,
                        "reference": reference is not None, "localization": localization, "passed": history[choice]["passed"]})
