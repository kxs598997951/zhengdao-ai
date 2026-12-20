"""Evaluate reconstruction candidates against a held-out reference corpus.
Metrics are diagnostic, not substitutes for human semantic assessment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def pixels(path, mode):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode))


def evaluate(corpus, predictions):
    rows = []
    folders = sorted((corpus / "holdout").glob("*/"))
    if not folders:
        raise ValueError("No holdout samples; use separate photo sessions.")
    for folder in folders:
        target = pixels(folder / "target.png", "RGB")
        source = pixels(folder / "source.png", "RGB")
        mask = pixels(folder / "mask.png", "L") > 127
        path = predictions / (folder.name + ".png")
        if not path.is_file():
            rows.append({"id":folder.name,"status":"missing"})
            continue
        result = pixels(path,"RGB")
        if result.shape != target.shape or not mask.any() or mask.all():
            rows.append({"id":folder.name,"status":"invalid"})
            continue
        delta = result.astype(np.float32) - target.astype(np.float32)
        mse = float(np.mean(delta[mask]**2))
        rows.append({"id":folder.name,"status":"ok",
                     "protected_equal":bool(np.array_equal(source[~mask],result[~mask])),
                     "masked_mae":float(np.mean(np.abs(delta[mask]))),
                     "masked_psnr":None if mse == 0 else float(10*np.log10(255**2/mse)),
                     "exact_reconstruction":mse == 0})
    valid = [r for r in rows if r["status"]=="ok"]
    return {"total":len(rows),"evaluated":len(valid),
            "protection_failures":sum(not r["protected_equal"] for r in valid),
            "mean_masked_mae":float(np.mean([r["masked_mae"] for r in valid])) if valid else None,
            "rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    report=evaluate(a.corpus,a.predictions)
    with a.report.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))
    if report["evaluated"]!=report["total"] or report["protection_failures"]:
        raise SystemExit(1)
