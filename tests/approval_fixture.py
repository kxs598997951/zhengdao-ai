"""Synthetic comprehensive evidence for registry lifecycle tests only."""
import json
from types import SimpleNamespace
from zhengdao.checkpoint import fingerprint
from zhengdao.external_inference import reviewer_binding


def comprehensive(root, folder, kind, primary, base, weights, parent=None):
    reviewer, projection = root/'reviewer', root/'projection'
    reviewer.write_bytes(b'independent reviewer'); projection.write_bytes(b'projection')
    evidence, _ = reviewer_binding(SimpleNamespace(model=reviewer,mmproj=projection),'source-b','source-a',dict(base=base,current=weights,parent=parent))
    rows = [dict(id=str(i),group=str(i%2)) for i in range(20)]
    reviews = [dict(r,kind=kind,baseline={'verdict':'contradicted'},candidate={'verdict':'supported'}) for r in rows]
    report = folder/'comprehensive.json'
    report.write_text(json.dumps(dict(schema=1,kind=kind,screen_passed=True,approved_for_activation=False,comparable_policy=True,reviewer=evidence,external_snapshot=dict(minimum=20,rows=rows),semantic=dict(semantic_screen_passed=True,rows=reviews),primary_report=str(primary),binding=dict(training=fingerprint(folder/'training.json'),weights=weights,primary=fingerprint(primary)))))
    return report
