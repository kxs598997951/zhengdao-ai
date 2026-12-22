"""Export only explicitly checked fields; independent split assignment required."""
import hashlib
import json
import tempfile
from pathlib import Path
from PIL import Image
from .corpus import decode
from .label_review import connection, latest
from .photo_labels import FIELDS, validate_labels


def export(database, output, model_id, assignments):
    output = Path(output).resolve()
    if output.exists() or not assignments:
        raise ValueError('需要新输出目录及独立划分')
    owners = {}
    for digest, a in assignments.items():
        group, split = a['group'], a['split']
        if not isinstance(group,str) or not group.strip() or split not in ('train','holdout') or owners.setdefault(group,split)!=split:
            raise ValueError('分组或划分冲突')
    if set(owners.values()) != {'train','holdout'}:
        raise ValueError('需要独立训练和留出分组')
    output.parent.mkdir(parents=True,exist_ok=True)
    counts = dict(train=0,holdout=0)
    with connection(database) as db, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        db.execute('BEGIN')
        stage=Path(tmp)/'dataset'; (stage/'images').mkdir(parents=True)
        hashes=[]
        with (stage/'dataset.jsonl').open('w',encoding='utf-8') as stream:
            for digest,a in sorted(assignments.items()):
                review=latest(db,digest,model_id)
                if review is None: raise ValueError('素材未经人工审核')
                answer=validate_labels(json.loads(review['answer']))
                fields=json.loads(review['fields'])
                if not fields or not set(fields)<=FIELDS.keys(): raise ValueError('无有效审核字段')
                source=db.execute('SELECT source FROM photos WHERE digest=?',(digest,)).fetchone()
                if source is None: raise ValueError('素材不存在')
                with decode(Path(source['source'])) as im:
                    if hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()!=digest:
                        raise ValueError('原图已变化')
                    gray=list(im.convert('L').resize((9,8),Image.Resampling.LANCZOS).getdata())
                    h=sum((gray[y*9+x]>gray[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
                    if any(split!=a['split'] and (h^other).bit_count()<=3 for split,other in hashes):
                        raise ValueError('训练和留出集存在近重复图像')
                    hashes.append((a['split'],h))
                    name='images/'+digest+'.png'; im.save(stage/name)
                for field in sorted(set(fields)):
                    row=dict(split=a['split'],group=a['group'],task='photo_field_'+field,
                             question='仅标注字段：'+field,images=[dict(path=name,label='原图')],
                             answer={field:answer[field]},reviewed=True,source_digest=digest,
                             model_id=model_id,review_revision=review['revision'])
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n'); counts[a['split']]+=1
        if not all(counts.values()): raise ValueError('缺少有效训练或留出样本')
        if output.exists(): raise ValueError('禁止覆盖旧快照')
        stage.rename(output)
    return counts
