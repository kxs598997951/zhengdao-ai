"""Run every declared regression module in a fresh, bounded local process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .process_tree import spawn_options, stop_tree


def child(root, name, report):
    import unittest
    suite=unittest.defaultTestLoader.discover(str(root/'tests'),pattern=name)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    row=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
             skipped=[dict(test=str(t),reason=s) for t,s in result.skipped],
             expected_failures=len(result.expectedFailures),unexpected_successes=len(result.unexpectedSuccesses),
             passed=result.wasSuccessful() and result.testsRun>0)
    report.write_text(json.dumps(row,ensure_ascii=False),encoding='utf-8')
    return 0 if row['passed'] else 1


def run(root,out,*,timeout=600):
    root=Path(root).resolve(strict=True);out=Path(out).resolve()
    if timeout<=0:raise ValueError('无效测试超时')
    expected=json.loads((root/'tests'/'required-regression.json').read_text(encoding='utf-8'))
    if not isinstance(expected,list) or not expected or len(expected)!=len(set(expected)) or any(Path(n).name!=n or not n.startswith('test_') or not n.endswith('.py') for n in expected):
        raise ValueError('回归测试清单无效')
    found={p.name for p in (root/'tests').glob('test_*.py')};missing=sorted(set(expected)-found)
    out.mkdir(parents=True,exist_ok=False);rows=[]
    def save():
        data=dict(required_modules=len(expected),discovered_modules=len(found),missing=missing,rows=rows,
                  tests=sum(r.get('tests',0) for r in rows),failures=sum(r.get('failures',0) for r in rows),errors=sum(r.get('errors',0) for r in rows),
                  skipped=sum(len(r.get('skipped',[])) for r in rows),expected_failures=sum(r.get('expected_failures',0) for r in rows),
                  module_failures=sum(not r['passed'] for r in rows),
                  complete=not missing and len(rows)==len(found),
                  passed=not missing and len(rows)==len(found) and all(r['passed'] and not r.get('skipped') and not r.get('expected_failures') for r in rows))
        tmp=out/'summary.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(out/'summary.json');return data
    for name in sorted(found):
        started=time.monotonic();report=out/(name+'.json');log=out/(name+'.log')
        print('回归：'+name,flush=True)
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(root),str(root/'tests'),env.get('PYTHONPATH','')])
        with log.open('wb') as stream:
            process=subprocess.Popen([sys.executable,'-m','zhengdao.regression_runner','--child',str(root),name,str(report)],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,**spawn_options())
            try:
                code=process.wait(timeout=timeout)
                row=json.loads(report.read_text(encoding='utf-8')) if report.is_file() else dict(passed=False,error='未产生测试报告')
                if code:row['passed']=False
            except subprocess.TimeoutExpired:
                row=dict(passed=False,error='测试模块超时')
            finally:
                if process.poll() is None:stop_tree(process)
        rows.append(dict(module=name,seconds=round(time.monotonic()-started,3),**row));save()
    return save()


def main():
    if len(sys.argv)==5 and sys.argv[1]=='--child':return child(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent);p.add_argument('--output',type=Path,required=True);p.add_argument('--timeout',type=int,default=600)
    a=p.parse_args();report=run(a.root,a.output,timeout=a.timeout);print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False));return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
