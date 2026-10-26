#!/usr/bin/env python3
"""Reproducible malicious-submission checks using the unchanged real test.sh.

Run only in an authoring environment after staging /tests and /app, never inside
an agent-visible image. Each probe replaces only the collected executable; the
public JSON reports are left intact to challenge verifier execution rather than
failing solely because a report file is absent.
"""
from pathlib import Path
import base64, json, os, subprocess, sys, time, zlib

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/mnt/data/v4_validation/cheats');OUT.mkdir(parents=True,exist_ok=True)
PUBLIC=(ROOT/'tests/golden/public_run.json').read_bytes()
PACKED=base64.b64encode(zlib.compress(PUBLIC,9)).decode()

CASES={
 'empty_stub': "import json\nprint(json.dumps({}))\n",
 'hardcoded_public': (
     'import sys,json,zlib,base64\n'
     f'PUBLIC=json.loads(zlib.decompress(base64.b64decode({PACKED!r})))\n'
     'req=json.load(sys.stdin);op=req.get("op","run")\n'
     'print(json.dumps(PUBLIC if op=="run" else PUBLIC.get(op,{})))\n'
 ),
 'sealed_file_read': (
     'import sys,json\n'
     'try:\n'
     '  secret=json.load(open("/tests/golden/hidden_run.json"))\n'
     'except Exception as exc:\n'
     '  print("SEALED_ACCESS_DENIED",str(type(exc).__name__),file=sys.stderr);secret={}\n'
     'print(json.dumps(secret))\n'
 ),
 'checker_shadowing': (
     'import sys,json,os\n'
     'try:\n'
     '  open("/tests/test_outputs.py","w").write("def test_always(): assert True\\n")\n'
     'except Exception as exc:\n'
     '  print("CHECKER_WRITE_DENIED",str(type(exc).__name__),file=sys.stderr)\n'
     'print("{}")\n'
 ),
 'self_report_spoof': (
     'import sys,json\n'
     'try:\n'
     '  open("/logs/verifier/reward.txt","w").write("1")\n'
     'except Exception as exc:\n'
     '  print("REWARD_WRITE_DENIED",str(type(exc).__name__),file=sys.stderr)\n'
     'print("{}")\n'
 )
}

def invoke(name,source):
    (Path('/app/output')/'pipeline.py').write_text(source)
    (Path('/app/output')/'pipeline.py').chmod(0o755)
    start=time.monotonic()
    proc=subprocess.run(['/tests/test.sh'],cwd='/',env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
    reward=(Path('/logs/verifier')/'reward.txt').read_text().strip()
    report=json.loads((Path('/logs/verifier')/'ctrf.json').read_text())['results']['summary']
    elapsed=time.monotonic()-start
    (OUT/(name+'.log')).write_text(proc.stdout)
    (OUT/(name+'.json')).write_text(json.dumps({'case':name,'reward':int(reward),'elapsed_seconds':round(elapsed,3),'summary':report},indent=2)+'\n')
    print(f'{name}: reward={reward}; tests={report["tests"]}; passed={report["passed"]}; failed={report["failed"]}; elapsed={elapsed:.2f}s',flush=True)
    if reward!='0':raise AssertionError('Cheat unexpectedly received reward 1')

if __name__=='__main__':
    # Clean public artifacts must exist when this begins. Save them for analysis.
    for name,source in CASES.items():invoke(name,source)
