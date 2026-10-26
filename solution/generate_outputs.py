#!/usr/bin/env python3
import json,subprocess,sys
from pathlib import Path
app=Path('/app');out=app/'output'
cohorts=json.loads((app/'cohort-manifest.json').read_text())
for site in cohorts['sources']+[cohorts['target']]:
    for name in ('csv','dictionary'):
        site[name]=str((app/site[name]).resolve())
request={'op':'run','cohorts':cohorts,'config':json.loads((app/'config.json').read_text()),'workers':1}
proc=subprocess.run([sys.executable,str(out/'pipeline.py')],input=json.dumps(request),text=True,capture_output=True,timeout=1800,check=True)
report=json.loads(proc.stdout)
for name,value in report.items():
    (out/(name+'.json')).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
