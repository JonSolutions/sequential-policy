#!/usr/bin/env python3
import json,sys,time,os
from pathlib import Path
import independent_analysis as I
ROOT=Path(__file__).resolve().parents[1]
case=sys.argv[1]
configs={'public':('environment/study','environment/config.json','environment',None),'hidden':('tests/study_hidden','tests/hidden_config.json','tests','tests/golden/hidden_run.json'),'hidden2':('tests/study_hidden2','tests/hidden2_config.json','tests','tests/golden/hidden2_run.json'),'hidden3':('tests/study_hidden3','tests/hidden3_config.json','tests','tests/golden/hidden3_run.json')}
folder,config,base,out=configs[case]
co=json.loads((ROOT/folder/'cohort-manifest.json').read_text())
for item in co['sources']+[co['target']]:
 for name in ('csv','dictionary'):
  item[name]=str((ROOT/base/item[name]).resolve())
plan=json.loads((ROOT/config).read_text());t=time.time()
answer=I.full_report({'op':'run','cohorts':co,'config':plan,'workers':1})
outfile=ROOT/(out or 'authoring/provenance/independent_public_run.json');outfile.parent.mkdir(parents=True,exist_ok=True)
outfile.write_text(json.dumps(answer,sort_keys=True,indent=2,allow_nan=False)+'\n')
print('COMPLETE',case,'seconds',round(time.time()-t,2),'policy',answer['policy']['id'],'value',answer['value']['estimate'],'site_count',len(answer['model']['sites']),'output',outfile,flush=True)
