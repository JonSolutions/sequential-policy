#!/usr/bin/env python3
import json,sys,os,time,math
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'solution'));import pipeline as P
case=sys.argv[1]
cases={'public':('environment/study','environment/config.json','environment','tests/golden/public_run.json'),
       'hidden':('tests/study_hidden','tests/hidden_config.json','tests','tests/golden/hidden_run.json'),
       'hidden2':('tests/study_hidden2','tests/hidden2_config.json','tests','tests/golden/hidden2_run.json'),
       'hidden3':('tests/study_hidden3','tests/hidden3_config.json','tests','tests/golden/hidden3_run.json')}
folder,config,base,expect=cases[case]
co=json.loads((R/folder/'cohort-manifest.json').read_text());plan=json.loads((R/config).read_text())
for item in co['sources']+[co['target']]:
 for name in ('csv','dictionary'):item[name]=str((R/base/item[name]).resolve())
t=time.time();oracle=P.compute({'op':'run','cohorts':co,'config':plan,'workers':int(os.getenv('WORKERS','1'))});print('oracle time',round(time.time()-t,2),flush=True)
ind=json.loads((R/expect).read_text())
maxdiffs={};mismatches=[]
def compare(a,b,path='root'):
 if type(a)==dict and type(b)==dict:
  if set(a)!=set(b):mismatches.append([path,'key set',list(set(a)^set(b))]);return
  for k in a:compare(a[k],b[k],path+'.'+k)
 elif type(a)==list and type(b)==list:
  if len(a)!=len(b):mismatches.append([path,'length',len(a),len(b)]);return
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'[{i}]')
 elif type(a) in (int,float) and type(b) in (int,float):
  k=path.split('.')[1].split('[')[0];diff=abs(a-b)
  if diff>maxdiffs.get(k,[-1])[0]:maxdiffs[k]=[diff,path,a,b]
 elif a!=b:mismatches.append([path,a,b])
compare(oracle,ind)
print('case',case,'policy',oracle['policy']['id'],ind['policy']['id'],'value',oracle['value']['estimate'],ind['value']['estimate'],'maxdiffs',json.dumps(maxdiffs),'mismatches',mismatches[:50],flush=True)
if mismatches:sys.exit(2)
out=R/'authoring/evidence'/f'cross-implementation-{case}.json'
out.write_text(json.dumps({'case':case,'numeric_max_by_section':maxdiffs,'discrete_mismatches':mismatches,'oracle_value':oracle['value'],'independent_value':ind['value'],'oracle_policy':oracle['policy']['id'],'independent_policy':ind['policy']['id'],'execution_seconds':time.time()-t},indent=2)+'\n')
