#!/usr/bin/env python3
"""Independent optimizer check at the smallest nuisance-selection margin."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
ref=module('ref',ROOT/'solution/pipeline.py');ind=module('ind',ROOT/'authoring/independent_analysis.py')
case='hidden3';folder=ROOT/'tests/study_hidden3';cfg=json.loads((ROOT/'tests/hidden3_config.json').read_text());desc=json.loads((folder/'cohort-manifest.json').read_text())['sources'][0]
desc={**desc,'csv':str(ROOT/'tests'/desc['csv']),'dictionary':str(ROOT/'tests'/desc['dictionary'])}
raw=ref.resolve_cohort(desc);a=ref.source_data(desc,raw,cfg,desc['dictionary']);b=ind.ingest(desc,cfg)
kind='e3';excluded={0};Z,names,y,eligible=next((Z,n,y,m) for k,Z,n,y,m in ref.nuisance_defs(a,cfg) if k==kind)
Zi,names_i,yi,eligible_i=ind.regression_spec(b,cfg,kind)
assert np.allclose(Z,Zi) and names==names_i and np.array_equal(y,yi)
assert np.array_equal(eligible,eligible_i) and np.array_equal(a['fold'],b.fold)
world=~np.isin(a['fold'],list(excluded));base=world&eligible
results=[]
for spec in cfg['nuisance_basis_grid']:
 qs=spec['hinge_quantiles'];basis=spec['id']
 for lam in sorted(cfg['ridge_grid']):
  sr=si=0.;nr=ni=0
  for h in sorted(set(a['fold'][base])):
   tr=base&(a['fold']!=h);va=base&(a['fold']==h)
   knots=ref.learn_knots(Z[tr],names,cfg,qs);dim=ref.apply_basis(Z[tr],names,knots).shape[1]
   if tr.sum()<max(8,dim+2) or not va.any():continue
   rr=ref.fit_basis_model(kind,Z[tr],y[tr],lam,names,cfg,basis,qs)
   ss=ind.train_regressor(Z[tr],names,y[tr],kind,lam,basis,qs,cfg)
   r,n=ref.loss(kind,y[va],ref.predict_model(kind,Z[va],names,rr))
   r2=ind.loss_total(y[va],ind.predict(Z[va],names,ss,kind,cfg),kind)
   sr+=r;si+=r2;nr+=n;ni+=va.sum()
  if nr:
   results.append({'basis':basis,'lambda':float(lam),'reference_loss':sr/nr,'independent_loss':si/ni,'abs_diff':abs(sr/nr-si/ni)})
reference_rank=sorted(results,key=lambda a:a['reference_loss']);independent_rank=sorted(results,key=lambda a:a['independent_loss']);margin=reference_rank[1]['reference_loss']-reference_rank[0]['reference_loss'];max_diff=max(v['abs_diff'] for v in results)
summary={'case':case,'site':'site_0','excluded_fold':[0],'nuisance':kind,'selection_margin':margin,'maximum_per_candidate_optimizer_loss_disagreement':max_diff,'margin_over_numeric_disagreement':margin/max_diff,'reference_winner':{k:reference_rank[0][k] for k in ('basis','lambda')},'independent_winner':{k:independent_rank[0][k] for k in ('basis','lambda')},'candidate_loss_pairs':results}
assert (reference_rank[0]['basis'],reference_rank[0]['lambda'])==(independent_rank[0]['basis'],independent_rank[0]['lambda'])
out=ROOT/'authoring/evidence/cv-boundary-calibration.json';out.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print('BORDERLINE_CALIBRATION',json.dumps({k:v for k,v in summary.items() if k!='candidate_loss_pairs'},sort_keys=True))
