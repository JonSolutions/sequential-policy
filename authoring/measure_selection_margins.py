#!/usr/bin/env python3
"""Measure objective-gap margins across ordinary and pair-excluded nuisance worlds."""
from pathlib import Path
import json,sys,time,os
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'solution/pipeline.py').read_text()
needle="best=min(x[0] for x in finite);eligible_choices="
replacement="ranks=sorted({x[0] for x in finite});res.setdefault('_validation_gap',{})[kind]=(ranks[1]-ranks[0] if len(ranks)>1 else float('inf'));best=min(x[0] for x in finite);eligible_choices="
assert needle in s
scope={'__name__':'margin_calibration','__file__':str(ROOT/'solution/pipeline.py')}
exec(compile(s.replace(needle,replacement),str(ROOT/'solution/pipeline.py'),'exec'),scope)
for label,folder,cf in [
 ('public','environment/study','environment/config.json'),
 ('hidden2','tests/study_hidden2','tests/hidden2_config.json'),
 ('hidden','tests/study_hidden','tests/hidden_config.json'),
 ('hidden3','tests/study_hidden3','tests/hidden3_config.json')]:
 start=time.monotonic();cfg=json.loads((ROOT/cf).read_text());m=json.loads((ROOT/folder/'cohort-manifest.json').read_text());F=cfg['folds'];values=[]
 for si,desc in enumerate(m['sources']):
  rows=scope['resolve_cohort']({**desc,'csv':str(ROOT/('environment' if label=='public' else 'tests')/desc['csv'])})
  d=scope['source_data'](desc,rows,cfg,str(ROOT/('environment' if label=='public' else 'tests')/desc['dictionary']))
  excluded=[(f,) for f in range(F)]+([(f,h) for f in range(F) for h in range(f+1,F)] if cfg['selection']['honest'] else [])
  for e in excluded:
   fit=scope['fit_world_task']((d,e,cfg))
   for kind,gap in fit['_validation_gap'].items():values.append({'site':desc['site_id'],'excluded_folds':list(e),'nuisance':kind,'gap':float(gap)})
  print('fit',label,si+1,'/',len(m['sources']),'elapsed',round(time.monotonic()-start,2),file=sys.stderr,flush=True)
 out={'case':label,'world_nuisance_cells':len(values),'smallest_validation_loss_margin':min(values,key=lambda a:a['gap']),
      'cells_below_1e-8':sum(x['gap']<1e-8 for x in values),'cells_below_1e-6':sum(x['gap']<1e-6 for x in values),
      'all_finite':all(x['gap']<float('inf') for x in values),'seconds':round(time.monotonic()-start,3)}
 dest=ROOT/'authoring/evidence'/f'cv-margins-{label}.json';dest.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print('MARGINS',json.dumps(out,sort_keys=True),flush=True)
