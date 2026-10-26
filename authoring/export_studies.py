#!/usr/bin/env python3
"""Export synthetic longitudinal draws as frozen per-clinic CSV/codebook releases.

Run after authoring/generate.py. Input JSON fleets and SQLite layouts are generator
intermediates only; the participant and sealed verifier receive ordinary study
releases. No estimator or result from either statistical implementation is used.
"""
import csv,hashlib,json,sqlite3,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CASES=[('public','environment/fleet','environment/catalog.sqlite','environment','environment/config.json'),
       ('hidden','tests/fleet_hidden','tests/catalog_hidden.sqlite','tests','tests/hidden_config.json'),
       ('hidden2','tests/fleet_hidden2','tests/catalog_hidden2.sqlite','tests','tests/hidden2_config.json'),
       ('hidden3','tests/fleet_hidden3','tests/catalog_hidden3.sqlite','tests','tests/hidden3_config.json')]

def produce(label,src,catalog,base,config):
    files=[json.loads(p.read_text()) for p in sorted((ROOT/src).glob('*.json'))]
    common=set(files[0]['manifest']['available_revisions'])
    for obj in files[1:]:common.intersection_update(obj['manifest']['available_revisions'])
    release=max(int(x) for x in common)
    cfg=json.loads((ROOT/config).read_text())
    cfg['data_release']=release;cfg.pop('common_revision_rule',None)
    (ROOT/config).write_text(json.dumps(cfg,indent=2)+'\n')
    db=sqlite3.connect(ROOT/catalog)
    fields=[{'schema_id':sid,'role':role,'stage':int(stage),'canonical':canonical,'wire':wire,'scale':scale,'offset':offset,
             'value_map':json.loads(mapping) if mapping else None,'missing_sentinel':missing,'ordinal':int(ordinal)}
             for sid,role,stage,canonical,wire,scale,offset,mapping,missing,ordinal in
             db.execute('select schema_id,role,stage,canonical,wire,scale,offset,value_map,missing_sentinel,ordinal from fields')]
    db.close()
    out=ROOT/base/('study' if label=='public' else 'study_'+label)
    out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for obj in files:
        m=obj['manifest'];rows=obj['revisions'][str(release)];name=m['site_id'];schema=m['schema_id']
        cols=list(rows[0])+sorted({k for row in rows for k in row}-set(rows[0]))
        p=out/(name+'.csv')
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader()
            w.writerows([{k:('true' if v else 'false') if isinstance(v,bool) else ('' if v is None else v) for k,v in row.items()} for row in rows])
        d=out/(name+'.dictionary.json')
        d.write_text(json.dumps({'schema_id':schema,'fields':[f for f in fields if f['schema_id']==schema]},indent=2)+'\n')
        manifest.append({'site_id':name,'schema_id':schema,'csv':str(p.relative_to(ROOT/base)),
                         'dictionary':str(d.relative_to(ROOT/base)),'rows':len(rows)})
    spec={'data_release':release,'sources':[m for m in manifest if m['site_id']!='target'],
          'target':next(m for m in manifest if m['site_id']=='target')}
    (out/'cohort-manifest.json').write_text(json.dumps(spec,indent=2)+'\n')
    if label=='public':shutil.copy2(out/'cohort-manifest.json',ROOT/'environment/cohort-manifest.json')
    return {'release':release,'source_sites':len(spec['sources']),'target_n':spec['target']['rows'],
            'source_n':sum(s['rows'] for s in spec['sources'])}

def main():
    summary={item[0]:produce(*item) for item in CASES}
    # Only the offline CSV/codebook studies enter the submitted task. The old
    # JSON fleets and SQLite outputs were an intermediate part of simulation.
    for folder in ['environment/fleet','tests/fleet_public','tests/fleet_hidden','tests/fleet_hidden2','tests/fleet_hidden3']:
        shutil.rmtree(ROOT/folder,ignore_errors=True)
    for name in ['environment/catalog.sqlite','environment/services.json','environment/serve_fleet.py',
                 'tests/catalog_public.sqlite','tests/catalog_hidden.sqlite','tests/catalog_hidden2.sqlite',
                 'tests/catalog_hidden3.sqlite','tests/fleet_server.py']:
        (ROOT/name).unlink(missing_ok=True)
    prov=ROOT/'authoring/provenance/generation.json'
    old=json.loads(prov.read_text()) if prov.exists() else {}
    old['release_summary']=summary
    old['data_kind']='disclosed_seeded_synthetic'
    old['data_exports']='per-site CSVs and JSON data dictionaries; generated without solution or verifier'
    old['finite_sample_comparator']='authoring/independent_analysis.py (SciPy/BFGS, independent implementation)'
    digest={}
    for case,*_ in CASES:
        base=ROOT/('environment/study' if case=='public' else 'tests/study_'+case)
        for file in sorted(base.glob('*')):
            digest[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
    old['released_file_sha256']=digest
    prov.write_text(json.dumps(old,indent=2,sort_keys=True)+'\n')
    print('exported',json.dumps(summary,sort_keys=True),'files',len(digest))
if __name__=='__main__':main()
