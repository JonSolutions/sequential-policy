"""Black-box reproducibility checks; no import of the submitted executable."""
import copy,csv,json,os,resource,shutil,subprocess,sys,tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parent
PROGRAM=Path(os.environ.get('SUBMITTED_PROGRAM','/opt/agent-submission/pipeline.py'))
OUTPUT=Path(os.environ.get('SUBMITTED_OUTPUT','/app/output'))
STAGING=Path(os.environ.get('STAGING_DIRECTORY','/run/verifier-io'))
CASES={
    'public':('study','public_config.json','golden/public_run.json'),
    'hidden':('study_hidden','hidden_config.json','golden/hidden_run.json'),
    'hidden2':('study_hidden2','hidden2_config.json','golden/hidden2_run.json'),
    'hidden3':('study_hidden3','hidden3_config.json','golden/hidden3_run.json'),
}


def reference(case):
    return json.loads((ROOT/CASES[case][2]).read_text())


def stage(case):
    folder,config,_=CASES[case]
    location=Path(tempfile.mkdtemp(prefix='audit-',dir=STAGING))
    shutil.copy2(ROOT/config,location/'analysis.json')
    cohort=json.loads((ROOT/folder/'cohort-manifest.json').read_text())
    for idx,desc in enumerate(cohort['sources']+[cohort['target']]):
        for ext,key in (('csv','csv'),('dictionary.json','dictionary')):
            old=ROOT/desc[key];new=location/f'study-{idx}.{ext}'
            shutil.copy2(old,new);new.chmod(0o444);desc[key]=str(new)
    plan=json.loads((location/'analysis.json').read_text())
    location.chmod(0o755)
    return location,cohort,plan


def restricted():
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_NPROC,(64,64))
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*1024**2,16*1024**2))
    if os.geteuid()==0:
        os.setgroups([]);os.setgid(10001);os.setuid(10001)


def execute(case,workers=1,op='run',flip_sources=False,flip_candidates=False,mutate=None):
    location,cohort,plan=stage(case)
    try:
        if flip_sources:cohort['sources'].reverse()
        if flip_candidates:plan['policy_candidates'].reverse()
        if mutate:mutate(location,cohort,plan)
        payload={'op':op,'cohorts':cohort,'config':plan,'workers':workers}
        env={'PATH':os.environ.get('PATH','/usr/local/bin:/usr/bin:/bin'), 'HOME':'/tmp/sequential-agent',
             'TMPDIR':'/tmp/sequential-agent','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1',
             'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        command=[sys.executable,'-B',str(PROGRAM)]
        run=subprocess.run(command,input=json.dumps(payload),text=True,capture_output=True,
            cwd='/tmp/sequential-agent',env=env,timeout=1800,preexec_fn=restricted)
        assert run.returncode==0, f'candidate failed with exit={run.returncode}: {run.stderr[-1600:]}'
        assert len(run.stdout.encode())<=16*1024**2, 'output exceeds size limit'
        try:value=json.loads(run.stdout)
        except Exception as exc:raise AssertionError(f'candidate did not return JSON: {run.stdout[:160]!r}') from exc
        return value
    finally:
        shutil.rmtree(location,ignore_errors=True)


def recursive(got,want,path='root'):
    if isinstance(want,dict):
        assert isinstance(got,dict),(path,'expected object')
        assert set(got)==set(want),(path,'key mismatch',set(got)^set(want))
        for k,v in want.items():recursive(got[k],v,path+'.'+k)
    elif isinstance(want,list):
        assert isinstance(got,list) and len(got)==len(want),(path,'array shape mismatch')
        for i,(g,w) in enumerate(zip(got,want)):recursive(g,w,path+f'[{i}]')
    elif isinstance(want,(int,float)) and not isinstance(want,bool):
        assert type(got) in (int,float) and np.isfinite(got),(path,'finite numeric required')
        if 'coef' in path or '.knots[' in path or 'balance_lambda' in path:
            atol,rtol=7e-4,7e-5
        elif path.startswith('root.policy'):
            atol,rtol=1.2e-4,7e-6
        else:atol,rtol=6e-5,6e-6
        if any(x in path for x in ('data_release','source_rows','target_rows','features','folds','stages','clusters','candidates','reps','evaluated_candidates','feasible_candidates','state_dimensions')):
            assert got==want,(path,got,want)
        else:assert abs(got-want)<=atol+rtol*abs(want),(path,got,want)
    else:assert got==want,(path,got,want)


def compare_report(output,expect,source_order=None):
    expected=copy.deepcopy(expect)
    if source_order is not None:
        perm={x['site_id']:x for x in expected['model']['sites']}
        expected['model']['sites']=[perm[s] for s in source_order]
        expected['audit']['source_sites']=list(source_order)
        schema={x['site_id']:x['schema_id'] for x in expected['model']['sites']}
        expected['audit']['source_schemas']=[schema[s] for s in source_order]
    recursive(output,expected)


def test_01_all_required_artifacts_and_json_schemas():
    needed=['pipeline.py','model.json','value.json','bootstrap.json','sensitivity.json','policy.json','audit.json']
    for name in needed:
        p=OUTPUT/name
        assert p.is_file() and not p.is_symlink() and p.stat().st_size<=16*1024**2
    assert PROGRAM.is_file()
    for name in needed[1:]:
        content=json.loads((OUTPUT/name).read_text())
        recursive(content,reference('public')[name.removesuffix('.json')])

@lru_cache(None)
def public_result():return execute('public',1)


def test_02_public_recompute():compare_report(public_result(),reference('public'))


def test_03_public_workers_four():
    output=execute('public',4)
    compare_report(output,reference('public'))
    assert json.dumps(output,sort_keys=True)==json.dumps(public_result(),sort_keys=True)


def test_04_public_source_and_candidate_order():
    output=execute('public',2,flip_sources=True,flip_candidates=True)
    expected=reference('public');compare_report(output,expected,list(reversed(expected['audit']['source_sites'])))
    recursive(output['value'],public_result()['value'],'root.value')


def test_05_projection_operations():
    for op in ('value','sensitivity','policy'):
        output=execute('public',3,op)
        recursive(output,reference('public')[op])

@lru_cache(None)
def hidden_result():return execute('hidden',4)


def test_06_hidden_five_stage_all_reports():compare_report(hidden_result(),reference('hidden'))


def test_07_hidden_honest_selection_differs_from_deployment():
    val=hidden_result();expect=reference('hidden')
    assert val['audit']['honest_selection'] is True
    assert val['audit']['stages']==5
    assert len({x['id'] for x in val['audit']['selection_ids']})>=3
    assert abs(val['policy']['value']-val['value']['estimate'])>0.5
    recursive(val['audit']['selection_ids'],expect['audit']['selection_ids'])


def test_08_hidden_two_stage_nonhonest_full():
    output=execute('hidden2',2);compare_report(output,reference('hidden2'))
    assert output['audit']['honest_selection'] is False
    assert abs(output['value']['estimate']-output['policy']['value'])<1e-9


def test_09_hidden_four_stage_sixfold_full():
    output=execute('hidden3',4);compare_report(output,reference('hidden3'))
    assert output['audit']['folds']==6 and output['audit']['state_dimensions']==[1,3,2]


def test_10_world_local_basis_and_observation_models():
    output=hidden_result();kinds=set()
    knots=[]
    for site in output['model']['sites']:
        for world in site['fold_models']:
            for k,model in world.items():
                if not isinstance(model,dict) or 'coef' not in model:continue
                kinds.add(k)
                if model['basis']=='hinge':knots.append(tuple(round(x['value'],6) for x in model['knots']))
    assert {'q','e0','e1','e2','e3','e4','c1','c2','c3','c4','c5'}<=kinds
    assert len(set(knots))>=5
    assert any('raw' in v and 'hinge' in v for v in output['audit']['selected_basis_counts'].values())


def test_11_hidden_source_order_invariance():
    result=execute('hidden',2,flip_sources=True)
    compare_report(result,reference('hidden'),list(reversed(reference('hidden')['audit']['source_sites'])))


def test_12_hidden2_candidate_and_site_order_invariance():
    result=execute('hidden2',1,flip_sources=True,flip_candidates=True)
    compare_report(result,reference('hidden2'),list(reversed(reference('hidden2')['audit']['source_sites'])))


def recode_first_numeric_feature(location,cohort,plan):
    # Keep canonical data unchanged while modifying the first source's physical CSV
    # and independently updating its codebook.
    entry=cohort['sources'][0];dictionary=json.loads(Path(entry['dictionary']).read_text())
    field=next(f for f in dictionary['fields'] if f['role']=='feature' and f['canonical']==plan['feature_order'][0])
    original_scale=field['scale'];original_offset=field['offset'];key=field['wire']
    field['scale']=original_scale/2.;field['offset']=original_offset-1.5
    path=Path(entry['csv']);rows=list(csv.DictReader(open(path,newline='')))
    for row in rows:
        if row[key] not in ('',None):row[key]=str(2*float(row[key])+3/original_scale)
    path.chmod(0o644)
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    path.chmod(0o444)
    Path(entry['dictionary']).chmod(0o644)
    Path(entry['dictionary']).write_text(json.dumps(dictionary))
    Path(entry['dictionary']).chmod(0o444)


def test_13_hidden2_independent_codebook_reencoding():
    # This perturbation must preserve canonical x exactly.
    output=execute('hidden2',1,mutate=recode_first_numeric_feature)
    compare_report(output,reference('hidden2'))
