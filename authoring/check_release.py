#!/usr/bin/env python3
"""Deterministic structural release audit for the source tree or packaged ZIP."""
import ast, json, re, stat, sys, tomllib, zipfile
from pathlib import Path

REQUIRED_SUFFIX='You have 10800 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.'
REQUIRED={'instruction.md','task.toml','README.md','environment/Dockerfile','environment/SPEC.md','environment/config.json','environment/cohort-manifest.json','solution/solve.sh','solution/pipeline.py','tests/Dockerfile','tests/test.sh','tests/test_outputs.py'}
ALLOWED={'instruction.md','task.toml','README.md','environment','solution','tests','authoring'}
BAD_PARTS={'__pycache__','.pytest_cache','.coverage','.DS_Store','Thumbs.db','.mypy_cache','.ruff_cache','test-results'}
BAD_SUFFIXES={'.pyc','.pyo','.log','.swp','.tmp','.zip'}

def check(entries):
    n=len(entries)
    assert REQUIRED<=entries.keys(),f'missing: {sorted(REQUIRED-entries.keys())}'
    assert all(name.split('/')[0] in ALLOWED for name in entries),'unapproved root entry'
    assert all(not ({*Path(n).parts}&BAD_PARTS) for n in entries),'cache or temporary entry'
    assert all(Path(name).suffix not in BAD_SUFFIXES for name in entries),'generated output/archives'
    assert all(not name.startswith('/') and '..' not in Path(name).parts for name in entries),'unsafe archive path'
    assert entries['instruction.md'].endswith((REQUIRED_SUFFIX+'\n').encode())
    assert entries['instruction.md'][:-len(REQUIRED_SUFFIX+'\n')].endswith(b'\n\n'),'suffix not own paragraph'
    assert not entries['instruction.md'].endswith((REQUIRED_SUFFIX+'\n\n').encode())
    assert ('kep'+'ler').encode() not in b'\n'.join(entries.values()).lower(),'blocked internal term'
    assert ('harbor'+'-canary').encode() not in b'\n'.join(entries.values()).lower(),'canary marker'
    t=tomllib.loads(entries['task.toml'].decode());assert t['schema_version']=='1.4'
    slug=t['task']['name']
    components=slug.split('/')
    assert len(components)==2 and components[0] and components[1]=='sequential-policy-audit','bad task name'
    assert len(components[1].split('-'))==3,'task slug needs three words'
    org_prefix=components[0]+'/'
    assert entries['task.toml'].decode().count(org_prefix)==1,'org prefix not exactly once'
    assert all(components[0].encode() not in data.lower() for entry,data in entries.items() if entry!='task.toml'),'organization identifier outside mandatory metadata'
    assert len(t['artifacts'])==7 and all(x.startswith('/app/output/') for x in t['artifacts'])
    md=t['metadata'];mand=['author_name','author_email','author_organization','author_profile','conflicts_of_interest','domain','field','subfield','category','subcategory','tags','expert_time_estimate_hours','relevant_experience','difficulty_explanation','solution_explanation','verification_explanation']
    assert all(md.get(k) for k in mand),'metadata missing'
    assert md['category']=='Science' and md['field']=='statistics' and md['domain']=='mathematical-sciences'
    assert t['task']['authors'][0]['name']==md['author_name'];assert t['task']['authors'][0]['email']==md['author_email']
    assert 3600<=t['agent']['timeout_sec']<=28800;assert t['agent']['timeout_sec']==10800
    assert t['verifier']['environment_mode']=='separate';assert t['verifier']['environment']['network_mode']=='no-network'
    assert t['environment']['network_mode']=='public' and t['environment']['cpus'] in (1,2,4,8,16)
    assert t['environment']['memory_mb'] in (1024,2048,4096,8192,16384)
    assert t['environment']['storage_mb']<=40960 and t['environment']['gpus']==0
    assert all('allow_'+'internet' not in x for x in (t['environment'],t['verifier']['environment']))
    assert set(('## Difficulty','## Reference solution','## Verification'))<={x.strip() for x in entries['README.md'].decode().splitlines()}
    for name,data in entries.items():
        if name.endswith('.py'):ast.parse(data,filename=name)
        if name.endswith('.json'):json.loads(data)
        if name.endswith('.sh'):assert data.startswith(b'#!/bin/sh') or data.startswith(b'#!/bin/bash')
    assert entries['tests/test.sh'].startswith(b'#!/bin/sh');assert b'/logs/verifier/reward.txt' in entries['tests/test.sh']
    for name in ['environment/Dockerfile','tests/Dockerfile']:
        s=entries[name].decode();assert 'FROM --platform=' not in s
        assert all(re.search(r'(?<!\w)'+x+r'==[\w.]+',s) for x in ('numpy','scipy'))
    v=entries['tests/Dockerfile'].decode();assert 'pytest==8.4.1' in v and 'pytest-json-ctrf==0.3.5' in v
    assert 'apt-get update' in v and 'rm -rf /var/lib/apt/lists' in v
    assert not any((b'/tests/' in data or b'/solution/' in data) for name,data in entries.items() if name.startswith('environment/') and not name.endswith('.csv'))
    print(f'PASS files={n}; required={len(REQUIRED)}; python={sum(x.endswith(".py") for x in entries)}; json={sum(x.endswith(".json") for x in entries)}')
    print('PASS metadata, schema, canonical name, seven declared artifacts, exact suffix, no blocked terms or canaries')
    print('PASS parser AST/JSON/TOML, separate verifier/network, pinned packages, allowed root, no cache/stray files')

if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            bad=z.testzip();assert bad is None, f'ZIP CRC failure {bad}'
            entries={x.filename:z.read(x) for x in z.infolist() if not x.is_dir()}
        check(entries);print('PASS ZIP CRC integrity')
    else:check({x.relative_to(p).as_posix():x.read_bytes() for x in p.rglob('*') if x.is_file()})
