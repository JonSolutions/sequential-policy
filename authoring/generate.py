#!/usr/bin/env python3
import json, sqlite3, hashlib, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ENC = [
    ({'C':0,'T':1}, lambda a:'T' if a else 'C'),
    ({'0':0,'1':1}, lambda a:int(a)),
    ({'no':0,'yes':1}, lambda a:'yes' if a else 'no'),
    ({'false':0,'true':1}, lambda a:bool(a)),
    ({'N':0,'Y':1}, lambda a:'Y' if a else 'N'),
]
RESP = [
    ({'miss':0,'seen':1}, lambda a:'seen' if a else 'miss'),
    ({'0':0,'1':1}, lambda a:int(a)),
    ({'false':0,'true':1}, lambda a:bool(a)),
    ({'M':0,'O':1}, lambda a:'O' if a else 'M'),
    ({'N':0,'Y':1}, lambda a:'Y' if a else 'N'),
]


def sig(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))


def state_names(state_counts):
    out=[]
    for t,m in enumerate(state_counts, start=1):
        out.append([f'l{t}_{j}' for j in range(m)])
    return out


def schema_fields(rng, schema_id, p, T, state_counts, site, target=False):
    rows=[]
    order=list(range(p)); rng.shuffle(order)
    scales=[0.5,0.8,1.0,1.25,1.6,2.0]; offsets=[-1.1,-0.4,0.0,0.55,1.2]
    for ordj,k in enumerate(order):
        rows.append(dict(schema_id=schema_id, role='feature', stage=-1, canonical=f'x{k}', wire=f'f_{site}_{ordj}_{chr(97+ordj%26)}', scale=float(rng.choice(scales)), offset=float(rng.choice(offsets)), value_map=None, missing_sentinel=None, ordinal=ordj))
    rows.append(dict(schema_id=schema_id,role='id',stage=-1,canonical='id',wire=f'id_{site}',scale=None,offset=None,value_map=None,missing_sentinel=None,ordinal=0))
    if target:
        rows.append(dict(schema_id=schema_id,role='group',stage=-1,canonical='group',wire=f'group_{site}',scale=None,offset=None,value_map=None,missing_sentinel=None,ordinal=0))
        return rows
    rows.append(dict(schema_id=schema_id,role='cluster',stage=-1,canonical='cluster',wire=f'cluster_{site}',scale=None,offset=None,value_map=None,missing_sentinel=None,ordinal=0))
    rows.append(dict(schema_id=schema_id,role='fold',stage=-1,canonical='fold',wire=f'fold_{site}',scale=None,offset=None,value_map=None,missing_sentinel=None,ordinal=0))
    sn=state_names(state_counts)
    for t in range(T):
        mp,_ = ENC[(site+t)%len(ENC)]
        rows.append(dict(schema_id=schema_id,role='action',stage=t,canonical=f'a{t}',wire=f'a{t}_{site}_{chr(97+t%26)}',scale=None,offset=None,value_map=json.dumps(mp,separators=(',',':')),missing_sentinel=None,ordinal=t))
        if t<T-1:
            for j,name in enumerate(sn[t]):
                sent = -7777.0 if (site+t+j)%3==1 else None
                rows.append(dict(schema_id=schema_id,role='state',stage=t+1,canonical=name,wire=f'{name}_{site}_{chr(107+(t+j)%16)}',scale=float(rng.choice([0.7,0.9,1.1,1.35])),offset=float(rng.choice([-0.6,0.0,0.5])),value_map=None,missing_sentinel=sent,ordinal=j))
        rmp,_ = RESP[(site+t)%len(RESP)]
        rows.append(dict(schema_id=schema_id,role='response',stage=t+1,canonical=f'r{t+1}',wire=f'r{t+1}_{site}_{chr(114+t%8)}',scale=None,offset=None,value_map=json.dumps(rmp,separators=(',',':')),missing_sentinel=None,ordinal=t))
    rows.append(dict(schema_id=schema_id,role='outcome',stage=T,canonical='y',wire=f'y_{site}',scale=None,offset=None,value_map=None,missing_sentinel=(-9999.0 if site%2 else None),ordinal=0))
    return rows


def write_catalog(path, schema_rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): path.unlink()
    con=sqlite3.connect(path)
    con.executescript('''
      CREATE TABLE fields(
        schema_id TEXT NOT NULL,
        role TEXT NOT NULL,
        stage INTEGER NOT NULL,
        canonical TEXT NOT NULL,
        wire TEXT NOT NULL,
        scale REAL,
        offset REAL,
        value_map TEXT,
        missing_sentinel REAL,
        ordinal INTEGER NOT NULL,
        PRIMARY KEY(schema_id,role,stage,canonical)
      );
      CREATE INDEX idx_fields_schema ON fields(schema_id,role,stage,ordinal);
      CREATE TABLE schema_notes(schema_id TEXT PRIMARY KEY, note TEXT NOT NULL);
    ''')
    con.executemany('INSERT INTO fields VALUES(:schema_id,:role,:stage,:canonical,:wire,:scale,:offset,:value_map,:missing_sentinel,:ordinal)', schema_rows)
    ids=sorted({r['schema_id'] for r in schema_rows})
    con.executemany('INSERT INTO schema_notes VALUES(?,?)',[(x,'canonical registry; field rows are authoritative') for x in ids])
    con.commit(); con.close()


def fmap(rows, role, stage=None):
    out=[r for r in rows if r['role']==role and (stage is None or r['stage']==stage)]
    return sorted(out,key=lambda r:(r['ordinal'],r['canonical']))


def encode_value(canon, rec):
    return float((canon-float(rec['offset']))/float(rec['scale']))


def make_hist_vec(x,A,L,t):
    vals=list(x)
    for j in range(t):
        vals.append(float(A[j])); vals.extend(map(float,L[j]))
    return np.asarray(vals,float)


def gen_source(seed, site, n, p, T, state_counts, folds, revisions, rev_center, leak_strength, selection_strength, censor_strength):
    rng=np.random.default_rng(seed+1009*site+17*T)
    schema_id=f'schema_s{site}_t{T}_{hashlib.sha1((str(seed)+str(state_counts)).encode()).hexdigest()[:7]}'
    fields=schema_fields(rng,schema_id,p,T,state_counts,site,False)
    idf=fmap(fields,'id')[0]; cf=fmap(fields,'cluster')[0]; ff=fmap(fields,'fold')[0]
    feats={r['canonical']:r for r in fmap(fields,'feature')}
    acts={r['stage']:r for r in fmap(fields,'action')}
    states={s:{r['canonical']:r for r in fmap(fields,'state',s)} for s in range(1,T)}
    resps={s:fmap(fields,'response',s)[0] for s in range(1,T+1)}
    yf=fmap(fields,'outcome')[0]
    encoders={t:ENC[(site+t)%len(ENC)][1] for t in range(T)}
    renc={s:RESP[(site+s-1)%len(RESP)][1] for s in range(1,T+1)}
    manifest={'kind':'source','site_id':f'site_{site}','schema_id':schema_id,'available_revisions':revisions,'n_by_revision':{},'page_size':int(11+3*site),'start_cursor':f'root token {site} / ?', 'stages':T,'lease_path':'/snapshot/open'}
    revs={}; cluster_size=4 if n%4==0 else 5; sn=state_names(state_counts)
    for rev in revisions:
        rr=np.random.default_rng(seed+1009*site+31*rev+T*101)
        shift=(rev-rev_center)/100.0; rows=[]
        for i in range(n):
            cluster=i//cluster_size; fold=cluster%folds; fc=fold-(folds-1)/2
            x=rr.normal(0,1,p)+0.10*site+0.07*shift
            x[-1]=0.88*fc+rr.normal(0,0.38)
            A=[0]*T; L=[np.zeros(m,float) for m in state_counts]; R=[1]+[0]*T
            prev_a=0; prev_summary=0.0
            for t in range(T):
                if R[t]!=1: break
                eta=(-0.25+0.30*x[t%p]-0.21*x[(t+1)%p]+0.12*x[(t+2)%p]
                     +(0.38*prev_summary if t else 0.0)-(0.20*prev_a if t else 0.0)
                     +0.04*site+0.025*t+0.07*np.sin(x[(t+3)%p])
                     +0.55*np.maximum(0.0,x[t%p]-0.35)-0.42*np.maximum(0.0,-0.55-x[(t+1)%p])
                     +(0.32*np.maximum(0.0,prev_summary-0.20) if t else 0.0))
                a=int(rr.random()<sig(eta)); A[t]=a
                # monotone next-visit/terminal observation process; deliberately nonlinear and action dependent
                obs_eta=(2.35+0.14*x[0]-0.12*abs(prev_summary)-0.08*x[(t+1)%p]**2+0.14*a
                         -0.015*site-0.03*t + censor_strength*(0.14*np.sin(x[-1]+0.6*a+0.3*fc)
                         -0.48*np.maximum(0.0,x[0]-0.25)+0.38*np.maximum(0.0,-0.45-x[(t+2)%p])
                         -(0.28*np.maximum(0.0,prev_summary-0.15) if t else 0.0)))
                R[t+1]=int(rr.random()<sig(obs_eta))
                if t<T-1 and R[t+1]:
                    vals=[]
                    for j in range(state_counts[t]):
                        base=(0.22*x[(t+j+1)%p]-0.16*x[(t+2*j+3)%p]+0.41*prev_summary+0.58*a
                              +0.13*prev_a+0.06*j+0.06*site+0.05*shift)
                        # state dimensions are correlated but not duplicates
                        l=base+0.12*np.tanh(x[-1]*(j+1))+rr.normal(0,0.58+0.05*j)
                        vals.append(float(l))
                    L[t]=np.asarray(vals,float); prev_summary=float(np.mean(vals))
                prev_a=a
            # outcome only observed for terminal response; true Y exists structurally for all rows
            y=(0.18+0.20*x[0]-0.16*x[1%p]+0.10*x[2%p]+0.06*np.sin(x[3%p])
               +0.44*np.maximum(0.0,x[0]-0.30)-0.36*np.maximum(0.0,-0.50-x[1%p]))
            for t,a in enumerate(A):
                st=float(np.mean(L[t-1])) if t>0 and len(L[t-1]) else x[(t+2)%p]
                y += a*(0.30+0.12*(t+1)+0.13*x[(t+1)%p]-0.18*st
                        +0.34*np.maximum(0.0,x[(t+1)%p]-0.25)-0.29*np.maximum(0.0,st-0.20))
                if t>0:y += 0.10*A[t-1]*a
            # provenance and honest-selection discriminator. It is intentionally outside the linear nuisance basis.
            y += leak_strength*(0.24*fc*fc+0.08*fc*x[-1])
            if T>=2:
                y += selection_strength*(0.18*fc*np.tanh(x[0]-0.5*x[1%p])*(2*A[-1]-1)
                                         +0.11*np.sin(1.3*fc+x[-1])*(2*A[max(0,T-2)]-1))
            y += 0.05*site+0.04*shift+rr.normal(0,0.70)
            row={idf['wire']:f's{site}_r{rev}_{i:05d}',cf['wire']:f'c{cluster:04d}',ff['wire']:int(fold)}
            for k in range(p):row[feats[f'x{k}']['wire']]=encode_value(x[k],feats[f'x{k}'])
            for t in range(T):
                row[acts[t]['wire']]=encoders[t](A[t])
                row[resps[t+1]['wire']]=renc[t+1](R[t+1])
                if t<T-1:
                    for name,val in zip(sn[t],L[t]):
                        rec=states[t+1][name]
                        if R[t+1]: row[rec['wire']]=encode_value(val,rec)
                        else: row[rec['wire']]=rec['missing_sentinel'] if rec['missing_sentinel'] is not None else None
            row[yf['wire']]=float(y) if R[T] else yf['missing_sentinel']
            row[f'note_{site}']=f'wave-{(i+rev+site)%13}'
            rows.append(row)
        manifest['n_by_revision'][str(rev)]=len(rows);revs[str(rev)]=rows
    return {'manifest':manifest,'revisions':revs},fields


def gen_target(seed,n,p,T,state_counts,revisions,rev_center):
    rng=np.random.default_rng(seed+99191+T*17);site=99
    schema_id=f'schema_target_t{T}_{hashlib.sha1((str(seed)+str(state_counts)).encode()).hexdigest()[:7]}'
    fields=schema_fields(rng,schema_id,p,T,state_counts,site,True)
    idf=fmap(fields,'id')[0];gf=fmap(fields,'group')[0];feats={r['canonical']:r for r in fmap(fields,'feature')}
    manifest={'kind':'target','site_id':'target','schema_id':schema_id,'available_revisions':revisions,'n_by_revision':{},'page_size':23,'start_cursor':'target root @ ?', 'stages':T,'lease_path':'/snapshot/open'}
    revs={}
    for rev in revisions:
        rr=np.random.default_rng(seed+99191+37*rev+T*53);shift=(rev-rev_center)/100.0;rows=[]
        for i in range(n):
            x=rr.normal(0,1,p)+0.22+0.05*shift
            if i%5==0:x[:min(3,p)]+=0.60
            g='g_high' if x[0]+0.3*x[1%p]>0.35 else ('g_mid' if x[2%p]>-0.05 else 'g_low')
            row={idf['wire']:f't_r{rev}_{i:05d}',gf['wire']:g}
            for k in range(p):row[feats[f'x{k}']['wire']]=encode_value(x[k],feats[f'x{k}'])
            rows.append(row)
        manifest['n_by_revision'][str(rev)]=len(rows);revs[str(rev)]=rows
    return {'manifest':manifest,'revisions':revs},fields


def masks_for_stage(rng,t):
    if t==0:return int(rng.choice([1,2,3]))
    pool=[23,27,45,58,77,86,101,114,139,150,169,178,204,212,225,232]
    return int(rng.choice(pool))


def policy_candidates(rng,p,T,state_counts,count):
    qs=np.linspace(-0.9,0.9,7);ls=[-0.9,-0.45,0.0,0.45,0.9];sn=state_names(state_counts);out=[]
    for cid in range(count):
        st=[]
        for t in range(T):
            x={'feature':f'x{int(rng.integers(0,p))}','threshold':float(rng.choice(qs)),'mask':masks_for_stage(rng,t)}
            if t>0:
                x['state_feature']=str(rng.choice(sn[t-1]));x['state_threshold']=float(rng.choice(ls))
            st.append(x)
        out.append({'id':f'p{cid:04d}','stages':st})
    return out


def make_scenarios(state_counts):
    sc=[];patterns=[]
    for z in [-1.0,0.0,1.0]:patterns.append([[z]*m for m in state_counts])
    patterns.append([[(-1.0 if (t+j)%2==0 else 1.0) for j in range(m)] for t,m in enumerate(state_counts)])
    patterns.append([[(0.5 if (t+j)%2==0 else -0.5) for j in range(m)] for t,m in enumerate(state_counts)])
    weights=[0.14,0.42,0.14,0.15,0.15]
    for p,w in zip(patterns,weights):sc.append({'shocks':p,'weight':float(w)})
    return sc


def make_config(seed,p,T,state_counts,folds,count,honest=True):
    rng=np.random.default_rng(seed+7001+T*101)
    max_rates=[0.72-0.025*t for t in range(T)];min_rates=[0.07+0.005*(t%2) for t in range(T)];costs=[0.48+0.14*t for t in range(T)]
    bounds=[]
    for st in sorted(set([T-1,max(1,T-2)])):
        for g,lo,hi in [('g_high',0.12,0.82),('g_mid',0.10,0.78),('g_low',0.06,0.74)]:bounds.append({'stage':int(st),'group':g,'lower':lo,'upper':hi})
    stages=[];sn=state_names(state_counts)
    for t in range(T):stages.append({'action':f'a{t}','states_after':(sn[t] if t<T-1 else [])})
    all_states=[x for block in sn for x in block]
    state_bounds=[]
    if all_states:
        for name in all_states[-min(3,len(all_states)):]:state_bounds.append({'state':name,'lower':-2.8,'upper':3.2})
    inter=[f'x{i}' for i in range(min(2,p))]
    if all_states:inter.append(all_states[-1])
    return {
      'feature_order':[f'x{i}' for i in range(p)],'folds':folds,'stages':stages,
      'ridge_grid':[0.012,0.05,0.20,0.80,3.20],
      'nuisance_basis_grid':[{'id':'raw','hinge_quantiles':[]},{'id':'hinge','hinge_quantiles':[0.35,0.65]}],
      'nuisance_hinge_variables':[f'x{i}' for i in range(min(3,p))]+all_states,
      'ridge_continuation':[0.11+0.025*t for t in range(T-1)],
      'ridge_transition':[[0.08+0.015*t+0.01*j for j in range(state_counts[t])] for t in range(T-1)],
      'clip':0.025,'nuisance_standardize':True,'common_revision_rule':'largest_intersection',
      'terminal_interactions':inter,
      'balance':{'square_features':[f'x{i}' for i in range(min(3,p))],
                 'cross_pairs':[[f'x0',f'x1'],[f'x1',f'x2']] if p>2 else ([['x0','x1']] if p>1 else []),
                 'ridge':1e-8,'tolerance':2e-8,'max_iter':120},
      'bootstrap_reps':137,'bootstrap_seed':27011+T,'sensitivity_gamma':1.25,'lcb_z':1.2815515655446004,
      'target_scenarios':make_scenarios(state_counts),
      'selection':{'honest':bool(honest),'tie_tolerance':1e-10},
      'policy':{'max_stage_rates':max_rates,'min_stage_rates':min_rates,'max_expected_cost':1.65+0.30*T,
                'costs':costs,'max_switch_rate':0.76,'group_stage_bounds':bounds,'state_bounds':state_bounds,'tie_tolerance':1e-10},
      'policy_candidates':policy_candidates(rng,p,T,state_counts,count),
      'tolerances':{'coef_atol':7e-4,'coef_rtol':7e-5,'scalar_atol':6e-5,'scalar_rtol':6e-6,'policy_atol':1.2e-4,'policy_rtol':7e-6}
    }


def write_case(kind,seed,nsites,nsource,ntarget,p,T,state_counts,folds,count,rev_sets,leak_strength,selection_strength,censor_strength,honest=True):
    mapping={
      'public':(ROOT/'environment',ROOT/'tests/fleet_public',ROOT/'tests/public_config.json',ROOT/'tests/catalog_public.sqlite'),
      'hidden':(None,ROOT/'tests/fleet_hidden',ROOT/'tests/hidden_config.json',ROOT/'tests/catalog_hidden.sqlite'),
      'hidden2':(None,ROOT/'tests/fleet_hidden2',ROOT/'tests/hidden2_config.json',ROOT/'tests/catalog_hidden2.sqlite'),
      'hidden3':(None,ROOT/'tests/fleet_hidden3',ROOT/'tests/hidden3_config.json',ROOT/'tests/catalog_hidden3.sqlite'),
    }
    env,fleet,cfgp,catp=mapping[kind];shutil.rmtree(fleet,ignore_errors=True);fleet.mkdir(parents=True,exist_ok=True)
    if env:shutil.rmtree(env/'fleet',ignore_errors=True);(env/'fleet').mkdir(parents=True,exist_ok=True)
    rev_center=max(set.intersection(*[set(x) for x in rev_sets]));schemas=[]
    for s in range(nsites):
        pay,fs=gen_source(seed,s,nsource,p,T,state_counts,folds,rev_sets[s],rev_center,leak_strength,selection_strength,censor_strength);schemas+=fs
        (fleet/f'site_{s}.json').write_text(json.dumps(pay,separators=(',',':')))
        if env:(env/'fleet'/f'site_{s}.json').write_text(json.dumps(pay,separators=(',',':')))
    targ,fs=gen_target(seed,ntarget,p,T,state_counts,rev_sets[-1],rev_center);schemas+=fs
    (fleet/'target.json').write_text(json.dumps(targ,separators=(',',':')))
    if env:(env/'fleet'/'target.json').write_text(json.dumps(targ,separators=(',',':')))
    write_catalog(catp,schemas)
    if env:shutil.copy2(catp,env/'catalog.sqlite')
    cfg=make_config(seed,p,T,state_counts,folds,count,honest);cfgp.write_text(json.dumps(cfg,separators=(',',':')))
    if env:
        (env/'config.json').write_text(json.dumps(cfg,separators=(',',':')))
        ports=[8501+i for i in range(nsites)]+[8591];sv={'sources':[f'http://127.0.0.1:{x}' for x in ports[:-1]],'target':f'http://127.0.0.1:{ports[-1]}'}
        (env/'services.json').write_text(json.dumps(sv,separators=(',',':')))
    return {'common_revision':rev_center,'sites':nsites,'p':p,'T':T,'state_counts':state_counts,'folds':folds,'candidates':count,'honest':honest}


def main():
    pub_sets=[[100,200,300],[100,200],[200,300],[100,200,300],[100,200,300]]
    hid_sets=[[150,250,350],[150,250],[250,350],[150,250,350],[250,350],[150,250,350],[150,250,350]]
    h2_sets=[[120,220,320],[120,220],[220,320],[120,220,320]]
    h3_sets=[[140,240,340],[140,240],[240,340],[140,240,340],[140,240,340],[140,240,340]]
    pub=write_case('public',91973,4,220,300,6,3,[2,1],4,260,pub_sets,1.0,1.45,1.0,True)
    hid=write_case('hidden',183271,6,300,280,9,5,[2,2,1,2],5,420,hid_sets,1.8,3.40,1.25,True)
    hid2=write_case('hidden2',287331,3,180,220,5,2,[3],3,180,h2_sets,1.35,1.0,0.9,False)
    hid3=write_case('hidden3',391087,5,240,250,7,4,[1,3,2],6,360,h3_sets,1.6,3.6,1.35,True)
    prov={'public_seed':91973,'hidden_seed':183271,'hidden2_seed':287331,'hidden3_seed':391087,
          'public':pub,'hidden':hid,'hidden2':hid2,'hidden3':hid3,'generator':'authoring/generate.py',
          'ground_truth':'seeded structural longitudinal generator with monotone intermittent censoring, vector states, and fold-local treatment-effect heterogeneity; independent of solution/pipeline.py'}
    (ROOT/'authoring/provenance').mkdir(parents=True,exist_ok=True)
    (ROOT/'authoring/provenance/generation.json').write_text(json.dumps(prov,indent=2,sort_keys=True))
    print(json.dumps(prov,indent=2))
if __name__=='__main__':main()
