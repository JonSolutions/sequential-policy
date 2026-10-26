#!/usr/bin/env python3
import sys,json,math,hashlib,csv,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np

# Site dictionaries and ordinary version-locked research extracts.
def csv_records(path):
    with open(path, newline='', encoding='utf-8') as stream:
        return [{key: (None if value in ('', None) else value) for key,value in row.items()}
                for row in csv.DictReader(stream)]

def load_schema(dictionary, schema_id):
    with open(dictionary, encoding='utf-8') as source:
        schema=json.load(source)
    if schema['schema_id'] != schema_id:
        raise ValueError('data dictionary/schema mismatch')
    roles={}
    for field in schema['fields']:
        roles.setdefault(field['role'], []).append(field)
    return roles

def resolve_cohort(descriptor):
    rows=csv_records(descriptor['csv'])
    if len(rows)!=int(descriptor['rows']):
        raise ValueError('cohort row count mismatch')
    return rows

def role_rows(sc,role,stage=None):return sorted([r for r in sc.get(role,[]) if stage is None or r['stage']==stage],key=lambda r:(r['ordinal'],r['canonical']))
def one(sc,role,stage=None):
    a=role_rows(sc,role,stage)
    if len(a)!=1:raise RuntimeError(f'schema role {role} stage {stage} expected one, got {len(a)}')
    return a[0]
def mapbin(mp,v):
    c=[str(v)]
    if isinstance(v,bool):c += ['true' if v else 'false','1' if v else '0']
    if isinstance(v,(int,np.integer)):c += [str(int(v))+'.0']
    if isinstance(v,float) and np.isfinite(v) and float(v).is_integer():c += [str(int(v))]
    low={str(k).lower():int(x) for k,x in mp.items()}
    for x in c:
        if x in mp:return int(mp[x])
        if x.lower() in low:return low[x.lower()]
    raise ValueError(f'unmapped {v!r}')
def canonical_numeric(rec,v):
    if v is None:return None
    if rec.get('missing_sentinel') is not None and float(v)==float(rec['missing_sentinel']):return None
    return float(v)*float(rec['scale'])+float(rec['offset'])

# ---------- harmonization and canonical histories ----------
def state_blocks(cfg):return [list(s.get('states_after',[])) for s in cfg['stages'][:-1]]
def history_names(cfg,t):
    out=list(cfg['feature_order'])
    for j in range(t):out += [cfg['stages'][j]['action']]+list(cfg['stages'][j].get('states_after',[]))
    return out
def source_data(m,rows,cfg,dictionary):
    T=len(cfg['stages']);sc=load_schema(dictionary,m['schema_id']);order=list(cfg['feature_order']);n=len(rows);fd={r['canonical']:r for r in role_rows(sc,'feature')};X=np.empty((n,len(order)))
    for j,name in enumerate(order):X[:,j]=[canonical_numeric(fd[name],r[fd[name]['wire']]) for r in rows]
    A=np.zeros((n,T),int);R=np.ones((n,T+1),int);states={}
    for t in range(T):
        ar=one(sc,'action',t);A[:,t]=[mapbin(ar['value_map'],r[ar['wire']]) for r in rows]
        rr=one(sc,'response',t+1);R[:,t+1]=[mapbin(rr['value_map'],r[rr['wire']]) for r in rows]
        if np.any(R[:,t+1]>R[:,t]):raise RuntimeError('nonmonotone response path')
        if t<T-1:
            for sr in role_rows(sc,'state',t+1):
                vals=[]
                for i,row in enumerate(rows):
                    v=canonical_numeric(sr,row.get(sr['wire']))
                    if R[i,t+1] and v is None:raise RuntimeError('observed state missing')
                    vals.append(0.0 if v is None else v)
                states[sr['canonical']]=np.asarray(vals,float)
    yr=one(sc,'outcome',T);Y=np.zeros(n)
    for i,row in enumerate(rows):
        v=row.get(yr['wire']);miss=(v is None or (yr['missing_sentinel'] is not None and v is not None and float(v)==float(yr['missing_sentinel'])))
        if R[i,T]:
            if miss:raise RuntimeError('observed outcome missing')
            Y[i]=float(v)
    fr=one(sc,'fold');cr=one(sc,'cluster');fold=np.array([int(r[fr['wire']]) for r in rows],int);cluster=[str(r[cr['wire']]) for r in rows]
    return {'site_id':str(m['site_id']),'schema_id':str(m['schema_id']),'X':X,'A':A,'R':R,'states':states,'Y':Y,'fold':fold,'cluster':cluster}
def target_data(m,rows,cfg,dictionary):
    sc=load_schema(dictionary,m['schema_id']);order=list(cfg['feature_order']);fd={r['canonical']:r for r in role_rows(sc,'feature')};X=np.empty((len(rows),len(order)))
    for j,name in enumerate(order):X[:,j]=[canonical_numeric(fd[name],r[fd[name]['wire']]) for r in rows]
    gr=one(sc,'group');return {'site_id':str(m['site_id']),'schema_id':str(m['schema_id']),'X':X,'group':[str(r[gr['wire']]) for r in rows]}
def named_vector(d,cfg,name):
    if name.startswith('x'):return d['X'][:,cfg['feature_order'].index(name)]
    if name.startswith('a'):return d['A'][:,int(name[1:])]
    if name in d['states']:return d['states'][name]
    raise KeyError(name)
def history(d,cfg,t):
    cols=[d['X']]
    for j in range(t):
        cols.append(d['A'][:,j,None])
        for name in cfg['stages'][j].get('states_after',[]):cols.append(d['states'][name][:,None])
    return np.column_stack(cols) if len(cols)>1 else d['X']
def add1(X):return np.column_stack([np.ones(len(X)),X])
def e_design(d,cfg,t):return add1(history(d,cfg,t))
def e_names(cfg,t):return ['(intercept)']+history_names(cfg,t)
def c_design(d,cfg,s):
    t=s-1;return np.column_stack([np.ones(len(d['X'])),history(d,cfg,t),d['A'][:,t]])
def c_names(cfg,s):
    t=s-1;return ['(intercept)']+history_names(cfg,t)+[cfg['stages'][t]['action']]
def q_design(d,cfg,action=None):
    T=len(cfg['stages']);H=history(d,cfg,T-1);a=d['A'][:,T-1] if action is None else np.asarray(action,float);cols=[np.ones(len(H)),H,a]
    for name in cfg['terminal_interactions']:cols.append(a*named_vector(d,cfg,name))
    return np.column_stack(cols)
def q_names(cfg):
    T=len(cfg['stages']);a=cfg['stages'][T-1]['action'];return ['(intercept)']+history_names(cfg,T-1)+[a]+[a+'*'+n for n in cfg['terminal_interactions']]

# ---------- numerical primitives; nuisance basis + ridge are selected inside every training world ----------
def sig(x):return .5*(1+np.tanh(.5*np.clip(x,-60,60)))
def logistic_fit(Z,y,lam):
    n,p=Z.shape;b=np.zeros(p);P=np.eye(p)*lam;P[0,0]=0
    for _ in range(120):
        pr=sig(Z@b);g=Z.T@(pr-y)/n+P@b;W=pr*(1-pr);H=(Z.T*W)@Z/n+P
        try:step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError:step=np.linalg.lstsq(H,g,rcond=None)[0]
        f=np.mean(np.logaddexp(0,Z@b)-y*(Z@b))+.5*b@P@b;t=1.0
        for _ in range(40):
            c=b-t*step;fc=np.mean(np.logaddexp(0,Z@c)-y*(Z@c))+.5*c@P@c
            if fc<=f+1e-13:break
            t*=.5
        b=c
        if np.max(np.abs(g))<2e-10:break
    return b
def linear_fit(Z,y,lam,weights=None):
    n,p=Z.shape;P=np.eye(p)*lam;P[0,0]=0
    if weights is None:A=Z.T@Z/n+P;v=Z.T@y/n
    else:
        w=np.asarray(weights,float);w=w/w.sum();A=(Z.T*w)@Z+P;v=Z.T@(w*y)
    try:return np.linalg.solve(A,v)
    except np.linalg.LinAlgError:return np.linalg.lstsq(A,v,rcond=None)[0]
def standardize_train(Z):
    if Z.shape[1]<=1:return Z.copy(),np.zeros(0),np.ones(0)
    mu=Z[:,1:].mean(0);sd=Z[:,1:].std(0);sd=np.where(sd<1e-10,1.0,sd);S=Z.copy();S[:,1:]=(S[:,1:]-mu)/sd;return S,mu,sd
def backtransform(b,mu,sd):
    if len(mu)==0:return b.copy()
    out=np.empty_like(b);out[1:]=b[1:]/sd;out[0]=b[0]-float(np.sum(mu*out[1:]));return out

def basis_specs(cfg):
    out=[]
    for z in cfg.get('nuisance_basis_grid',[{'id':'raw','hinge_quantiles':[]}]):
        bid=str(z['id']);qs=tuple(float(x) for x in z.get('hinge_quantiles',[]))
        if any(q<=0 or q>=1 for q in qs):raise ValueError('hinge quantiles must be in (0,1)')
        out.append((bid,qs))
    if not out:raise ValueError('empty nuisance_basis_grid')
    if len({x[0] for x in out})!=len(out):raise ValueError('duplicate nuisance basis id')
    return out

def learn_knots(Z,names,cfg,quantiles):
    allowed=set(cfg.get('nuisance_hinge_variables',[]));out=[]
    if not quantiles:return out
    for j,name in enumerate(names):
        if j==0 or name not in allowed:continue
        vals=np.asarray(Z[:,j],float)
        for q in quantiles:out.append({'variable':str(name),'quantile':float(q),'value':float(np.quantile(vals,q,method='linear'))})
    return out

def apply_basis(Z,names,knots):
    cols=[Z];extra=[];pos={n:j for j,n in enumerate(names)}
    for z in knots:
        name=str(z['variable']);j=pos[name];extra.append(np.maximum(0.0,Z[:,j]-float(z['value']))[:,None])
    if extra:cols.append(np.column_stack(extra))
    return np.column_stack(cols)

def fit_basis_model(kind,Z,y,lam,names,cfg,basis_id,quantiles):
    knots=learn_knots(Z,names,cfg,quantiles);B=apply_basis(Z,names,knots);S,mu,sd=standardize_train(B);b=(linear_fit(S,y,lam) if kind=='q' else logistic_fit(S,y,lam));raw=backtransform(b,mu,sd)
    return {'basis':str(basis_id),'knots':knots,'coef':raw.tolist()}

def predict_model(kind,Z,names,model):
    B=apply_basis(Z,names,model.get('knots',{}));b=np.asarray(model['coef'],float);z=B@b;return z if kind=='q' else sig(z)
def loss(kind,y,p):
    if kind=='q':return float(np.sum((y-p)**2)),len(y)
    p=np.clip(p,1e-10,1-1e-10);return float(-np.sum(y*np.log(p)+(1-y)*np.log(1-p))),len(y)

def nuisance_defs(d,cfg):
    T=len(cfg['stages']);defs=[]
    for t in range(T):defs.append((f'e{t}',e_design(d,cfg,t),e_names(cfg,t),d['A'][:,t],d['R'][:,t]>0))
    for s in range(1,T+1):defs.append((f'c{s}',c_design(d,cfg,s),c_names(cfg,s),d['R'][:,s],d['R'][:,s-1]>0))
    defs.append(('q',q_design(d,cfg),q_names(cfg),d['Y'],d['R'][:,T]>0));return defs

def fit_world_task(args):
    d,excluded,cfg=args;excluded=tuple(sorted(map(int,excluded)));fold=d['fold'];grid=sorted(map(float,cfg['ridge_grid']));specs=basis_specs(cfg);world=~np.isin(fold,excluded);res={'excluded':list(excluded),'selected':{}}
    for kind,Z,names,y,eligible in nuisance_defs(d,cfg):
        base=world&eligible;scores=[]
        for bi,(basis_id,qs) in enumerate(specs):
            for lam in grid:
                ss=0.0;cc=0
                for h in sorted(set(fold[base].tolist())):
                    tr=base&(fold!=h);va=base&(fold==h)
                    # expanded dimension is training-world dependent; compute before small-sample guard
                    kn=learn_knots(Z[tr],names,cfg,qs);pdim=apply_basis(Z[tr],names,kn).shape[1]
                    if tr.sum()<max(8,pdim+2) or va.sum()==0:continue
                    m=fit_basis_model(kind,Z[tr],y[tr],lam,names,cfg,basis_id,qs);a,c=loss(kind,y[va],predict_model(kind,Z[va],names,m));ss+=a;cc+=c
                scores.append((ss/cc if cc else float('inf'),bi,basis_id,lam,qs))
        finite=[x for x in scores if np.isfinite(x[0])]
        if not finite:raise RuntimeError(f'no valid inner fit for {kind} excluded={excluded}')
        best=min(x[0] for x in finite);eligible_choices=[x for x in finite if x[0]<=best+1e-12]
        # deterministic tie rule: config basis order, then numeric lambda
        _,bi,basis_id,lam,qs=min(eligible_choices,key=lambda x:(int(x[1]),float(x[3])))
        m=fit_basis_model(kind,Z[base],y[base],lam,names,cfg,basis_id,qs)
        res['selected'][kind]={'basis':str(basis_id),'lambda':float(lam)};res[kind]=m
    return res

def fit_worlds(sites,cfg,workers,honest):
    F=int(cfg['folds']);tasks=[];meta=[]
    for si,d in enumerate(sites):
        for f in range(F):tasks.append((d,(f,),cfg));meta.append(('outer',si,(f,)))
        if honest:
            for f in range(F):
                for h in range(f+1,F):tasks.append((d,(f,h),cfg));meta.append(('pair',si,(f,h)))
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as ex:outs=list(ex.map(fit_world_task,tasks))
    else:outs=[fit_world_task(x) for x in tasks]
    outer=[[None]*F for _ in sites];pairs=[{} for _ in sites]
    for (typ,si,ex),o in zip(meta,outs):
        if typ=='outer':outer[si][ex[0]]=o
        else:pairs[si][ex]=o
    exposed=[]
    for si in range(len(sites)):
        z=[]
        for f,o in enumerate(outer[si]):
            q={'fold':f,'selected':o['selected']}
            for k,v in o.items():
                if k not in ('excluded','selected'):q[k]=v
            z.append(q)
        exposed.append(z)
    return outer,pairs,exposed

# ---------- transport and target transitions ----------
def balance_basis(X,cfg):
    order=cfg['feature_order'];cols=[X]
    sq=cfg['balance'].get('square_features',[])
    if sq:cols.append(np.column_stack([X[:,order.index(n)]**2 for n in sq]))
    cp=cfg['balance'].get('cross_pairs',[])
    if cp:cols.append(np.column_stack([X[:,order.index(a)]*X[:,order.index(b)] for a,b in cp]))
    return np.column_stack(cols)
def balance(sites,tgt,cfg):
    X=np.vstack([d['X'] for d in sites]);bases=np.concatenate([np.full(len(d['X']),1/(len(sites)*len(d['X']))) for d in sites]);B=balance_basis(X,cfg);mu=balance_basis(tgt['X'],cfg).mean(0);C=B-mu;lam=np.zeros(C.shape[1]);ridge=float(cfg['balance']['ridge'])
    for _ in range(int(cfg['balance']['max_iter'])):
        a=C@lam;a-=a.max();w=bases*np.exp(a);w/=w.sum();F=w@C+ridge*lam
        if np.max(np.abs(F))<float(cfg['balance']['tolerance']):break
        E=(C.T*w)@C;mc=w@C;J=E-np.outer(mc,mc)+ridge*np.eye(C.shape[1])
        try:step=np.linalg.solve(J,F)
        except np.linalg.LinAlgError:step=np.linalg.lstsq(J,F,rcond=None)[0]
        lam-=step
    a=C@lam;a-=a.max();w=bases*np.exp(a);w/=w.sum();res=float(np.max(np.abs(w@C+ridge*lam)));return lam,w,res
def transition_fits(sites,weights,cfg,exclude_fold=None):
    T=len(cfg['stages']);off=np.cumsum([0]+[len(d['X']) for d in sites]);out=[]
    for t in range(T-1):
        Zs=[];state_arrays=[];ws=[]
        names=list(cfg['stages'][t].get('states_after',[]));ys=[[] for _ in names]
        for si,d in enumerate(sites):
            mask=d['R'][:,t+1]>0
            if exclude_fold is not None:mask &= d['fold']!=int(exclude_fold)
            Z=np.column_stack([np.ones(len(d['X'])),history(d,cfg,t),d['A'][:,t]])
            Zs.append(Z[mask]);ws.append(weights[off[si]:off[si+1]][mask])
            for j,name in enumerate(names):ys[j].append(d['states'][name][mask])
        Z=np.vstack(Zs);w=np.concatenate(ws);stage=[]
        for j,name in enumerate(names):
            y=np.concatenate(ys[j]);lam=float(cfg['ridge_transition'][t][j]);b=linear_fit(Z,y,lam,w);wn=w/w.sum();sd=float(np.sqrt(np.sum(wn*(y-Z@b)**2)));stage.append({'name':name,'coef':b,'sd':sd})
        out.append({'stage':t,'states':stage})
    return out

# ---------- policies, target simulation and outer-world score ----------
def policy_actions_source(pol,d,cfg):
    X,A=d['X'],d['A'];T=len(pol['stages']);D=np.zeros((len(X),T),int)
    for t,s in enumerate(pol['stages']):
        bx=(X[:,cfg['feature_order'].index(s['feature'])]>float(s['threshold'])).astype(int)
        if t==0:idx=bx
        else:
            st=d['states'][s['state_feature']];bl=(st>float(s['state_threshold'])).astype(int);idx=4*A[:,t-1]+2*bx+bl
        mask=int(s['mask']);D[:,t]=np.array([(mask>>int(k))&1 for k in idx],int)
    return D
def target_stage_action(s,X,cfg,t,prev=None,state=None):
    bx=(X[:,cfg['feature_order'].index(s['feature'])]>float(s['threshold'])).astype(int)
    if t==0:idx=bx
    else:
        bl=(np.asarray(state[s['state_feature']])>float(s['state_threshold'])).astype(int);idx=4*np.asarray(prev,int)+2*bx+bl
    mask=int(s['mask']);return np.array([(mask>>int(k))&1 for k in idx],int)
def target_constraints(pol,tgt,trans,cfg):
    X=tgt['X'];T=len(cfg['stages']);N=len(X);stage_acc=np.zeros((N,T));switch_acc=np.zeros(N);state_acc={}
    for b in cfg['policy'].get('state_bounds',[]):state_acc[b['state']]=np.zeros(N)
    for sc in cfg['target_scenarios']:
        w=float(sc['weight']);D=np.zeros((N,T),int);state={};D[:,0]=target_stage_action(pol['stages'][0],X,cfg,0)
        for t in range(T-1):
            # target history from simulated actions/states in exact canonical order
            cols=[X]
            for j in range(t):
                cols.append(D[:,j,None])
                for name in cfg['stages'][j].get('states_after',[]):cols.append(state[name][:,None])
            H=np.column_stack(cols) if len(cols)>1 else X;Z=np.column_stack([np.ones(N),H,D[:,t]])
            for j,sm in enumerate(trans[t]['states']):state[sm['name']]=Z@sm['coef']+float(sc['shocks'][t][j])*float(sm['sd'])
            D[:,t+1]=target_stage_action(pol['stages'][t+1],X,cfg,t+1,D[:,t],state)
        stage_acc += w*D
        if T>1:switch_acc += w*np.mean(D[:,1:]!=D[:,:-1],axis=1)
        for name in state_acc:state_acc[name] += w*state[name]
    rates=[float(stage_acc[:,t].mean()) for t in range(T)];switch=float(switch_acc.mean());cost=float(sum(float(c)*r for c,r in zip(cfg['policy']['costs'],rates)));ok=True
    for r,lo,hi in zip(rates,cfg['policy']['min_stage_rates'],cfg['policy']['max_stage_rates']):ok &= (r>=float(lo)-1e-12 and r<=float(hi)+1e-12)
    ok &= cost<=float(cfg['policy']['max_expected_cost'])+1e-12;ok &= switch<=float(cfg['policy']['max_switch_rate'])+1e-12
    gr={}
    for b in cfg['policy']['group_stage_bounds']:
        st=int(b['stage']);g=str(b['group']);ix=np.array([x==g for x in tgt['group']]);rate=float(stage_acc[ix,st].mean());key=f's{st}:{g}';gr[key]=rate;ok &= (rate>=float(b['lower'])-1e-12 and rate<=float(b['upper'])+1e-12)
    sm={k:float(v.mean()) for k,v in state_acc.items()}
    for b in cfg['policy'].get('state_bounds',[]):ok &= (sm[b['state']]>=float(b['lower'])-1e-12 and sm[b['state']]<=float(b['upper'])+1e-12)
    return bool(ok),rates,cost,switch,gr,sm

def world_score(pol,d,wm,cfg,eval_fold,D=None):
    T=len(cfg['stages']);fold=d['fold'];train=~np.isin(fold,wm['excluded']);hold=fold==int(eval_fold);D=policy_actions_source(pol,d,cfg) if D is None else D;clip=float(cfg['clip'])
    G=[];C=[None]*(T+1)
    for t in range(T):
        p=np.clip(predict_model('e',e_design(d,cfg,t),e_names(cfg,t),wm[f'e{t}']),clip,1-clip);G.append(np.where(d['A'][:,t]==1,p,1-p))
    for s in range(1,T+1):C[s]=np.clip(predict_model('c',c_design(d,cfg,s),c_names(cfg,s),wm[f'c{s}']),clip,1-clip)
    qobs=predict_model('q',q_design(d,cfg),q_names(cfg),wm['q']);qpol=predict_model('q',q_design(d,cfg,D[:,T-1]),q_names(cfg),wm['q'])
    U=qpol+(d['A'][:,T-1]==D[:,T-1])/G[T-1]*d['R'][:,T]/C[T]*(d['Y']-qobs);U=np.where(d['R'][:,T-1]>0,U,0.0)
    for t in range(T-2,-1,-1):
        Z=add1(history(d,cfg,t));bs=[]
        for a in (0,1):
            sub=train&(d['R'][:,t]>0)&(d['A'][:,t]==a)&(d['R'][:,t+1]>0)
            if sub.sum()==0:raise RuntimeError('empty continuation cell')
            bs.append(linear_fit(Z[sub],U[sub],float(cfg['ridge_continuation'][t])))
        cp=np.where(D[:,t]==1,Z@bs[1],Z@bs[0]);co=np.where(d['A'][:,t]==1,Z@bs[1],Z@bs[0])
        U=cp+(d['A'][:,t]==D[:,t])/G[t]*d['R'][:,t+1]/C[t+1]*(U-co);U=np.where(d['R'][:,t]>0,U,0.0)
    return U[hold],D[hold]

def cluster_stats(phi,weights,keys,mask=None):
    if mask is None:mask=np.ones(len(phi),bool)
    w=weights[mask];p=phi[mask];w=w/w.sum();val=float(w@p);d={}
    kk=np.asarray(keys,object)[mask]
    for i,k in enumerate(kk):d[k]=d.get(k,0.0)+w[i]*(p[i]-val)
    G=len(d);se=math.sqrt(G/(G-1)*sum(x*x for x in d.values())) if G>1 else 0.0;return val,se,d

def full_policy_score(pol,sites,outer,weights,cfg,keys):
    parts=[]
    for si,d in enumerate(sites):
        D=policy_actions_source(pol,d,cfg);phi=np.zeros(len(d['X']))
        for f,wm in enumerate(outer[si]):u,_=world_score(pol,d,wm,cfg,f,D);phi[d['fold']==f]=u
        parts.append(phi)
    phi=np.concatenate(parts);val,se,cs=cluster_stats(phi,weights,keys);lcb=val-float(cfg['lcb_z'])*se;return phi,val,se,lcb,cs

def selection_score(pol,outer_f,sites,pairs,weights,cfg,keys,global_fold):
    parts=[]
    for si,d in enumerate(sites):
        D=policy_actions_source(pol,d,cfg);phi=np.zeros(len(d['X']))
        for h in range(int(cfg['folds'])):
            if h==outer_f:continue
            wm=pairs[si][tuple(sorted((outer_f,h)))];u,_=world_score(pol,d,wm,cfg,h,D);phi[d['fold']==h]=u
        parts.append(phi)
    phi=np.concatenate(parts);mask=global_fold!=outer_f;val,se,_=cluster_stats(phi,weights,keys,mask);return val,se,val-float(cfg['lcb_z'])*se

def choose_candidate(candidates,infos,score_fn,tie):
    best=None;feas=0
    for pol in candidates:
        info=infos[pol['id']]
        if not info[0]:continue
        feas+=1;raw=score_fn(pol);obj=raw[-1]
        if best is None or obj>best[2][-1]+tie or (abs(obj-best[2][-1])<=tie and str(pol['id'])<str(best[0]['id'])):best=(pol,info,raw)
    if best is None:raise RuntimeError('no feasible policy')
    return best,feas

# ---------- uncertainty for honest stitched policy ----------
def bootstrap(phi,weights,keys,val,cfg):
    d={}
    for i,k in enumerate(keys):d[k]=d.get(k,0.0)+weights[i]*(phi[i]-val)
    vals=[];seed=int(cfg['bootstrap_seed'])
    for b in range(int(cfg['bootstrap_reps'])):
        z=0.0
        for c,s in d.items():z+=(1 if hashlib.sha256(f'{seed}|{b}|{c}'.encode()).digest()[0]&1 else -1)*s
        vals.append(val+z)
    a=np.asarray(vals);q=np.quantile(a,[.025,.5,.975],method='linear');return {'reps':len(vals),'mean':float(a.mean()),'sd':float(a.std(ddof=1)),'quantiles':{'0.025':float(q[0]),'0.5':float(q[1]),'0.975':float(q[2])}}
def sensitivity(selected_by_fold,sites,outer,weights,cfg):
    T=len(cfg['stages']);res=[[],[]]
    for si,d in enumerate(sites):
        for f,wm in enumerate(outer[si]):
            hold=d['fold']==f;qobs=predict_model('q',q_design(d,cfg),q_names(cfg),wm['q']);a=d['A'][:,T-1]
            for x in (0,1):
                ix=hold&(d['R'][:,T]>0)&(a==x);res[x].extend((d['Y'][ix]-qobs[ix]).tolist())
    sigmas=[float(np.sqrt(np.mean(np.square(x)))) for x in res];lev=[]
    for si,d in enumerate(sites):
        z=np.zeros(len(d['X']))
        for f,wm in enumerate(outer[si]):
            hold=d['fold']==f;pol=selected_by_fold[f];D=policy_actions_source(pol,d,cfg);prod=np.ones(len(d['X']));match=np.ones(len(d['X']),bool)
            for t in range(T):
                p=np.clip(predict_model('e',e_design(d,cfg,t),e_names(cfg,t),wm[f'e{t}']),float(cfg['clip']),1-float(cfg['clip']));prod*=np.where(d['A'][:,t]==1,p,1-p);match &= (d['A'][:,t]==D[:,t])
            for s in range(1,T):prod*=np.clip(predict_model('c',c_design(d,cfg,s),c_names(cfg,s),wm[f'c{s}']),float(cfg['clip']),1-float(cfg['clip']))
            cT=np.clip(predict_model('c',c_design(d,cfg,T),c_names(cfg,T),wm[f'c{T}']),float(cfg['clip']),1-float(cfg['clip']));sg=np.where(D[:,T-1]==1,sigmas[1],-sigmas[0])
            z[hold]=np.where(d['R'][hold,T-1]>0,match[hold]/prod[hold]*(1-cT[hold])*sg[hold],0.0)
        lev.append(z)
    leverage=float(weights@np.concatenate(lev));G=float(cfg['sensitivity_gamma']);curve=[{'delta':float(x),'value':0.0} for x in [-G,-G/2,0.0,G/2,G]];return sigmas,leverage,curve

# ---------- full run ----------
def compute(req):
    cfg=req['config'];workers=int(req['workers']);co=req['cohorts'];T=len(cfg['stages']);F=int(cfg['folds']);rev=int(co['data_release'])
    if rev!=int(cfg['data_release']):raise ValueError('analysis release mismatch')
    ms=co['sources'];mt=co['target']
    srcrows=[resolve_cohort(m) for m in ms];trows=resolve_cohort(mt)
    sites=[source_data(m,r,cfg,m['dictionary']) for m,r in zip(ms,srcrows)]
    tgt=target_data(mt,trows,cfg,mt['dictionary'])
    honest=bool(cfg.get('selection',{}).get('honest',False));outer,pairs,exposed=fit_worlds(sites,cfg,workers,honest);lam,w,bres=balance(sites,tgt,cfg);full_trans=transition_fits(sites,w,cfg,None);fold_trans=[transition_fits(sites,w,cfg,f) for f in range(F)] if honest else []
    keys=[];gf=[]
    for d in sites:keys.extend([d['site_id']+'|'+c for c in d['cluster']]);gf.extend(d['fold'].tolist())
    gf=np.asarray(gf,int);cands=cfg['policy_candidates'];tie=float(cfg['policy']['tie_tolerance'])
    full_infos={p['id']:target_constraints(p,tgt,full_trans,cfg) for p in cands}
    deploy,feas=choose_candidate(cands,full_infos,lambda p:full_policy_score(p,sites,outer,w,cfg,keys)[:4],tie);dpol,dinfo,draw=deploy;dphi,dval,dse,dlcb,_=full_policy_score(dpol,sites,outer,w,cfg,keys)
    if honest:
        selected_by_fold={};selection_ids=[]
        for f in range(F):
            infos={p['id']:target_constraints(p,tgt,fold_trans[f],cfg) for p in cands}
            b,_=choose_candidate(cands,infos,lambda p,f=f:selection_score(p,f,sites,pairs,w,cfg,keys,gf),float(cfg['selection']['tie_tolerance']))
            selected_by_fold[f]=b[0];selection_ids.append({'fold':f,'id':b[0]['id']})
        parts=[]
        for si,d in enumerate(sites):
            phi=np.zeros(len(d['X']))
            for f,wm in enumerate(outer[si]):
                p=selected_by_fold[f];D=policy_actions_source(p,d,cfg);u,_=world_score(p,d,wm,cfg,f,D);phi[d['fold']==f]=u
            parts.append(phi)
        phi=np.concatenate(parts);val,se,_=cluster_stats(phi,w,keys);lcb=val-float(cfg['lcb_z'])*se
    else:
        selected_by_fold={f:dpol for f in range(F)};selection_ids=[{'fold':f,'id':dpol['id']} for f in range(F)];phi=dphi;val=dval;se=dse;lcb=dlcb
    value={'estimate':val,'se':se,'lcb':lcb,'clusters':len(set(keys))};boot=bootstrap(phi,w,keys,val,cfg);sigmas,leverage,curve=sensitivity(selected_by_fold,sites,outer,w,cfg)
    for x in curve:x['value']=float(val+x['delta']*leverage)
    sens={'gamma':float(cfg['sensitivity_gamma']),'sigma0':sigmas[0],'sigma1':sigmas[1],'lower':float(min(x['value'] for x in curve)),'upper':float(max(x['value'] for x in curve)),'curve':curve,'leverage':leverage}
    ok,rates,cost,switch,gr,sm=dinfo
    policy={'id':dpol['id'],'candidate':dpol,'value':dval,'se':dse,'objective':dlcb,'stage_rates':rates,'expected_cost':cost,'switch_rate':switch,'group_stage_rates':gr,'state_means':sm,'evaluated_candidates':len(cands),'feasible_candidates':feas}
    model={'feature_order':list(cfg['feature_order']),'stages':T,'state_dimensions':[len(x.get('states_after',[])) for x in cfg['stages'][:-1]],'balance_lambda':lam.tolist(),'balance_residual':bres,'transitions':[],'sites':[]}
    for tr in full_trans:model['transitions'].append({'stage':tr['stage'],'states':[{'name':s['name'],'coef':s['coef'].tolist(),'sd':s['sd']} for s in tr['states']]})
    for d,fms in zip(sites,exposed):model['sites'].append({'site_id':d['site_id'],'schema_id':d['schema_id'],'fold_models':fms})
    kinds=[f'e{t}' for t in range(T)]+[f'c{s}' for s in range(1,T+1)]+['q'];counts={k:{} for k in kinds};bcounts={k:{} for k in kinds}
    for fms in exposed:
        for fm in fms:
            for k,v in fm['selected'].items():
                lv=str(v['lambda']);bid=str(v['basis']);counts[k][lv]=counts[k].get(lv,0)+1;bcounts[k][bid]=bcounts[k].get(bid,0)+1
    audit={'data_release':int(rev),'source_sites':[d['site_id'] for d in sites],'source_schemas':[d['schema_id'] for d in sites],'target_schema':tgt['schema_id'],'source_rows':int(sum(len(d['X']) for d in sites)),'target_rows':int(len(tgt['X'])),'features':len(cfg['feature_order']),'folds':F,'stages':T,'state_dimensions':model['state_dimensions'],'clusters':len(set(keys)),'candidates':len(cands),'honest_selection':honest,'selection_ids':selection_ids,'selected_ridge_counts':counts,'selected_basis_counts':bcounts}
    run={'model':model,'value':value,'bootstrap':boot,'sensitivity':sens,'policy':policy,'audit':audit};return run if req['op']=='run' else run[req['op']]

def main():
    req=json.load(sys.stdin);allowed={'run','value','sensitivity','policy'}
    if set(req)!={'op','cohorts','config','workers'} or req['op'] not in allowed or not 1<=int(req['workers'])<=4:raise ValueError('invalid request')
    print(json.dumps(compute(req),separators=(',',':'),allow_nan=False))
if __name__=='__main__':main()
