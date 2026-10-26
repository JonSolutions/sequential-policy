"""Separate reproducibility calculation for seeded multicentre longitudinal studies.

This program is intentionally independent of the participant's solution. It reads
ordinary site extracts and dictionaries, uses scipy optimization rather than the
reference's Newton iterations, and builds the analysis from cohort objects.
"""
from __future__ import annotations
import csv, json, math, hashlib, sys, time, os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

@dataclass
class Clinic:
    site: str
    schema: str
    x: np.ndarray
    a: np.ndarray | None
    r: np.ndarray | None
    states: dict
    y: np.ndarray | None
    fold: np.ndarray | None
    clusters: list | None
    groups: list | None


def ingest(description, config, target=False):
    fields=json.loads(Path(description['dictionary']).read_text())
    assert fields['schema_id']==description['schema_id']
    fmap={(r['role'],int(r['stage']),r['canonical']):r for r in fields['fields']}
    records=list(csv.DictReader(open(description['csv'],newline='')))
    assert len(records)==description['rows']
    def get(role,stage,canonical=None):
        members=[v for (rr,ss,cc),v in fmap.items() if role==rr and stage==ss and (canonical is None or canonical==cc)]
        assert len(members)==1,(role,stage,canonical)
        return members[0]
    def raw(spec):
        return [row.get(spec['wire'],None) for row in records]
    def numeric(spec):
        v=raw(spec);zero=spec['missing_sentinel'];scale=spec['scale'] or 1.;offset=spec['offset'] or 0.
        return np.asarray([np.nan if a in ('',None) or (zero is not None and float(a)==float(zero)) else float(a)*scale+offset for a in v],float)
    def binary(spec):
        mp={str(k).lower():int(v) for k,v in spec['value_map'].items()}
        def decode(v):
            k=str(v).strip().lower()
            if k in mp:return mp[k]
            if k in ('true','false') and ('1' if k=='true' else '0') in mp:return mp['1' if k=='true' else '0']
            if k in ('1','0') and ('true' if k=='1' else 'false') in mp:return mp['true' if k=='1' else 'false']
            if k in ('1.0','0.0') and k[0] in mp:return mp[k[0]]
            raise ValueError((spec['wire'],v,mp))
        return np.fromiter((decode(v) for v in raw(spec)), dtype=int, count=len(records))
    baseline=np.column_stack([numeric(get('feature',-1,n)) for n in config['feature_order']])
    if target:
        return Clinic(description['site_id'],description['schema_id'],baseline,None,None,{},None,None,None,[str(x) for x in raw(get('group',-1))])
    tmax=len(config['stages']);n=len(records)
    acts=np.column_stack([binary(get('action',t)) for t in range(tmax)])
    seen=np.column_stack([np.ones(n,dtype=int)]+[binary(get('response',s)) for s in range(1,tmax+1)])
    assert np.all(seen[:,1:]<=seen[:,:-1])
    state={}
    for s in range(1,tmax):
        for var in config['stages'][s-1]['states_after']:
            v=numeric(get('state',s,var))
            assert not np.isnan(v[seen[:,s]==1]).any()
            state[var]=np.nan_to_num(v,nan=0.)
    outcome=numeric(get('outcome',tmax,'y'))
    assert np.all(np.isfinite(outcome[seen[:,-1]==1]))
    outcome=np.nan_to_num(outcome,nan=0.)
    ids=[str(x) for x in raw(get('cluster',-1))]
    fold=np.asarray([int(x) for x in raw(get('fold',-1))])
    return Clinic(description['site_id'],description['schema_id'],baseline,acts,seen,state,outcome,fold,ids,None)


def named(clinic,config,name):
    if name in config['feature_order']:return clinic.x[:,config['feature_order'].index(name)]
    if name.startswith('a'):return clinic.a[:,int(name[1:])]
    return clinic.states[name]

def history_cols(c,plan,t):
    labels=list(plan['feature_order']); columns=[c.x]
    for prior in range(t):
        labels.append('a'+str(prior));columns.append(c.a[:,prior:prior+1])
        for variable in plan['stages'][prior]['states_after']:
            labels.append(variable);columns.append(c.states[variable][:,None])
    return np.column_stack(columns),labels

def regression_spec(c,plan,kind):
    T=len(plan['stages'])
    if kind=='q':
        H,labels=history_cols(c,plan,T-1);last=c.a[:,-1]
        design=np.column_stack([np.ones(len(last)),H,last]+[last*named(c,plan,n) for n in plan['terminal_interactions']])
        y=c.y;good=c.r[:,T]==1
        names=['(intercept)']+labels+['a'+str(T-1)]+['a'+str(T-1)+'*'+n for n in plan['terminal_interactions']]
    else:
        t=int(kind[1:])
        if kind[0]=='e':
            H,labels=history_cols(c,plan,t);design=np.column_stack([np.ones(len(H)),H]);y=c.a[:,t];good=c.r[:,t]==1
            names=['(intercept)']+labels
        else:
            H,labels=history_cols(c,plan,t-1)
            design=np.column_stack([np.ones(len(H)),H,c.a[:,t-1]])
            y=c.r[:,t];good=c.r[:,t-1]==1
            names=['(intercept)']+labels+['a'+str(t-1)]
    return design,names,y,good

def basis_transform(Z,names,allowed,quantiles,knots=None):
    if knots is None:
        knots=[{'variable':v,'quantile':float(q),'value':float(np.quantile(Z[:,j],q))}
               for j,v in enumerate(names) if j!=0 and v in allowed for q in quantiles]
    by_name={n:j for j,n in enumerate(names)}
    if len(knots):
        extra=np.column_stack([np.maximum(Z[:,by_name[k['variable']]]-k['value'],0.0) for k in knots])
        return np.column_stack([Z,extra]),knots
    return Z,[]

def standardize(X):
    center=X[:,1:].mean(axis=0)
    scale=X[:,1:].std(axis=0)
    scale=np.where(scale<1e-10,1.,scale)
    XX=np.column_stack([np.ones(len(X)),(X[:,1:]-center)/scale])
    return XX,center,scale

def fit_optim(X,y,l2,continuous):
    n=X.shape[0];p=X.shape[1];pen=np.full(p,float(l2));pen[0]=0.
    if continuous:
        matrix=X.T@X/n + np.diag(pen)
        return np.linalg.solve(matrix, X.T@y/n)
    def objective(theta):
        z=X@theta
        return np.logaddexp(0,z).mean()-np.mean(y*z)+0.5*np.dot(pen*theta,theta)
    def derivative(theta):
        return X.T@(expit(X@theta)-y)/n+pen*theta
    opt=minimize(objective,np.zeros(p),jac=derivative,method='BFGS',options={'gtol':1e-10,'maxiter':600})
    # BFGS sometimes signals precision loss after locating an accurate optimum.
    if np.linalg.norm(derivative(opt.x),ord=np.inf)>2e-6:raise RuntimeError('unstable logistic optimum')
    return opt.x

def train_regressor(Z,names,y,kind,lam,basis,quantiles,plan):
    allowed=set(plan['nuisance_hinge_variables'])
    B,knots=basis_transform(Z,names,allowed,quantiles)
    if plan['nuisance_standardize']:
        X,mean,sd=standardize(B)
    else:
        X=B;mean=np.zeros(B.shape[1]-1);sd=np.ones(B.shape[1]-1)
    v=fit_optim(X,y,lam,kind=='q')
    coef=np.empty(len(v));coef[1:]=v[1:]/sd;coef[0]=v[0]-coef[1:]@mean
    return {'basis':basis,'knots':knots,'coef':coef.tolist()}

def predict(Z,names,model,kind,plan):
    B,_=basis_transform(Z,names,set(plan['nuisance_hinge_variables']),[],model['knots'])
    fitted=B@np.asarray(model['coef'])
    return fitted if kind=='q' else expit(fitted)

def loss_total(y,pred,kind):
    if kind=='q':return float(np.square(y-pred).sum())
    p=np.clip(pred,1e-10,1.-1e-10)
    return float((-y*np.log(p)-(1-y)*np.log1p(-p)).sum())

def nuisance_fit(c,plan,excluded):
    world=~np.isin(c.fold,list(excluded));models={'excluded':sorted(excluded),'selected':{}}
    kinds=['e'+str(t) for t in range(len(plan['stages']))]+['c'+str(t) for t in range(1,len(plan['stages'])+1)]+['q']
    for kind in kinds:
        Z,names,response,elig=regression_spec(c,plan,kind)
        risk=world&elig;folds=np.unique(c.fold[risk]);trials=[]
        for order,spec in enumerate(plan['nuisance_basis_grid']):
            q=spec['hinge_quantiles']
            for lam in sorted(plan['ridge_grid']):
                errors=0.;tested=0
                for h in folds:
                    tr=risk&(c.fold!=h);va=risk&(c.fold==h)
                    preview,_=basis_transform(Z[tr],names,set(plan['nuisance_hinge_variables']),q)
                    if tr.sum()<max(8,preview.shape[1]+2) or not np.any(va):continue
                    fitted=train_regressor(Z[tr],names,response[tr],kind,lam,spec['id'],q,plan)
                    errors+=loss_total(response[va],predict(Z[va],names,fitted,kind,plan),kind)
                    tested+=int(va.sum())
                if tested:trials.append((errors/tested,order,float(lam),spec))
        best=min(score for score,*_ in trials)
        _,_,lam,spec=min((x for x in trials if x[0]<=best+1e-12),key=lambda z:(z[1],z[2]))
        fitted=train_regressor(Z[risk],names,response[risk],kind,lam,spec['id'],spec['hinge_quantiles'],plan)
        models[kind]=fitted;models['selected'][kind]={'basis':spec['id'],'lambda':lam}
    return models

# A separate transport calculation, using a smooth convex objective and SciPy
# rather than a hand-coded balance-dual Newton iteration.
def transport(source, target, plan):
    p=plan['feature_order'];conf=plan['balance']
    def moments(x):
        return np.column_stack([x]+[np.square(x[:,p.index(k)]) for k in conf['square_features']]+
           [x[:,p.index(a)]*x[:,p.index(b)] for a,b in conf['cross_pairs']])
    combined=np.vstack([s.x for s in source]);B=moments(combined);C=B-moments(target.x).mean(axis=0)
    baseline=np.concatenate([np.repeat(1./(len(source)*len(s.x)),len(s.x)) for s in source]);offset=np.log(baseline)
    ridge=float(conf['ridge'])
    def weight(theta):
        z=offset+C@theta
        return np.exp(z-logsumexp(z))
    def objective(theta):
        return float(logsumexp(offset+C@theta)+0.5*ridge*np.dot(theta,theta))
    def gradient(theta):
        return weight(theta)@C+ridge*theta
    ans=minimize(objective,np.zeros(C.shape[1]),jac=gradient,method='BFGS',options={'gtol':2e-11,'maxiter':500})
    if np.max(np.abs(gradient(ans.x)))>2e-5:raise RuntimeError('transport optimization failed')
    w=weight(ans.x);return ans.x,w,float(np.max(np.abs(gradient(ans.x))))


def ridge_fit(X,y,lam,weights=None):
    penalty=np.diag([0.]+[float(lam)]*(X.shape[1]-1))
    if weights is None:
        return np.linalg.solve(X.T@X/len(X)+penalty,X.T@y/len(X))
    v=np.asarray(weights,float)/np.sum(weights)
    return np.linalg.solve(X.T@(X*v[:,None])+penalty,X.T@(v*y))


def transitions(cohorts,w,plan,except_fold=None):
    collection=[];first=0
    for s in cohorts:
        portion=w[first:first+len(s.x)];first+=len(s.x)
        collection.append((s,portion))
    result=[]
    for t,stage in enumerate(plan['stages'][:-1]):
        predictor=[];weights=[];response={name:[] for name in stage['states_after']}
        for c,weights_site in collection:
            eligible=c.r[:,t+1]==1
            if except_fold is not None:eligible &= c.fold!=except_fold
            H,_=history_cols(c,plan,t)
            Z=np.column_stack([np.ones(len(c.x)),H,c.a[:,t]])
            predictor.append(Z[eligible]);weights.append(weights_site[eligible])
            for name in response:response[name].append(c.states[name][eligible])
        x=np.vstack(predictor);v=np.concatenate(weights)
        state=[]
        for j,name in enumerate(stage['states_after']):
            y=np.concatenate(response[name]);coef=ridge_fit(x,y,plan['ridge_transition'][t][j],v)
            residual=np.sqrt(np.average(np.square(y-x@coef),weights=v))
            state.append({'name':name,'coef':coef,'sd':float(residual)})
        result.append({'stage':t,'states':state})
    return result


def decision_on_site(policy,clinic,plan):
    acts=[]
    for stage,rule in enumerate(policy['stages']):
        indicator=clinic.x[:,plan['feature_order'].index(rule['feature'])]>float(rule['threshold'])
        if stage==0:
            index=indicator.astype(int)
        else:
            current=clinic.states[rule['state_feature']]>float(rule['state_threshold'])
            index=4*clinic.a[:,stage-1]+2*indicator.astype(int)+current.astype(int)
        mask=int(rule['mask']);acts.append(np.bitwise_and(np.right_shift(mask,index),1))
    return np.column_stack(acts)


def simulate_target(policy,target,models,plan):
    p=plan['policy'];T=len(plan['stages']);n=len(target.x)
    rate=np.zeros((n,T));flips=np.zeros(n);means={b['state']:np.zeros(n) for b in p.get('state_bounds',[])}
    for scenario in plan['target_scenarios']:
        prob=float(scenario['weight']);actions=np.zeros((n,T),dtype=int);state={}
        for t,rule in enumerate(policy['stages']):
            xbit=(target.x[:,plan['feature_order'].index(rule['feature'])]>float(rule['threshold'])).astype(int)
            if t:
                sbit=(state[rule['state_feature']]>float(rule['state_threshold'])).astype(int)
                index=4*actions[:,t-1]+2*xbit+sbit
            else:index=xbit
            actions[:,t]=np.bitwise_and(np.right_shift(int(rule['mask']),index),1)
            if t<T-1:
                hist=[target.x]
                for h in range(t):
                    hist.append(actions[:,h,None]);hist.extend(state[name][:,None] for name in plan['stages'][h]['states_after'])
                H=np.column_stack(hist)
                X=np.column_stack([np.ones(n),H,actions[:,t]])
                for j,info in enumerate(models[t]['states']):
                    state[info['name']]=X@info['coef']+float(scenario['shocks'][t][j])*info['sd']
        rate+=prob*actions
        if T>1:flips+=prob*np.mean(actions[:,1:]!=actions[:,:-1],axis=1)
        for name in means:means[name]+=prob*state[name]
    avg=[float(rate[:,t].mean()) for t in range(T)];switch=float(flips.mean());cost=float(np.dot(avg,p['costs']))
    safe=all(float(lower)-1e-12<=x<=float(upper)+1e-12 for x,lower,upper in zip(avg,p['min_stage_rates'],p['max_stage_rates']))
    safe &=cost<=p['max_expected_cost']+1e-12 and switch<=p['max_switch_rate']+1e-12
    group={}
    for b in p['group_stage_bounds']:
        mask=np.asarray(target.groups)==b['group'];v=float(rate[mask,int(b['stage'])].mean())
        key='s'+str(b['stage'])+':'+str(b['group']);group[key]=v
        safe &=float(b['lower'])-1e-12<=v<=float(b['upper'])+1e-12
    state_avg={name:float(value.mean()) for name,value in means.items()}
    for b in p.get('state_bounds',[]):
        v=state_avg[b['state']];safe &=float(b['lower'])-1e-12<=v<=float(b['upper'])+1e-12
    return bool(safe),avg,cost,switch,group,state_avg


class Recursion:
    """A fully owned training world, with no row-cache from another world."""
    def __init__(self,clinic,models,plan):
        self.clinic=clinic;self.models=models;self.plan=plan
        self.eligible=~np.isin(clinic.fold,models['excluded'])
        self.actions=[];self.dropout=[None]
        self.continuation=[]
        clip=float(plan['clip']);T=len(plan['stages'])
        for t in range(T):
            design,names,_,_=regression_spec(clinic,plan,'e'+str(t))
            p=np.clip(predict(design,names,models['e'+str(t)],'e'+str(t),plan),clip,1-clip)
            self.actions.append(np.where(clinic.a[:,t]==1,p,1-p))
        for t in range(1,T+1):
            design,names,_,_=regression_spec(clinic,plan,'c'+str(t))
            self.dropout.append(np.clip(predict(design,names,models['c'+str(t)],'c'+str(t),plan),clip,1-clip))
        self.q_design,self.q_names,_,_=regression_spec(clinic,plan,'q')
        self.q_observed=predict(self.q_design,self.q_names,models['q'],'q',plan)
        for t in range(T-1):
            H,_=history_cols(clinic,plan,t)
            design=np.column_stack([np.ones(len(H)),H]);cells=[]
            for treatment in (0,1):
                cell=self.eligible&(clinic.r[:,t]>0)&(clinic.r[:,t+1]>0)&(clinic.a[:,t]==treatment)
                cells.append(cell)
            # A continuation regression is a linear operator in its candidate-specific
            # pseudo-outcome.  Cache the world-local projection; not a prediction from
            # another cross-fitting world.
            maps=[]
            for cell in cells:
                if not np.any(cell):raise ValueError('empty continuation group')
                XX=design[cell]
                lam=float(plan['ridge_continuation'][t]);pen=np.diag([0.]+[lam]*(XX.shape[1]-1))
                proj=design@np.linalg.solve(XX.T@XX/len(XX)+pen,XX.T/len(XX))
                maps.append(proj)
            self.continuation.append((design,cells,maps))

    def influence(self,regime,D=None):
        study=self.clinic;T=len(self.plan['stages'])
        if D is None:D=decision_on_site(regime,study,self.plan)
        Z=self.q_design.copy();Z[:, -1-len(self.plan['terminal_interactions'])]=D[:,-1]
        for j,name in enumerate(self.plan['terminal_interactions']):
            Z[:,-len(self.plan['terminal_interactions'])+j]=D[:,-1]*named(study,self.plan,name)
        counterfactual=predict(Z,self.q_names,self.models['q'],'q',self.plan)
        observed=study.a[:,-1]==D[:,-1]
        U=counterfactual+observed/self.actions[-1]*study.r[:,-1]/self.dropout[-1]*(study.y-self.q_observed)
        U=np.where(study.r[:,-2]>0,U,0.0)
        for t in reversed(range(T-1)):
            Z,cells,maps=self.continuation[t]
            cf=[projection@U[cell] for projection,cell in zip(maps,cells)]
            intervention=np.where(D[:,t]>0,cf[1],cf[0]);observed=np.where(study.a[:,t]>0,cf[1],cf[0])
            correction=(study.a[:,t]==D[:,t])/self.actions[t]*study.r[:,t+1]/self.dropout[t+1]*(U-observed)
            U=np.where(study.r[:,t]>0,intervention+correction,0.)
        return U


def clustered(scores,w,key,mask=None):
    if mask is None:mask=np.ones(len(scores),bool)
    v=w[mask]/np.sum(w[mask]);phi=scores[mask];estimate=float(np.dot(v,phi))
    grouped={}
    for k,term in zip(np.asarray(key)[mask],v*(phi-estimate)):
        grouped[k]=grouped.get(k,0.)+float(term)
    n=len(grouped);se=math.sqrt(n/(n-1)*sum(u*u for u in grouped.values())) if n>1 else 0.0
    return estimate,se,grouped


def stitch(policy,contexts,clinics,config,outer_fold=None):
    parts=[]
    for si,clinic in enumerate(clinics):
        D=decision_on_site(policy,clinic,config)
        result=np.zeros(len(clinic.x))
        for f in range(config['folds']):
            if f==outer_fold:continue
            key=(min(f,outer_fold),max(f,outer_fold)) if outer_fold is not None else (f,)
            raw=contexts[si][key].influence(policy,D)
            result[clinic.fold==f]=raw[clinic.fold==f]
        parts.append(result)
    return np.concatenate(parts)


def full_report(request):
    plan=request['config'];spec=request['cohorts'];T=len(plan['stages']);F=plan['folds']
    assert plan['data_release']==spec['data_release']
    sites=[ingest(d,plan) for d in spec['sources']];target=ingest(spec['target'],plan,target=True)
    honest=bool(plan['selection']['honest']);worlds=[];exposed=[]
    for site in sites:
        worlds_here={};models=[]
        for f in range(F):
            model=nuisance_fit(site,plan,{f});worlds_here[(f,)]=model
            models.append({'fold':f,'selected':model['selected'],**{key:value for key,value in model.items() if key not in ('excluded','selected')}})
        if honest:
            for f in range(F):
                for h in range(f+1,F):worlds_here[(f,h)]=nuisance_fit(site,plan,{f,h})
        worlds.append(worlds_here);exposed.append(models)
        if os.environ.get('AUDIT_PROGRESS'):print('site fit',site.site,'worlds',len(worlds_here),'time',time.time(),file=sys.stderr,flush=True)
    lam,weights,residual=transport(sites,target,plan)
    if os.environ.get('AUDIT_PROGRESS'):print('transport',time.time(),file=sys.stderr,flush=True)
    full_trans=transitions(sites,weights,plan)
    fold_trans=[transitions(sites,weights,plan,f) for f in range(F)] if honest else []
    contexts=[{key:Recursion(site,model,plan) for key,model in table.items()} for site,table in zip(sites,worlds)]
    clust=np.asarray([s.site+'|'+key for s in sites for key in s.clusters])
    all_folds=np.concatenate([site.fold for site in sites]);candidate=plan['policy_candidates'];tie=plan['policy']['tie_tolerance']
    if os.environ.get('AUDIT_PROGRESS'):print('contexts ready',time.time(),file=sys.stderr,flush=True)
    def choice(world,omit,feas_models,tie_tol):
        best=None;feasible=0
        for i,regime in enumerate(candidate):
            if os.environ.get('AUDIT_PROGRESS') and i%25==0:print('choice',omit,i,'/',len(candidate),time.time(),file=sys.stderr,flush=True)
            info=simulate_target(regime,target,feas_models,plan)
            if not info[0]:continue
            feasible+=1
            scores=stitch(regime,contexts,sites,plan,omit)
            subset=None if omit is None else all_folds!=omit
            mean,se,_=clustered(scores,weights,clust,subset)
            objective=mean-plan['lcb_z']*se
            if best is None or objective>best[2]+tie_tol or (abs(objective-best[2])<=tie_tol and regime['id']<best[0]['id']):
                best=(regime,info,objective,mean,se,scores)
        if best is None:raise RuntimeError('no feasible policy')
        return best,feasible
    deploy,nfeasible=choice(worlds,None,full_trans,tie)
    deployment,info,objective,mean,se,dphi=deploy
    chosen={}
    if honest:
        for f in range(F):
            local,_=choice(worlds,f,fold_trans[f],plan['selection']['tie_tolerance'])
            chosen[f]=local[0]
        phi_parts=[]
        for index,clinic in enumerate(sites):
            phi=np.zeros(len(clinic.x))
            for f in range(F):
                regression=contexts[index][(f,)]
                v=regression.influence(chosen[f]);phi[clinic.fold==f]=v[clinic.fold==f]
            phi_parts.append(phi)
        phi=np.concatenate(phi_parts)
    else:chosen={f:deployment for f in range(F)};phi=dphi
    val,serr,_=clustered(phi,weights,clust)
    report_value={'estimate':val,'se':serr,'lcb':val-plan['lcb_z']*serr,'clusters':len(set(clust))}
    contrib={}
    for k,v in zip(clust,weights*(phi-val)):contrib[k]=contrib.get(k,0.)+float(v)
    seed=plan['bootstrap_seed'];values=[]
    for iteration in range(plan['bootstrap_reps']):
        values.append(val+sum((1 if hashlib.sha256(f'{seed}|{iteration}|{k}'.encode()).digest()[0]&1 else -1)*u for k,u in contrib.items()))
    vals=np.asarray(values);q=np.quantile(vals,[.025,.5,.975])
    boot={'reps':len(vals),'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'quantiles':{'0.025':float(q[0]),'0.5':float(q[1]),'0.975':float(q[2])}}
    sig=[]
    for action in (0,1):
        resid=[]
        for index,clinic in enumerate(sites):
            for f in range(F):
                world=contexts[index][(f,)]
                eligible=(clinic.fold==f)&(clinic.r[:,-1]==1)&(clinic.a[:,-1]==action)
                resid.extend((clinic.y[eligible]-world.q_observed[eligible]).tolist())
        sig.append(float(np.sqrt(np.mean(np.square(resid)))))
    leverage=[]
    for index,clinic in enumerate(sites):
        z=np.zeros(len(clinic.x))
        for f in range(F):
            world=contexts[index][(f,)]
            D=decision_on_site(chosen[f],clinic,plan)
            product=np.prod(world.actions,axis=0)
            match=np.ones(len(clinic.x),bool)
            for t in range(T):match &=clinic.a[:,t]==D[:,t]
            for s in range(1,T):product*=world.dropout[s]
            shift=np.where(D[:,-1]>0,sig[1],-sig[0])
            hold=clinic.fold==f
            z[hold]=np.where(clinic.r[hold,T-1]>0,match[hold]/product[hold]*(1-world.dropout[T][hold])*shift[hold],0.)
        leverage.append(z)
    lev=float(np.dot(weights,np.concatenate(leverage)));gamma=float(plan['sensitivity_gamma'])
    curve=[{'delta':float(d),'value':val+float(d)*lev} for d in (-gamma,-gamma/2,0,gamma/2,gamma)]
    sensitivity={'gamma':gamma,'sigma0':sig[0],'sigma1':sig[1],'lower':min(v['value'] for v in curve),'upper':max(v['value'] for v in curve),'curve':curve,'leverage':lev}
    ok,stagerates,cost,switch,group,state_avg=info
    policy={'id':deployment['id'],'candidate':deployment,'value':mean,'se':se,'objective':objective,'stage_rates':stagerates,'expected_cost':cost,'switch_rate':switch,'group_stage_rates':group,'state_means':state_avg,'evaluated_candidates':len(candidate),'feasible_candidates':nfeasible}
    kinds=['e'+str(t) for t in range(T)]+['c'+str(t) for t in range(1,T+1)]+['q']
    ridgecounts={k:{} for k in kinds};basisc={k:{} for k in kinds}
    for cell in exposed:
        for world in cell:
            for name,choice in world['selected'].items():
                lamkey=str(choice['lambda']);basiskey=choice['basis']
                ridgecounts[name][lamkey]=ridgecounts[name].get(lamkey,0)+1
                basisc[name][basiskey]=basisc[name].get(basiskey,0)+1
    model={'feature_order':plan['feature_order'],'stages':T,'state_dimensions':[len(x['states_after']) for x in plan['stages'][:-1]],'balance_lambda':lam.tolist(),'balance_residual':residual,'transitions':[{'stage':v['stage'],'states':[{'name':r['name'],'coef':r['coef'].tolist(),'sd':r['sd']} for r in v['states']]} for v in full_trans],'sites':[{'site_id':site.site,'schema_id':site.schema,'fold_models':m} for site,m in zip(sites,exposed)]}
    audit={'data_release':plan['data_release'],'source_sites':[s.site for s in sites],'source_schemas':[s.schema for s in sites],'target_schema':target.schema,'source_rows':int(sum(len(s.x) for s in sites)),'target_rows':int(len(target.x)),'features':len(plan['feature_order']),'folds':F,'stages':T,'state_dimensions':model['state_dimensions'],'clusters':len(set(clust)),'candidates':len(candidate),'honest_selection':honest,'selection_ids':[{'fold':f,'id':chosen[f]['id']} for f in range(F)],'selected_ridge_counts':ridgecounts,'selected_basis_counts':basisc}
    return {'model':model,'value':report_value,'bootstrap':boot,'sensitivity':sensitivity,'policy':policy,'audit':audit}
