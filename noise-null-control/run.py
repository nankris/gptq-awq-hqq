"""Unstructured-noise null for the score-gap pattern (frozen in PLAN.md, 2026-10-26 second pass)."""
import argparse, csv, json, time, resource
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reps',type=int,default=500);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);t0=time.perf_counter()
r=Path('quant-noninferiority/results');methods=['bf16','gptq','awq','hqq']
raw={m:sorted(json.loads((r/f'{m}_predictions.json').read_text()),key=lambda x:x['item_id']) for m in methods}
n=len(raw['bf16']);assert n==15214
W=max(len(x['scores']) for x in raw['bf16']);S=np.full((n,W),-np.inf)
for i,x in enumerate(raw['bf16']):S[i,:len(x['scores'])]=x['scores']
gold=np.array([x['gold'] for x in raw['bf16']]);base_pred=S.argmax(1);base_c=(base_pred==gold).astype(int)
quart=np.array([int(float(row['quartile'])) for row in csv.DictReader(open('decision-stability/results/items.csv'))])
assert (quart.shape[0]==n)
obs={}
for m in methods[1:]:
    c=np.array([x['correct'] for x in raw[m]]);pr=np.array([x['prediction'] for x in raw[m]]);d=c-base_c
    obs[m]=dict(ans_change=float(np.mean(pr!=base_pred)*100),delta_pp=float(d.mean()*100),flip=float(np.mean(d!=0)*100),
      q1_flip=float(np.mean(d[quart==1]!=0)*100),q4_flip=float(np.mean(d[quart==4]!=0)*100),
      q1_net=int(d[quart==1].sum()),q2_net=int(d[quart==2].sum()))
valid=np.isfinite(S)
sd_item=np.array([np.std(S[i][valid[i]]) for i in range(n)])
def stats(pred):
    c=(pred==gold).astype(int);d=c-base_c
    return np.array([np.mean(pred!=base_pred)*100,d.mean()*100,np.mean(d!=0)*100,np.mean(d[quart==1]!=0)*100,np.mean(d[quart==4]!=0)*100,d[quart==1].sum(),d[quart==2].sum()])
names=['ans_change','delta_pp','flip','q1_flip','q4_flip','q1_net','q2_net']
def sim(s,rng,scale):
    z=rng.standard_normal(S.shape)*(s*(sd_item[:,None] if scale else 1.0))
    return (np.where(valid,S+z,-np.inf)).argmax(1)
def fit(target,scale):
    lo,hi=0.0,5.0
    for _ in range(30):
        mid=(lo+hi)/2;rng=np.random.default_rng(777)
        v=np.mean([stats(sim(mid,rng,scale))[0] for _ in range(20)])
        lo,hi=(mid,hi) if v<target else (lo,mid)
    return (lo+hi)/2
out={'observed':obs,'reps':a.reps,'seed':20261026,'null':{}}
for scale,label in [(False,'iid_constant_sd'),(True,'sd_proportional_to_item_score_sd')]:
    out['null'][label]={}
    for m in methods[1:]:
        s=fit(obs[m]['ans_change'],scale);rng=np.random.default_rng(20261026)
        R=np.array([stats(sim(s,rng,scale)) for _ in range(a.reps)])
        res={'sigma':s,'stats':{}}
        for j,nm in enumerate(names):
            lo,hi=np.percentile(R[:,j],[2.5,97.5]);o=obs[m][nm]
            res['stats'][nm]={'observed':o,'null_mean':float(R[:,j].mean()),'null_lo':float(lo),'null_hi':float(hi),'verdict':'consistent with noise null' if lo<=o<=hi else 'differs from noise null'}
        out['null'][label][m]=res
(a.output/'summary.json').write_text(json.dumps(out,indent=2))
prov={'elapsed_seconds':time.perf_counter()-t0,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024};(a.output/'provenance.json').write_text(json.dumps(prov));print(prov)
for label,d in out['null'].items():
    print(label)
    for m,res in d.items():
        print(' ',m,'sigma=%.3f'%res['sigma'])
        for nm,v in res['stats'].items():print('    %-10s obs=%8.2f null=%8.2f [%8.2f,%8.2f] %s'%(nm,v['observed'],v['null_mean'],v['null_lo'],v['null_hi'],v['verdict']))
