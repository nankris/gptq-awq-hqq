"""Dataset-conditioned decision stability and exhaustive subject influence."""
import argparse, csv, hashlib, json, resource, time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=20000);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
source=Path('decision-stability/results/items.csv')
rows=list(csv.DictReader(source.open())); n=len(rows); assert n==15214
methods=['gptq','awq','hqq'];base=np.array([int(float(r['bf16_correct'])) for r in rows])
d={m:np.array([int(float(r[m+'_correct'])) for r in rows])-base for m in methods}
gap=np.array([float(r['bf16_gap']) for r in rows]);rng=np.random.default_rng(20261025)
def wilson(k,n):
 z=1.959963984540054;v=k/n;mid=(v+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(v*(1-v)/n+z*z/(4*n*n))/(1+z*z/n)
 return [100*(mid-half),100*(mid+half)]
def estimate(x):
 counts=np.array([(x==v).sum() for v in [-1,0,1]]); draws=rng.multinomial(len(x),counts/len(x),size=a.draws);vals=100*(draws[:,2]-draws[:,0])/len(x)
 return {'n':len(x),'delta_pp':float(x.mean()*100),'ci95':np.percentile(vals,[2.5,97.5]).tolist()},vals
out={'n':n,'draws':a.draws,'seed':20261025,'datasets':{},'influence':{}};bins=[];boot={};assignment=[]
for dataset in ['mmlu','arc']:
 ix=np.array([i for i,r in enumerate(rows) if r['dataset']==dataset]);order=ix[np.lexsort((ix,gap[ix]))];groups=np.array_split(order,4);out['datasets'][dataset]={}
 for j,g in enumerate(groups):
  assignment.extend({'item_id':int(i),'dataset':dataset,'within_dataset_quartile':j+1} for i in g)
 for m in methods:
  records=[]
  for j,g in enumerate(groups):
   x=d[m][g]; k=int((x!=0).sum()); ci=wilson(k,len(g));rec={'dataset':dataset,'method':m,'quartile':j+1,'n':len(g),'gains':int((x==1).sum()),'losses':int((x==-1).sum()),'churn_pct':100*k/len(g),'ci_low':ci[0],'ci_high':ci[1]};records.append(rec);bins.append(rec)
  est,vals=estimate(d[m][np.concatenate(groups[1:])]);boot[dataset+'_'+m]=vals
  out['datasets'][dataset][m]={'quartiles':records,'concentration_supported':bool(records[0]['ci_low']>records[-1]['ci_high']),'retained':est}
subjects=sorted({r['subject'] for r in rows if r['dataset']=='mmlu'});influence=[]
for subject in subjects:
 keep=np.array([not(r['dataset']=='mmlu' and r['subject']==subject) for r in rows])
 for m,x in {**d,'hqq-gptq':d['hqq']-d['gptq']}.items():
  influence.append({'removed_subject':subject,'method':m,'retained_n':int(keep.sum()),'delta_pp':float(x[keep].mean()*100),'shift_pp':float((x[keep].mean()-x.mean())*100)})
for m in methods+['hqq-gptq']:
 rs=[r for r in influence if r['method']==m];out['influence'][m]={'min_delta_pp':min(r['delta_pp'] for r in rs),'max_delta_pp':max(r['delta_pp'] for r in rs),'largest_shift':max(rs,key=lambda r:abs(r['shift_pp']))}
out['all_datasets_concentration']={m:all(out['datasets'][s][m]['concentration_supported'] for s in ['mmlu','arc']) for m in methods}
out['hqq_all_deletions_below_minus_one']=bool(out['influence']['hqq']['max_delta_pp'] < -1)
for name,records in [('quartiles',bins),('influence',influence),('assignments',assignment)]:
 with (a.output/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
np.savez_compressed(a.output/'bootstrap.npz',**boot)
(a.output/'summary.json').write_text(json.dumps(out,indent=2))
prov={'elapsed_seconds':time.perf_counter()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [source,Path(__file__),Path('PLAN.md')]},'numpy':np.__version__}
(a.output/'provenance.json').write_text(json.dumps(prov,indent=2));print(json.dumps(prov))
