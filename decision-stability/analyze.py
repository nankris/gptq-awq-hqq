"""Reproduce frozen retrospective analyses without loading model weights."""
import argparse, csv, hashlib, json, time, resource
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=20000);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False); start=time.perf_counter()
r=Path('quant-noninferiority/results'); methods=['bf16','gptq','awq','hqq']
raw={m:sorted(json.loads((r/f'{m}_predictions.json').read_text()),key=lambda x:x['item_id']) for m in methods}
data=json.loads((r/'data.json').read_text())['items']; n=len(data); assert n==15214
for m,rows in raw.items():
 assert [x['item_id'] for x in rows]==list(range(n))
 for i,x in enumerate(rows):
  assert (x['gold'],x['dataset'],x['source_index'])==(data[i]['gold'],data[i]['dataset'],data[i]['source_index'])
  assert np.isfinite(x['scores']).all() and x['prediction']==int(np.argmax(x['scores']))
  assert x['correct']==int(x['prediction']==x['gold'])
c={m:np.array([x['correct'] for x in raw[m]]) for m in methods}
pred={m:np.array([x['prediction'] for x in raw[m]]) for m in methods}
gap={m:np.array([sorted(x['scores'])[-1]-sorted(x['scores'])[-2] for x in raw[m]]) for m in methods}
mask=np.array([x['dataset']=='mmlu' for x in data]); subjects=sorted({x['subject'] for x in data if x['dataset']=='mmlu'})
sm=[np.array([x['dataset']=='mmlu' and x['subject']==s for x in data]) for s in subjects]; sizes=np.array([s.sum() for s in sm]);rng=np.random.default_rng(20261024)
cluster=rng.multinomial(len(sm),np.ones(len(sm))/len(sm),size=a.draws)
boot={}; out={'n':n,'draws':a.draws,'seed':20261024,'dataset_counts':{'mmlu':int(mask.sum()),'arc':int((~mask).sum())},'comparisons':{},'quartiles':{},'fragility':{}}
def draws(d):
 cnt=np.array([(d==v).sum() for v in [-1,0,1]]); z=rng.multinomial(len(d),cnt/len(d),size=a.draws);return (z[:,2]-z[:,0])/len(d)*100

def estimate(v,d):
 lo,hi=np.percentile(d,[2.5,97.5]);return {'delta_pp':float(v),'ci95':[float(lo),float(hi)],'margin_verdict':'within' if lo>-1 else 'exceeds' if hi<-1 else 'unresolved'}
for q,b in [('gptq','bf16'),('awq','bf16'),('hqq','bf16'),('hqq','gptq'),('awq','gptq')]:
 key=q+'-'+b;d=c[q]-c[b];dm=draws(d[mask]);da=draws(d[~mask]);ds=np.array([d[s].sum() for s in sm]);dc=(cluster@ds)/(cluster@sizes)*100;row={}
 for name,w in [('item_weight',mask.mean()),('equal_dataset',.5)]:
  v=100*(w*d[mask].mean()+(1-w)*d[~mask].mean())
  for kind,z in [('iid',dm),('cluster',dc)]:
   vals=w*z+(1-w)*da;boot[key+'_'+name+'_'+kind]=vals;row[name+'_'+kind]=estimate(v,vals)
 row['mmlu']=estimate(d[mask].mean()*100,dm);row['arc']=estimate(d[~mask].mean()*100,da)
 row['mmlu_subject_macro_delta_pp']=float(np.mean(ds/sizes)*100);out['comparisons'][key]=row
order=np.lexsort((np.arange(n),gap['bf16'])); bins=np.empty(n,dtype=int)
for j,ix in enumerate(np.array_split(order,4)):bins[ix]=j

def wilson(k,n):
 z=1.959963984540054;ph=k/n;den=1+z*z/n;mid=(ph+z*z/(2*n))/den;h=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den;return [100*(mid-h),100*(mid+h)]
for m in methods[1:]:
 d=c[m]-c['bf16']; rows=[]
 for j in range(4):
  ix=bins==j;k=int(np.count_nonzero(d[ix]));nn=int(ix.sum());rows.append({'quartile':j+1,'n':nn,'gap_min':float(gap['bf16'][ix].min()),'gap_max':float(gap['bf16'][ix].max()),'churn_pct':100*k/nn,'churn_ci95':wilson(k,nn),'gains':int((d[ix]==1).sum()),'losses':int((d[ix]==-1).sum()),'answer_changes':int((pred[m][ix]!=pred['bf16'][ix]).sum()),'delta_pp':float(d[ix].mean()*100)})
 keep=bins>0;dr=draws(d[keep]);boot[m+'_exclude_lowest']=dr
 out['quartiles'][m]={'bins':rows,'concentration_supported':bool(rows[0]['churn_ci95'][0]>rows[-1]['churn_ci95'][1]),'retained':{'n':int(keep.sum()),**estimate(d[keep].mean()*100,dr)},'total_gains':int((d==1).sum()),'total_losses':int((d==-1).sum()),'churn_pct':float(np.mean(d!=0)*100),'answer_change_pct':float(np.mean(pred[m]!=pred['bf16'])*100)}
for m in methods:out['fragility'][m]={str(e):{'uncertified_n':int((gap[m]<=2*e).sum()),'uncertified_pct':float(np.mean(gap[m]<=2*e)*100)} for e in [.01,.05,.1,.22]}
with (a.output/'items.csv').open('w') as f:
 fields=['item_id','dataset','subject','bf16_gap','quartile']+[m+'_'+k for m in methods for k in ['correct','prediction','gap']];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i,x in enumerate(data):
  row={'item_id':i,'dataset':x['dataset'],'subject':x['subject'],'bf16_gap':gap['bf16'][i],'quartile':int(bins[i])+1};row.update({m+'_'+k:float((c if k=='correct' else pred if k=='prediction' else gap)[m][i]) for m in methods for k in ['correct','prediction','gap']});w.writerow(row)
with (a.output/'subjects.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['subject','n']+[m+'_delta_pp' for m in methods[1:]])
 for s,ix in zip(subjects,sm):w.writerow([s,int(ix.sum())]+[100*(c[m][ix]-c['bf16'][ix]).mean() for m in methods[1:]])
np.savez_compressed(a.output/'bootstrap.npz',**boot)
(a.output/'summary.json').write_text(json.dumps(out,indent=2))
files=[r/'data.json']+[r/f'{m}_predictions.json' for m in methods]+[Path(__file__),Path('PLAN.md')]
prov={'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'elapsed_seconds':time.perf_counter()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'numpy':np.__version__}
(a.output/'provenance.json').write_text(json.dumps(prov,indent=2));print(json.dumps(prov,indent=2))
