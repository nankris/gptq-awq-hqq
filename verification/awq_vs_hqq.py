"""Paired AWQ-minus-HQQ and GPTQ-minus-HQQ accuracy difference, subject-cluster bootstrap (same scheme as decision-stability/analyze.py), seed 20261026."""
import json, numpy as np
from pathlib import Path
R=Path('quant-noninferiority/results');data=json.loads((R/'data.json').read_text())['items']
c={m:np.array([x['correct'] for x in sorted(json.loads((R/f'{m}_predictions.json').read_text()),key=lambda x:x['item_id'])]) for m in ['gptq','awq','hqq']}
mask=np.array([x['dataset']=='mmlu' for x in data]);subj=sorted({x['subject'] for x in data if x['dataset']=='mmlu'})
sm=[np.array([x['dataset']=='mmlu' and x['subject']==s for x in data]) for s in subj];sizes=np.array([s.sum() for s in sm]);rng=np.random.default_rng(20261026);D=20000
cl=rng.multinomial(57,np.ones(57)/57,size=D);w=mask.mean();out={}
for a in ['awq','gptq']:
    d=c[a]-c['hqq'];ds=np.array([d[s].sum() for s in sm]);dm=(cl@ds)/(cl@sizes)
    arc=d[~mask];cnt=np.array([(arc==v).sum() for v in [-1,0,1]]);z=rng.multinomial(len(arc),cnt/len(arc),size=D);da=(z[:,2]-z[:,0])/len(arc)
    v=100*(w*dm+(1-w)*da);out[a+'-hqq']={'delta_pp':float(100*(w*d[mask].mean()+(1-w)*d[~mask].mean())),'ci95':np.percentile(v,[2.5,97.5]).tolist()}
json.dump(out,open('verification/awq_vs_hqq.json','w'),indent=1);print(out)
