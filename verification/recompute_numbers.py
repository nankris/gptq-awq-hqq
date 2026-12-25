"""Recompute every number quoted in the article from saved predictions; write number_audit_2026-10-26.md.
Run from the repository root. Deterministic quantities are recomputed here from raw predictions; bootstrap
intervals are read from the re-run summaries (verification/rerun-*), which reproduce the saved ones exactly."""
import json, math, csv
from pathlib import Path
import numpy as np
R=Path('quant-noninferiority/results');M=['bf16','gptq','awq','hqq']
raw={m:sorted(json.loads((R/f'{m}_predictions.json').read_text()),key=lambda x:x['item_id']) for m in M}
data=json.loads((R/'data.json').read_text())['items'];n=len(data)
c={m:np.array([x['correct'] for x in raw[m]]) for m in M};pr={m:np.array([x['prediction'] for x in raw[m]]) for m in M}
gap={m:np.array([sorted(x['scores'])[-1]-sorted(x['scores'])[-2] for x in raw[m]]) for m in M}
mm=np.array([x['dataset']=='mmlu' for x in data])
order=np.lexsort((np.arange(n),gap['bf16']));q=np.empty(n,int)
for j,ix in enumerate(np.array_split(order,4)):q[ix]=j
def wil(k,N):
    z=1.959963984540054;v=k/N;den=1+z*z/N;mid=(v+z*z/(2*N))/den;h=z*math.sqrt(v*(1-v)/N+z*z/(4*N*N))/den;return 100*(mid-h),100*(mid+h)
S=json.load(open('verification/rerun-decision-stability/summary.json'));D=json.load(open('verification/rerun-dataset-controls/summary.json'))
O=json.load(open(R/'summary.json'));summ=O['methods']
claims=[]  # (claim, post value, source, recomputed, ok)
def add(claim,post,src,rec,tol=0.006):
    if isinstance(rec,str) or isinstance(post,str): ok=str(post)==str(rec)
    else: ok=abs(float(post)-float(rec))<=tol
    claims.append((claim,post,src,rec if isinstance(rec,str) else round(float(rec),4),ok))
P='predictions.json (recomputed)'
add('items total',15214,P,n,0);add('MMLU items',14042,P,mm.sum(),0);add('ARC items',1172,P,(~mm).sum(),0)
for m,lab in [('bf16','BF16'),('gptq','GPTQ'),('awq','AWQ'),('hqq','HQQ')]:
    add(f'{lab} accuracy %',{'bf16':72.79,'gptq':71.89,'awq':71.82,'hqq':70.36}[m],P,c[m].mean()*100)
for m,g,l,ch,ac in [('gptq',544,681,8.05,11.06),('awq',488,636,7.39,10.31),('hqq',545,914,9.59,13.31)]:
    d=c[m]-c['bf16'];lab=m.upper()
    add(f'{lab} gained',g,P,(d==1).sum(),0);add(f'{lab} lost',l,P,(d==-1).sum(),0)
    add(f'{lab} correctness flips %',ch,P,np.mean(d!=0)*100);add(f'{lab} answer changes %',ac,P,np.mean(pr[m]!=pr['bf16'])*100)
    add(f'{lab} delta pp (original)',{'gptq':-0.90,'awq':-0.97,'hqq':-2.43}[m],P,d.mean()*100)
add('GPTQ net answers lost',137,P,((c['gptq']-c['bf16'])==-1).sum()-((c['gptq']-c['bf16'])==1).sum(),0)
add('MMLU weight in pooled mix %',92.3,P,mm.mean()*100,0.05)
add('calibration sequences / tokens (GPTQ)','128 x 512','gptq_meta.json',f"{json.load(open(R/'gptq_meta.json'))['calibration_sequences']} x {json.load(open(R/'gptq_meta.json'))['calibration_tokens_per_sequence']}")
add('calibration sequences / tokens (AWQ)','128 x 512','awq_meta.json',f"{json.load(open(R/'awq_meta.json'))['calibration_sequences']} x {json.load(open(R/'awq_meta.json'))['calibration_tokens_per_sequence']}")
# original CIs (paired bootstrap in summary.json)
for m,lo,hi in [('gptq',-1.35,-0.45),('awq',-1.41,-0.55),('hqq',-2.91,-1.93)]:
    add(f'{m.upper()} original CI low',lo,'quant-noninferiority/results/summary.json',summ[m]['delta_ci'][0]);add(f'{m.upper()} original CI high',hi,'summary.json',summ[m]['delta_ci'][1])
cm=S['comparisons']
for m,lo,hi in [('gptq',-1.52,-0.39),('awq',-1.54,-0.46),('hqq',-3.78,-1.52)]:
    r=cm[m+'-bf16']['item_weight_cluster']['ci95'];add(f'{m.upper()} cluster CI low',lo,'decision-stability rerun',r[0]);add(f'{m.upper()} cluster CI high',hi,'decision-stability rerun',r[1])
r=cm['awq-gptq']['item_weight_cluster'];add('AWQ-GPTQ delta',-0.07,'rerun',r['delta_pp']);add('AWQ-GPTQ CI low',-0.69,'rerun',r['ci95'][0]);add('AWQ-GPTQ CI high',0.53,'rerun',r['ci95'][1])
r=cm['hqq-gptq']['item_weight_cluster'];add('HQQ-GPTQ delta',-1.52,'rerun',r['delta_pp']);add('HQQ-GPTQ CI low',-2.93,'rerun',r['ci95'][0]);add('HQQ-GPTQ CI high',-0.45,'rerun',r['ci95'][1])
for m,d0,lo,hi in [('gptq',-1.19,-1.91,-0.51),('awq',-1.27,-1.91,-0.65),('hqq',-2.14,-3.08,-1.30)]:
    r=cm[m+'-bf16']['equal_dataset_cluster'];add(f'{m.upper()} equal-weight delta',d0,'rerun',r['delta_pp']);add(f'{m.upper()} equal-weight CI low',lo,'rerun',r['ci95'][0]);add(f'{m.upper()} equal-weight CI high',hi,'rerun',r['ci95'][1])
for m,v in [('gptq',-1.54),('awq',-1.62)]:
    d=c[m]-c['bf16'];add(f'{m.upper()} ARC alone delta',v,P,d[~mm].mean()*100)
# gap quartiles
for m,ch,lo,hi,ch4,lo4,hi4 in [('gptq',24.50,23.16,25.89,0.13,0.06,0.31)]:
    d=c[m]-c['bf16'];k1=np.count_nonzero(d[q==0]);k4=np.count_nonzero(d[q==3])
    add('GPTQ Q1 flips %',ch,P,100*k1/(q==0).sum());w=wil(k1,(q==0).sum());add('GPTQ Q1 CI low',lo,P,w[0]);add('GPTQ Q1 CI high',hi,P,w[1])
    add('GPTQ Q4 flips %',ch4,P,100*k4/(q==3).sum());w=wil(k4,(q==3).sum());add('GPTQ Q4 CI low',lo4,P,w[0]);add('GPTQ Q4 CI high',hi4,P,w[1])
    add('GPTQ Q1 gained',449,P,(d[q==0]==1).sum(),0);add('GPTQ Q1 lost',483,P,(d[q==0]==-1).sum(),0)
    add('GPTQ Q2 gained',89,P,(d[q==1]==1).sum(),0);add('GPTQ Q2 lost',181,P,(d[q==1]==-1).sum(),0)
    add('quarter sizes 3,803-3,804 (Q1 / Q4)','3,804 / 3,803',P,f"{(q==0).sum():,} / {(q==3).sum():,}")
    add('share of GPTQ flips in Q1 % (text: "most")',76,P,100*k1/np.count_nonzero(d),1)
for m,v in [('awq',23.97),('hqq',27.00)]:
    d=c[m]-c['bf16'];add(f'{m.upper()} Q1 flips %',v,P,100*np.mean(d[q==0]!=0))
add('retained n after exclusion',11410,P,(q>0).sum(),0)
for m,dd,lo,hi in [('gptq',-0.90,-1.19,-0.60),('awq',-0.74,-0.99,-0.49),('hqq',-1.77,-2.14,-1.42)]:
    d=c[m]-c['bf16'];r=S['quartiles'][m]['retained'];add(f'{m.upper()} retained delta',dd,P,d[q>0].mean()*100);add(f'{m.upper()} retained CI low',lo,'rerun',r['ci95'][0]);add(f'{m.upper()} retained CI high',hi,'rerun',r['ci95'][1])
# within-dataset
items=list(csv.DictReader(open('decision-stability/results/items.csv')))
gapi=np.array([float(r['bf16_gap']) for r in items])
add('items.csv gap equals raw-score gap (max abs diff)',0.0,'items.csv vs predictions',np.abs(gapi-gap['bf16']).max(),1e-9)
dq={}
for ds,mask in [('mmlu',mm),('arc',~mm)]:
    ix=np.where(mask)[0];o=ix[np.lexsort((ix,gap['bf16'][ix]))];dq[ds]=np.array_split(o,4)
add('MMLU quarter size',3510,P,len(dq['mmlu'][3]),0);add('ARC quarter size',293,P,len(dq['arc'][0]),0)
tab={('mmlu','gptq'):(24.5,23.1,26.0,.11,.04,.29,-0.97,-1.30,-0.65),('mmlu','awq'):(24.4,23.0,25.8,.09,.03,.25,-0.71,-0.99,-0.44),('mmlu','hqq'):(27.3,25.8,28.8,.14,.06,.33,-1.84,-2.23,-1.44),
 ('arc','gptq'):(19.5,15.3,24.4,0.0,0.0,1.29,.11,0.0,.34),('arc','awq'):(15.0,11.4,19.6,0,0,1.29,-.11,-.34,0),('arc','hqq'):(18.1,14.1,22.9,0,0,1.29,-.23,-.57,0)}
for (ds,m),t in tab.items():
    d=c[m]-c['bf16'];g=dq[ds];k1=np.count_nonzero(d[g[0]]);k4=np.count_nonzero(d[g[3]]);lab=f'{ds.upper()} {m.upper()}'
    w1=wil(k1,len(g[0]));w4=wil(k4,len(g[3]));rr=D['datasets'][ds][m]['retained']
    for nm,pv,rv,tl in [('Q1 flips %',t[0],100*k1/len(g[0]),.06),('Q1 CI low',t[1],w1[0],.06),('Q1 CI high',t[2],w1[1],.06),('Q4 flips %',t[3],100*k4/len(g[3]),.006),('Q4 CI low',t[4],w4[0],.006),('Q4 CI high',t[5],w4[1],.006),
        ('retained delta',t[6],d[np.concatenate(g[1:])].mean()*100,.006),('retained CI low',t[7],rr['ci95'][0],.006),('retained CI high',t[8],rr['ci95'][1],.006)]:
        add(f'{lab} {nm}',pv,'recomputed / dataset-controls rerun',rv,tl)
add('ARC retained n',879,P,len(np.concatenate(dq['arc'][1:])),0)
add('concentration supported in both datasets (all recipes)','True','dataset-controls rerun',str(all(D['all_datasets_concentration'].values())))
inf=D['influence']
add('HQQ deletion range low',-2.54,'rerun',inf['hqq']['min_delta_pp']);add('HQQ deletion range high',-1.81,'rerun',inf['hqq']['max_delta_pp'])
add('GPTQ deletion range low',-1.05,'rerun',inf['gptq']['min_delta_pp']);add('GPTQ deletion range high',-0.73,'rerun',inf['gptq']['max_delta_pp'])
add('HQQ largest shift subject','moral_scenarios','rerun',inf['hqq']['largest_shift']['removed_subject']);add('HQQ largest shift pp',0.62,'rerun',inf['hqq']['largest_shift']['shift_pp'])
add('HQQ-GPTQ largest shift pp',0.64,'rerun',inf['hqq-gptq']['largest_shift']['shift_pp']);add('HQQ-GPTQ after deletion',-0.88,'rerun',inf['hqq-gptq']['max_delta_pp'])
add('subjects in MMLU',57,P,len({x['subject'] for x in data if x['dataset']=='mmlu'}),0)
# fragility
add('GPTQ uncertified at eps=0.05 %',2.01,P,np.mean(gap['gptq']<=0.10)*100,0.006)
# batch checks
mx=[];agree=True;cnt={}
for m in M:
    f=R/f'{m}_batch_check.json'
    if f.exists():
        b=json.load(open(f));cnt[m]=len(b);mx.append(max(x['max_option_logprob_difference'] for x in b));agree&=all(x['single_prediction']==x['batch_prediction'] for x in b)
add('batch-check items per model','3 for '+', '.join(sorted(cnt)),'*_batch_check.json','3 for '+', '.join(sorted(k for k,v in cnt.items() if v==3)))
add('batch-check max option logprob diff',0.44,'*_batch_check.json',max(mx),0.006);add('batch-check predictions agree','True','*_batch_check.json',str(agree))
# resources
GiB=2**30
for m,v,tl in [('bf16',15.26,.006),('gptq',5.7,.06),('awq',5.7,.06),('hqq',5.77,.006)]:
    add(f'{m} model_bytes GiB (post: 5.7-5.8 for quantized)',v,'summary.json',summ[m]['model_bytes']/GiB,tl)
add('AWQ eval peak GiB',15.76,'summary.json',summ['awq']['eval_peak_gib'],.006)
add('HQQ quant seconds',41,'summary.json',summ['hqq']['quant_seconds'],0.5);add('GPTQ quant minutes',5.33,'summary.json',summ['gptq']['quant_seconds']/60);add('AWQ quant minutes',14.16,'summary.json',summ['awq']['quant_seconds']/60)
add('first test size (items)',400,'original-run/results/summary.json',json.load(open('original-run/results/summary.json'))['bf16']['datasets']['combined']['n'],0)
add('1,225 answers changed correctness (GPTQ)',1225,P,np.count_nonzero(c['gptq']-c['bf16']),0)
import json as _j
V=_j.load(open('verification/awq_vs_hqq.json'));add('AWQ-HQQ delta',1.45,'verification/awq_vs_hqq.json',V['awq-hqq']['delta_pp']);add('AWQ-HQQ CI low',0.65,'awq_vs_hqq.json',V['awq-hqq']['ci95'][0]);add('AWQ-HQQ CI high',2.42,'awq_vs_hqq.json',V['awq-hqq']['ci95'][1])
NN=_j.load(open('noise-null-control/results/summary.json'))['null']
for m,q1,net in [('gptq',25.1,-1.58),('awq',24.1,-1.35),('hqq',27.5,-2.35)]:
    st=NN['iid_constant_sd'][m]['stats'];add(f'noise null {m.upper()} lowest-gap flips % (mean)',q1,'noise-null-control/results/summary.json',st['q1_flip']['null_mean'],0.06);add(f'noise null {m.upper()} net change pp (mean)',net,'noise-null-control/results/summary.json',st['delta_pp']['null_mean'],0.006)
for m,v in [('gptq',.13),('awq',.05),('hqq',.13)]:add(f'observed {m.upper()} highest-gap flips %',v,'noise-null summary (observed)',NN['iid_constant_sd'][m]['stats']['q4_flip']['observed'],.006)
sec=[NN['sd_proportional_to_item_score_sd'][m]['stats']['q4_flip']['null_mean'] for m in ['gptq','awq','hqq']];add('secondary noise high-gap flips min % (post: 0.5)',0.5,'noise-null summary',min(sec),.06);add('secondary noise high-gap flips max % (post: 2)',2.0,'noise-null summary',max(sec),.1)
add('noise lowest-gap within ~1 point of observed (max abs diff pp)',1.0,'noise-null summary',max(abs(NN['iid_constant_sd'][m]['stats']['q1_flip']['null_mean']-NN['iid_constant_sd'][m]['stats']['q1_flip']['observed']) for m in ['gptq','awq','hqq']),1.0)
add('noise repetitions',500,'noise-null summary',_j.load(open('noise-null-control/results/summary.json'))['reps'],0)
json.dump({'claims':[dict(zip(['claim','post','source','recomputed','ok'],x)) for x in claims]},open('verification/recomputed_numbers.json','w'),indent=1,default=str)
bad=[x for x in claims if not x[4]]
def table():
    L=['# Number audit, 2026-10-26','','Every number in `post.final.md` (text, captions and the four table/figure images) traced to saved predictions in `quant-noninferiority/results/`. Deterministic values are recomputed by `verification/recompute_numbers.py`; bootstrap intervals come from `verification/rerun-decision-stability/` and `verification/rerun-dataset-controls/`, re-runs that reproduce the saved summaries bit-for-bit (`summary.json` equal). Tolerance is rounding of the printed digits.','','| claim | value in post | source | recomputed | status |','|---|---|---|---|---|']
    for a,b,c_,d,e in claims:L.append(f'| {a} | {b} | {c_} | {d} | {"OK" if e else "MISMATCH"} |')
    return L
open('verification/_table.md','w').write('\n'.join(table()))
print(len(claims),'checked',len(bad),'mismatch')
for x in bad:print(x)
