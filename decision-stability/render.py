import os
from pathlib import Path
import json,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.environ.get('TABLE2PNG_DIR', 'tig-tools'))  # optional local table renderer
from table2png import render_table
r=Path('decision-stability/results');s=json.loads((r/'summary.json').read_text());old=json.loads(Path('quant-noninferiority/results/summary.json').read_text());f=Path('decision-stability/figures');f.mkdir(exist_ok=True)
rows=[]
for m in ['gptq','awq','hqq']:
 d=old['methods'][m];c=s['comparisons'][m+'-bf16'];fmt=lambda v:f"{v['delta_pp']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]"
 rows.append([m.upper(),f"{d['accuracy_pct']:.2f}",f"{d['delta_pp']:.2f} [{d['delta_ci'][0]:.2f}, {d['delta_ci'][1]:.2f}]",fmt(c['item_weight_cluster']),c['item_weight_cluster']['margin_verdict']])
header=['Recipe','Accuracy %','Original item CI, pp','Subject-cluster CI, pp','One-point margin']
with (r/'accuracy-table.csv').open('w') as h:w=csv.writer(h);w.writerow(header);w.writerows(rows)
render_table(header,rows,str(f/'accuracy-table.png'),title='Same predictions, a tougher uncertainty check',footnote='15,214 paired questions. BF16 accuracy: 72.79%. All intervals are marginal 95% intervals.',width=1150)
fig,ax=plt.subplots(figsize=(9,4.8))
for m,color in zip(['gptq','awq','hqq'],['#2364aa','#d37322','#248568']):
 b=s['quartiles'][m]['bins'];y=[v['churn_pct'] for v in b];err=[[v['churn_pct']-v['churn_ci95'][0] for v in b],[v['churn_ci95'][1]-v['churn_pct'] for v in b]];ax.errorbar(range(1,5),y,yerr=err,label=m.upper(),marker='o',capsize=4,color=color)
ax.set_xticks(range(1,5),['Lowest gap','Second quarter','Third quarter','Highest gap']);ax.set_ylabel('Correctness flips versus BF16 (%)');ax.set_xlabel('Questions ranked by BF16 top-two option-score gap');ax.set_title('Close decisions account for most correctness flips');ax.legend();ax.grid(alpha=.2);ax.set_ylim(0,32);fig.text(.5,.01,'3,803–3,804 questions per bin; bars show 95% Wilson intervals.',ha='center');fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(f/'margin-churn.png',dpi=160);plt.close(fig)
rows=[]
for m in ['gptq','awq','hqq']:
 q=s['quartiles'][m];d=q['retained'];rows.append([m.upper(),q['total_gains'],q['total_losses'],f"{q['churn_pct']:.2f}%",f"{q['answer_change_pct']:.2f}%",f"{d['delta_pp']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"])
header=['Recipe','Gained','Lost','Correctness flips','Answer changes','Loss after exclusion, pp']
with (r/'churn-table.csv').open('w') as h:w=csv.writer(h);w.writerow(header);w.writerows(rows)
render_table(header,[[str(v) for v in row] for row in rows],str(f/'churn-table.png'),title='Net accuracy hides changes in both directions',footnote='Gains/losses: all 15,214 items. Exclusion removes lowest BF16-gap quarter; n=11,410, paired item 95% CI.',width=1150)
