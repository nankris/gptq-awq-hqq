"""Render tables from dataset-controls/results/summary.json (run from the repo root)."""
import os
import json, csv, sys
from pathlib import Path
sys.path.insert(0, os.environ.get('TABLE2PNG_DIR', 'tig-tools'))  # optional local table renderer
from table2png import render_table
r=Path('dataset-controls/results');s=json.loads((r/'summary.json').read_text());f=Path('dataset-controls/figures')
rows=[]
for ds,label in [('mmlu','MMLU'),('arc','ARC-Challenge')]:
 for m in ['gptq','awq','hqq']:
  v=s['datasets'][ds][m];q=v['quartiles'];lo,hi=q[0],q[-1];e=v['retained']
  rows.append([label,m.upper(),f"{lo['n']:,}/{hi['n']:,}",f"{lo['churn_pct']:.1f}% [{lo['ci_low']:.1f}, {lo['ci_high']:.1f}]",f"{hi['churn_pct']:.2f}% [{hi['ci_low']:.2f}, {hi['ci_high']:.2f}]",f"{e['delta_pp']:.2f} [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}]"])
header=['Dataset','Recipe','Items per bin (lowest/highest)','Lowest-gap flips','Highest-gap flips','Loss with lowest bin removed, pp']
with (f/'within-dataset-table.csv').open('w') as h:w=csv.writer(h);w.writerow(header);w.writerows(rows)
render_table(header,rows,str(f/'within-dataset-table.png'),title='The close-call pattern holds inside each dataset',footnote='Gap quartiles ranked within each dataset. Flips: 95% Wilson intervals. Retained-set loss: paired item bootstrap, 20,000 draws.',width=1250)
rows=[]
for m,l in [('gptq','GPTQ'),('awq','AWQ'),('hqq','HQQ'),('hqq-gptq','HQQ minus GPTQ')]:
 i=s['influence'][m];g=i['largest_shift']
 rows.append([l,f"{i['min_delta_pp']:.2f}",f"{i['max_delta_pp']:.2f}",g['removed_subject'].replace('_',' '),f"{g['shift_pp']:+.2f}"])
header=['Comparison','Lowest after one deletion, pp','Highest after one deletion, pp','Most influential subject','Its shift, pp']
with (f/'subject-influence-table.csv').open('w') as h:w=csv.writer(h);w.writerow(header);w.writerows(rows)
render_table(header,rows,str(f/'subject-influence-table.png'),title='No single MMLU subject drives the result',footnote='Each of the 57 MMLU subjects deleted in turn (ARC kept); item-weighted change vs BF16. Descriptive, not a CI.',width=1150)
