"""Render descriptive synthetic storage/latency tradeoffs from saved summaries."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
source=json.loads((ROOT/'reports/final_validation_summary.json').read_text())
names={'fifo':'FIFO','lru':'LRU','lfu':'LFU','probation':'Probation',
       'cognitive':'Cognitive','no_direct':'No direct','no_association':'No association',
       'no_decay':'No decay','adaptive_admission':'Adaptive admission','full':'Full store*'}
colors=plt.get_cmap('tab10').colors
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True,constrained_layout=True)
for j,(policy,label) in enumerate(names.items()):
 for budget,marker in [('220000','o'),('300000','^')]:
  if policy=='full' and budget=='300000':continue
  r=source['budgets'][budget]['policies'][policy]
  for axis,x in ((axes[0],r['total_bytes']/1000),(axes[1],r['search_seconds']*1000)):
   axis.scatter(x,100*r['retrieval_recall'],s=55,marker='*' if policy=='full' else marker,
                color=colors[j],alpha=.8,edgecolors='white',linewidths=.4,
                label=label if budget=='220000' else None)
axes[0].set_xlabel('Mean final SQLite size (KB)')
axes[1].set_xlabel('Mean search latency (ms; toy CPU encoder)')
axes[0].set_ylabel('Retrieval recall (%)')
for axis in axes:
 axis.set_ylim(50,105);axis.grid(alpha=.2)
fig.suptitle('Fixed fictional streams: storage and latency versus recall\n'
             'Circles: 220 KB cap; triangles: 300 KB cap; *full store exceeds the active cap',fontsize=11)
fig.legend(*axes[1].get_legend_handles_labels(),loc='outside lower center',ncol=5,fontsize=8)
fig.savefig(ROOT/'reports/final_validation_tradeoffs.png',dpi=180)
fig.savefig(ROOT/'reports/final_validation_tradeoffs.svg')
print(ROOT/'reports/final_validation_tradeoffs.png')
