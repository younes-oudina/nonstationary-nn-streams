"""Rebuild slide 8 from the project's results/phase1 archive."""
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
base = Path(sys.argv[1]) / 'random_label_mnist-lecun'
gamma = Path(sys.argv[-1]) / 'gamma/gamma1confirm'
plt.rcParams.update({'pdf.fonttype':42, 'font.size':10,'axes.labelcolor':'#23373b','axes.edgecolor':'#586970'})
fig,ax=plt.subplots(figsize=(4.6,2.95))
x=np.arange(1,201)
for name,color in [('sgd','#257DE0'),('soft-reset','#67737B'),('hard-reset','#F47230'),('l2-init','#008477'),('tuned','#6A4CE2')]:
    rows=[]
    for i in range(3):
        file=gamma/f'k1-eta0.015-seed{i}.json' if name=='tuned' else base/f'{name}-{i}.json'
        d=json.loads(file.read_text())
        assert d['seed']==i and d['steps_per_task']==5530 and d['status']=='complete'
        assert [t['task'] for t in d['tasks']]==list(range(200))
        rows.append([100*t['online_accuracy'] for t in d['tasks']])
    y=np.array(rows)
    print(name,y.mean(),y.mean(axis=1))
    m=y.mean(0)
    sd=y.std(0,ddof=1)
    ax.fill_between(x,m-sd,m+sd,color=color,alpha=.14,lw=0)
    ax.plot(x,m,lw=1.5 if name=='tuned' else 1.05,color=color)
ax.set(xlim=(1,200),ylim=(0,90),xticks=[1,50,100,150,200],yticks=[0,10,20,30,40,50,60,70,80,90],xlabel='Task $k$',ylabel='Online accuracy (%)')
ax.grid(color='#e5e5e5',linewidth=.6)
ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(length=2,color='#67737B')
fig.tight_layout(pad=.4)
fig.savefig('figures/slides/random.pdf',transparent=True)
