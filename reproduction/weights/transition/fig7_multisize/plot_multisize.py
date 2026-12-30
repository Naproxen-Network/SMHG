from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
colors=['#454955','#4c83ac','#ce8748','#198a82']
labels=['Constant','IID','Persistent','Frozen']
modes=['constant','iid','persistent','frozen']
d=np.genfromtxt(HERE/'curves.csv',names=True,dtype=None,encoding='utf-8',delimiter=',')
res=json.loads((HERE/'summary.json').read_text())
fig,axes=plt.subplots(3,2,layout='constrained',figsize=(7,5.7),gridspec_kw={'height_ratios':[1.35,1,.85]})
for j,n in enumerate((200,400)):
    ax=axes[0,j]
    for m,c,name in zip(modes,colors,labels):
        a=d[(d['nodes']==n)&(d['mode']==m)]
        ax.plot(a['beta'],a['full_window'],lw=1.05,color=c,label=name)
        k=a['full_window'].argmax();ax.scatter(a['beta'][k],a['full_window'][k],color=c,marker='D',s=16)
    if j==0:ax.legend(ncol=2,frameon=False,fontsize=6.8)
    ax.set(xlabel=r'Transmission parameter, $\beta$',ylabel=r'QS susceptibility, $\chi$',title=f'{"ab"[j]})  N = {n}')
    ax=axes[1,j];ax.axvline(0,c='gray',ls='--',lw=.7)
    for i,(m,c) in enumerate(zip(modes[1:],colors[1:])):
        s=res[str(n)]['full_window']['contrasts'][m+'-constant']
        ax.hlines(i,*s['ci95'],lw=1.2,color=c);ax.scatter(s['shift'],i,c=c,s=25,zorder=3)
    ax.set(yticks=range(3),yticklabels=labels[1:],ylim=(2.5,-.5),xlabel=r'Peak shift relative to constant, $\Delta\beta$',title=f'{"cd"[j]})  N = {n}')
    ax=axes[2,j];ax.axvline(0,c='gray',ls='--',lw=.7)
    for i,(m,c) in enumerate(zip(modes[2:],colors[2:])):
        s=res[str(n)]['full_window']['contrasts'][m+'-iid']
        ax.hlines(i,*s['ci95'],lw=1.2,color=c);ax.scatter(s['shift'],i,c=c,s=25,zorder=3)
    ax.set(yticks=range(2),yticklabels=labels[2:],ylim=(1.5,-.5),xlabel=r'Peak shift relative to IID, $\Delta\beta$',title=f'{"ef"[j]})  N = {n}')
for ax in axes.flat:
    ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=7)
    ax.title.set_fontsize(9);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
    ax.grid(axis='y',alpha=.12)
lo=min(a.get_xlim()[0] for a in axes[1:].flat);hi=max(a.get_xlim()[1] for a in axes[1:].flat)
for ax in axes[1:].flat:ax.set_xlim(lo,hi)
fig.savefig(HERE/'fig7_ensemble.pdf')
