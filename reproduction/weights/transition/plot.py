"""Render susceptibility scans and paired differences for both windows."""
import os
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent
modes=['constant','iid','persistent','frozen']
names=['Constant','IID','Persistent','Frozen']
colors=['#454955','#4c83ac','#ce8748','#198a82']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(7.2,4.6),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
for col,n in enumerate([150,300]):
    ax=axes[0,col]
    data=np.genfromtxt(HERE/'production/curves.csv',names=True,delimiter=',',dtype=None,encoding='utf-8')
    for m,color,name in zip(modes,colors,names):
        dat=data[(data['nodes']==n)&(data['mode']==m)]
        ax.plot(dat['beta'],dat['full_window'],color=color,label=name,linewidth=1.25)
        k=dat['full_window'].argmax()
        ax.scatter(dat['beta'][k],dat['full_window'][k],marker='D',s=17,color=color,zorder=3)
    ax.set(xlabel=r'Transmission parameter, $\beta$',ylabel=r'QS susceptibility, $\chi$',title=f'{"ab"[col]})   N = {n}')
    ax.grid(axis='y',alpha=.2)
    if col==0: ax.legend(ncol=2,fontsize=6.6,frameon=False)
    ax=axes[1,col]
    ax.axvline(0,c='#74808a',ls='--',lw=.8,zorder=0)
    for j,(folder,label,mark) in enumerate([('production','Primary','o'),('long_window','Longer window, new graphs','s')]):
        estimates=json.loads((HERE/folder/'summary.json').read_text())[str(n)]['full_window']['contrasts']
        for i,(m,c) in enumerate(zip(modes[1:],colors[1:])):
            d=estimates[f'{m}-constant'];lo,hi=d['ci95']
            y=i+(j-.5)*.25;ax.hlines(y,lo,hi,color=c,lw=1.1)
            ax.scatter(d['shift'],y,facecolor=c if j==0 else 'white',edgecolor=c,s=23,lw=1,marker=mark,zorder=3)
        if col==0: ax.scatter([],[],marker=mark,facecolor='#444' if j==0 else 'white',edgecolor='#444',s=19,label=label)
    ax.set(title=f'{"cd"[col]})   N = {n}',yticks=range(3),yticklabels=names[1:],xlabel=r'Peak shift relative to constant, $\Delta\beta$')
    ax.set_ylim(3.25,-.5);ax.grid(axis='x',alpha=.14)
    if col==0: ax.legend(loc='lower right',bbox_to_anchor=(1,-.03),fontsize=5.8,frameon=False)
lo=min(a.get_xlim()[0] for a in axes[1]);hi=max(a.get_xlim()[1] for a in axes[1])
for a in axes[1]: a.set_xlim(lo,hi)
fig.savefig(HERE/'qs_finite_size.pdf')
fig.savefig(HERE/'qs_finite_size.png',dpi=240)
