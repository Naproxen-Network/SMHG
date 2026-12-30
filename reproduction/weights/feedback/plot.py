"""Figure S12 from the 1024-pair analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap
ROOT=Path(__file__).resolve().parent
DATA=ROOT
OUT=ROOT
fc='DejaVu Sans'
ink='#152631'; grey='#637E91'; blue='#075483'; mid='#268AC0'; pale='#7AB8D6'
orange='#BF541A'; grid='#D9E4EA'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':fc,
    'mathtext.fontset':'custom','mathtext.rm':fc,'mathtext.it':fc+':italic','mathtext.bf':fc+':bold',
    'mathtext.cal':fc,'mathtext.tt':fc,'mathtext.sf':fc,'font.size':8.3,'font.weight':'normal',
    'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'axes.linewidth':.65,
    'axes.labelsize':8.8,'axes.labelpad':3,'xtick.labelsize':8.0,'ytick.labelsize':8.0,
    'xtick.color':ink,'ytick.color':ink,'xtick.direction':'out','ytick.direction':'out',
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':2.6,'ytick.major.size':2.6,
    'xtick.major.pad':2.7,'ytick.major.pad':2.7,'legend.frameon':False,'legend.fontsize':7.6,
    'legend.handlelength':1.65,'legend.handletextpad':.48,'legend.columnspacing':1.15,
    'lines.linewidth':1.35,'lines.solid_capstyle':'round','axes.axisbelow':True,
    'figure.facecolor':'white','savefig.facecolor':'white'})
times=pd.read_csv(DATA/'time_bins.csv').query("cohort=='new'")
s=pd.read_csv(DATA/'summary.csv').query("cohort=='new' and window=='all'")
cells=s[s.beta==.135].copy()
assert (cells.n==1024).all() and len(cells)==63
sizes=(512,326)
fig=plt.figure(figsize=(sizes[0]/72,sizes[1]/72))
def axes(x,y,w,h):
    return fig.add_axes([x/sizes[0],y/sizes[1],w/sizes[0],h/sizes[1]])
a,b,c,d=axes(43,202,200,100),axes(306,202,200,100),axes(43,40,171,102),axes(306,40,200,102)
for letter,x,y in zip('ABCD',[1,254,1,254],[313,313,153,153]):
    fig.text(x/sizes[0],y/sizes[1],letter.lower()+')',fontsize=11.8,fontweight='bold',va='center',ha='left')
for ax in [a,b,d]:
    ax.yaxis.grid(color=grid,lw=.53)
    ax.axhline(0,ls=(0,(1.8,1.8)),color='#7390A2',lw=.65,zorder=1)
for mem,co,label,ls in [(0,grey,'IID','-'),(3,blue,'Persistent','-'),(np.inf,orange,'Frozen','-')]:
    e=times[times.memory==mem]
    t=.5*(e.start+e.stop)
    a.fill_between(t,e.B_lo,e.B_hi,lw=0,color=co,alpha=.2)
    a.plot(t,e.B,c=co,ls=ls,label=label,lw=1.35)
a.set(xlim=(1,150),ylim=(-.009,.067),xlabel='Update',ylabel=r'Weight enrichment $B$')
a.set_xticks([1,30,60,90,120,150]);a.set_yticks([0,.02,.04,.06]);a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),borderaxespad=0,ncol=3)
hi=s[(s.kappa==1.4)&(s.memory.isin([3,np.inf]))&(s.beta.isin([.135,.16]))].sort_values(['beta','memory'])
pos=np.array([0,1,2.24,3.24])
b.axvline(1.62,ls=(0,(3,2)),lw=.55,color='#B5C5CF')
for off,field,col,m,lab in [(-.195,'excess_new_per_step',mid,'o','Inactive'),(0,'excess_reactivated_per_step',orange,'s','Reactivated'),(.195,'excess_per_step',ink,'D','Total')]:
    xx=pos+off
    ys=hi[field].to_numpy()
    b.errorbar(xx,ys,yerr=[ys-hi[field+'_lo'],hi[field+'_hi']-ys],ls='None',color=col,fmt=m,ms=2.65,mew=.7,elinewidth=.8,capsize=2.25,label=lab)
b.set(xlim=(-.52,3.76),ylim=(-.16,.475),ylabel='Extra activations per update')
b.yaxis.label.set_fontsize(8.0)
b.set_yticks([-.1,0,.1,.2,.3,.4]);b.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
b.set_xticks(pos,['Persistent','Frozen']*2)
for x,rate in [(.5,'0.135'),(2.74,'0.160')]:
    b.text(x,-.181,r'$\beta = '+rate+'$',ha='center',va='top',transform=b.get_xaxis_transform(),fontsize=8.45)
b.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,borderaxespad=0,handlelength=.85)
heat=cells.pivot(index='variance',columns='memory',values='B')
palette=LinearSegmentedColormap.from_list('phase',['#f7fbfc','#d7eef6','#aad9eb','#82c0db','#549ec3','#287ab0','#105986','#073652'])
im=c.pcolormesh(np.arange(10)-.5,np.arange(8)-.5,1000*heat.to_numpy(),cmap=palette,shading='flat',vmin=-.5,vmax=40,linewidths=0,edgecolors='face',antialiased=False)
c.set_xticks(range(9),['IID','1/6','1/3','2/3','1','2','3','6',r'$\infty$'])
c.set_yticks(range(7),[f'{v:.3f}' for v in heat.index])
c.set_xlabel(r'Weight memory $\gamma\tau_w$');c.set_ylabel(r'Weight variance $\sigma^2$')
cbax=axes(220,40,5.8,102)
cb=fig.colorbar(im,cax=cbax,ticks=[0,10,20,30,40])
cb.ax.tick_params(length=2,width=.55,labelsize=7.7)
cb.ax.set_title(r'$10^3 B$',fontsize=8.6,pad=6)
pos=cells[cells.memory>0]
assert len(pos)==56
for mem,clr,symbol,area,lab in [(None,pale,'o',17,'Other finite'),(3,blue,'s',23,r'$\gamma\tau_w = 3$'),(np.inf,orange,'D',22,'Frozen')]:
    z=pos[~pos.memory.isin([3,np.inf])] if mem is None else pos[pos.memory==mem]
    d.scatter(z.B,z['shift']*1000,marker=symbol,c=clr,s=area,edgecolor='white',linewidth=.45,label=lab)
d.set(xlim=(-.0015,.042),ylim=(-21.5,2.6),xlabel=r'Weight enrichment $B$',ylabel=r'Onset shift $10^3\Delta\hat{\beta}_{c}$')
d.set_xticks(np.arange(0,.041,.01));d.xaxis.set_major_formatter(FormatStrFormatter('%.2f'));d.set_yticks([-20,-15,-10,-5,0])
d.legend(loc='lower center',bbox_to_anchor=(.5,1.055),ncol=3,handlelength=.9,borderaxespad=0,fontsize=7.55)
d.text(.969,.837,f"Pearson r = {pos.B.corr(pos['shift']):.3f}",va='top',ha='right',transform=d.transAxes,fontsize=8.65)
fig.savefig(OUT/'fixed_state_feedback.pdf',metadata={'Title':'Weight enrichment and activation at fixed node states','Creator':'SMHG matched simulation analysis','CreationDate':None})
