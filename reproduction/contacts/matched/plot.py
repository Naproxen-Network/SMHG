"""CRPS contrasts at matched contact probabilities."""
from forecast import OUT
DATA=OUT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as ml
INK='#172b38'; DARK='#093F70'; BLUE='#1B8BC8'; ACCENT='#C65221'
ZERO='#74838D'; SKY='#9ad6ee'; GRID='#e0e9ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'axes.labelsize':8.2,'axes.edgecolor':INK,'axes.labelcolor':INK,
    'text.color':INK,'xtick.color':INK,'ytick.color':INK,'axes.linewidth':.58,
    'xtick.labelsize':7.2,'ytick.labelsize':7.2,'xtick.major.size':2.55,'ytick.major.size':2.55,
    'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.pad':2.35,'ytick.major.pad':2.35,
    'axes.spines.top':False,'axes.spines.right':False,'axes.labelpad':3.4,
    'legend.frameon':False,'legend.fontsize':7.4,'pdf.fonttype':42,
    'mathtext.fontset':'custom','mathtext.rm':'DejaVu Sans','mathtext.it':'DejaVu Sans:italic','mathtext.bf':'DejaVu Sans:bold'})
df=pd.read_csv(DATA/'origins.csv.gz')
pairs=pd.read_csv(DATA/'paired.csv')
blocks=pd.read_csv(DATA/'paired_blocks.csv')
fig,ax=plt.subplots(2,2,figsize=(7.14,4.05),gridspec_kw={'height_ratios':[1.14,1.0]})
fig.subplots_adjust(left=.092,right=.984,bottom=.109,top=.923,wspace=.286,hspace=.595)
for k,(x,y) in enumerate([(0.005,.974),(.507,.974),(.005,.446),(.507,.446)]):
    fig.text(x,y,'abcd'[k]+')',ha='left',va='center',size=10.9,weight='bold',color=INK)
for col,(site,view,mod,title) in enumerate([('school','catalog','M20','School'),('ward','seen','M1','Ward')]):
    a=ax[0,col]; c=ax[1,col]
    data=df[(df.site==site)&(df['view']==view)&(df.order=='all')&(df.minutes==5)&(df.condition=='all')&df.model.isin([mod,'occ'])]
    mat=data.pivot(index=['day','block','target_bin','n'],columns='model',values='loss').reset_index()
    mat['delta']=(mat.occ-mat[mod])/mat.n
    check=pairs[(pairs.site==site)&(pairs['view']==view)&(pairs.order=='all')&(pairs.minutes==5)&(pairs.condition=='all')&(pairs.model_a=='occ')&(pairs.model_b==mod)]
    assert np.isclose(mat.delta.mean(),check.difference_s.item())
    mat['time']=np.arange(len(mat))/12 + ((1+(mat.day=='Dec06').astype(int))/12 if col==0 else 72)
    a.set_title(title,size=8.9,weight='bold',pad=5.1)
    a.set_axisbelow(True)
    a.grid(axis='y',color=GRID,linewidth=.4)
    a.axhline(0,ls=(0,(2.5,2.5)),lw=.75,color=ZERO,zorder=1)
    a.scatter(mat.time,mat.delta,marker='o',s=6.9,c=BLUE,alpha=.63,lw=0,zorder=3)
    if not col:
        hs=9.0
        a.axvline(hs,color=ZERO,ls=(0,(2.2,2.2)),lw=.6)
        a.set_xticks([i*9+j for i in [0,1] for j in [0,2,4,6,8]],[str(j) for i in [0,1] for j in [0,2,4,6,8]])
        a.set_xlabel('Hours into recording day')
        a.set_ylim(-.177,.27);a.set_yticks([-.1,0,.1,.2])
        for i in [0,1]:
            a.text(hs*(i+.5),.25,'Dec. '+str(5+i),ha='center',va='center',size=7.3)
        a.set_xlim(-.1,hs*2+.1)
    else:
        a.set_xticks(np.arange(72,96.1,4))
        a.set_xlabel('Hours since recording began')
        a.set_ylim(-.278,.68)
        a.set_yticks([-.2,0,.2,.4,.6]);a.set_xlim(71.85,96.72)
    a.set_ylabel('CRPS gain (s)')
    for (day,block),g in mat.groupby(['day','block']):
        ref=blocks[(blocks.site==site)&(blocks['view']==view)&(blocks.order=='all')&(blocks.minutes==5)&(blocks.condition=='all')&(blocks.model_a=='occ')&(blocks.model_b==mod)&(blocks.day==day)&(blocks.block==str(block))]
        assert np.isclose(ref.difference_s.item(),g.delta.mean())
        a.hlines(g.delta.mean(),g.time.min()-0.013,g.time.max()+.013,color=DARK,lw=1.9,zorder=4)
    if col:
        a.legend(handles=[ml.Line2D([],[],color=BLUE,alpha=.78,marker='o',lw=0,ms=3.3,label='Forecast origin'),
                        ml.Line2D([],[],color=DARK,lw=1.8,label='Block mean')],loc='upper left',borderpad=0,handlelength=1.6,handletextpad=.65)
    c.set_axisbelow(True)
    c.grid(axis='x',color=GRID,linewidth=.43)
    c.axvline(0,ls=(0,(2.5,2.5)),color=ZERO,lw=.75,zorder=1)
    for group,marker,color,off,lab in [('all','D',DARK,.235,'All groups'),('dyad','o',BLUE,0.,'Dyads'),('higher','s',ACCENT,-.235,'Size ≥3')]:
        rows=pairs[(pairs.site==site)&(pairs['view']=='seen')&(pairs.order==group)&(pairs.condition=='prev_pos')&(pairs.model_a=='occ')&(pairs.model_b==mod)].sort_values('minutes')
        assert rows.minutes.tolist()==[5,15,30]
        y=np.arange(2,-1,-1)+off
        c.errorbar(rows.difference_s,y,xerr=[rows.difference_s-rows.lo_60m,rows.hi_60m-rows.difference_s],
                 color=color,mfc=color,mec='white',mew=.42,marker=marker,ls='none',ms=4.6,
                 elinewidth=1.15,capsize=2.05,label=lab)
    c.set_yticks([2,1,0],['5','15','30'])
    c.set_ylabel('Forecast horizon (min)')
    c.set_xlim(-1.2,7.65);c.set_xticks(np.arange(-1,8,1));c.set_ylim(-.54,2.54)
    c.set_xlabel('CRPS gain after contact (s)')
    if col:
        handles,labels=c.get_legend_handles_labels()
        c.legend([h[0] for h in handles],labels,loc='center right',handletextpad=.25,handlelength=1,borderpad=.15,labelspacing=.55)
file=OUT/'S63.pdf'
fig.savefig(file)
