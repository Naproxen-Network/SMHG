"""Render SI Fig. S1 only from the same serialized arrays as exp_ablation.py."""
from pathlib import Path
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.mplcache'))
os.environ.setdefault('XDG_CACHE_HOME',str(HERE / '.cache'))
os.environ.setdefault('SOURCE_DATE_EPOCH', '1798243200')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator


abl = json.loads((ROOT / 'data/ablation_data.json').read_text())
sen, syn = abl['senate'], abl['synthetic']
assert sen['measure_names'] == syn['measure_names'] == ['Degree', 'Betweenness', 'L1 Hyperdeg', 'L2 Hyperdeg', 'SMHG Overlap', 'SMHG Clustering']
TEAL, PURPLE, SLATE = '#0A9396', '#7B2D8E', '#37474F'
DARK_TEAL = '#087C80'
INK = '#151919'
cmap = LinearSegmentedColormap.from_list('tp', [TEAL,'white',PURPLE], N=256)
mpl.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':5.0,
    'axes.labelsize':5.4,'axes.labelpad':1.5,'axes.linewidth':0.45,
    'axes.edgecolor':INK, 'axes.labelcolor':INK, 'text.color':INK,
    'xtick.color':INK, 'ytick.color':INK,
    'xtick.labelsize':4.8,'ytick.labelsize':4.8,
    'xtick.major.width':.4,'ytick.major.width':.4,
    'xtick.major.size':1.8,'ytick.major.size':1.8,
    'xtick.major.pad':1.5,'ytick.major.pad':1.5,
    'xtick.minor.width':.27,'ytick.minor.width':.27,
    'xtick.minor.size':1.0,'ytick.minor.size':1.0,
    'xtick.direction':'in','ytick.direction':'in',
    'axes.grid':False,'mathtext.fontset':'stixsans',
    'pdf.fonttype':42, 'pdf.use14corefonts':False,
    'patch.linewidth':.4, 'lines.linewidth':.5,
    'figure.facecolor':'white','axes.facecolor':'white',
    'savefig.facecolor':'white',
})
W=510.
H = W * 400.33563232421875 / 1583.45751953125
fig=plt.figure(figsize=(W/72,H/72))
# All boxes and text baselines in points at full text width.
X=[25.5+125.25*i for i in range(4)]
Y=25.
S=90.
axlist=[fig.add_axes([x/W,Y/H,S/W,S/H]) for x in X]
a,b,c,d=axlist
NARROW='DejaVu Sans'
def header(x, y, s, **kw):
    fig.text(x/W,y/H,s,ha='left',va='baseline',**kw)
for x, letter in zip(X,'abcd'):
    header(x-.25,H-8.5,letter+')',family='DejaVu Sans',size=8,weight='bold',color='black')

def colorbar(i,source,label,ticks,fmt):
    loc=fig.add_axes([(X[i]+S+2)/W,Y/H,3.3/W,S/H])
    cb=fig.colorbar(source,cax=loc,ticks=ticks,format=fmt)
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.solids.set_linewidth(.36)
        cb.solids.set_alpha(1.)
    cb.outline.set_linewidth(.38)
    loc.tick_params(labelsize=4.15,pad=1.0,width=.3,length=1.35)
    for tick in loc.get_yticklabels():
        tick.set_fontfamily(NARROW)
    cb.set_label(label,size=4.85,labelpad=.8)
    return cb

def matrix(ax,m,cm,vmin):
    nr,nc=m.shape
    ax.set_xlim(-.5,nc-.5)
    ax.set_ylim(nr-.5,-.5)
    # Vector rectangles also at high zoom, with seamless interior boundaries.
    im=ax.pcolormesh(np.arange(nc+1)-.5,np.arange(nr+1)-.5,m,
                     cmap=cm,vmin=vmin,vmax=1,shading='flat',edgecolors='face',
                     linewidth=.08,antialiased=False)
    ax.tick_params(length=0)
    ax.set_xticks(range(nc))
    ax.set_yticks(range(nr))
    for (r,col),v in np.ndenumerate(m):
        rgb=np.array(im.cmap(im.norm(v))[:3])
        lum=np.dot(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
        color='white' if lum<.19 else '#11212C'
        ax.text(col,r,f'{v:.2f}'.replace('-','−'),ha='center',va='center',family=NARROW,
                color=color,size=4.9 if nc==6 else 4.35,weight='bold')
    return im

# A. Same Senate upper triangle and synthetic lower triangle, without
# handwritten diagonal labels intruding into the matrix annotations.
rho=np.eye(6)+np.triu(sen['corr_matrix'],1)+np.tril(syn['corr_matrix'],-1)
im=matrix(a,rho,cmap,-1)
labels=['Deg.','Betw.','L1 Hyperdeg.','L2 Hyperdeg.','Overlap','Cluster.']
a.set_xticklabels(labels,rotation=45,rotation_mode='anchor',ha='right',va='top',family=NARROW,size=4.65)
a.set_yticklabels(labels,family=NARROW,size=4.65)
a.axhline(3.5,lw=.8,color='white')
a.axvline(3.5,lw=.8,color='white')
header(X[0]+14,H-8,'Upper: Senate',size=4.8)
header(X[0]+53,H-8,'Lower: Synthetic',size=4.8)
colorbar(0,im,'Spearman ρ',np.linspace(-1,1,9),'%.2f')

# B. Same tick marks and scatter area mapping as the original, in PDF points.
hd1,hd2,ov=[np.asarray(sen['measures'][name]) for name in ['L1 Hyperdeg','L2 Hyperdeg','SMHG Overlap']]
norm=(ov-ov.min())/(np.ptp(ov)+1e-12)
sc=b.scatter(hd1,hd2,c=ov,cmap='viridis',s=(20+60*norm)*(S/261.)**2,alpha=.85,
             edgecolors='white',linewidths=.13,vmin=ov.min(),vmax=ov.max(),clip_on=True)
end=1.05*max(hd1.max(),hd2.max())
b.plot([0,end],[0,end],ls='--',color='.6',lw=.43,zorder=0)
b.set_xlim(-.55,end*1.05)
b.set_ylim(-.55,end*1.05)
b.set_xticks(np.arange(0,21,5))
b.set_yticks(np.arange(0,21,5))
b.minorticks_on()
b.set_xlabel('Layer-1 hyperdegree (committee)')
b.set_ylabel('Layer-2 hyperdegree (bill)')
header(X[1]+14,H-8,fr"Senate   $\rho_s$ = {sen['layer_decorr']:.2f}",size=4.9)
colorbar(1,sc,'SMHG overlap',np.arange(0,41,10),'%d')

# C. Same violin kernels, median marks and seeded jitter.
bins=sen['deg_bin_overlap']
samples=[np.array(g['overlap_values']) for g in bins]
pos=np.arange(1,5)
vp=c.violinplot(samples,positions=pos,widths=.78,showmeans=False,showmedians=True,showextrema=False)
for body in vp['bodies']:
    body.set_facecolor(TEAL)
    body.set_edgecolor(SLATE)
    body.set_alpha(.55)
    body.set_linewidth(.33)
vp['cmedians'].set_color(SLATE)
vp['cmedians'].set_linewidth(.6)
vp['cmedians'].set_zorder(3)
for i,v in enumerate(samples):
    xj=np.random.RandomState(11+i).normal(loc=pos[i],scale=.06,size=len(v))
    c.scatter(xj,v,s=1.1,color=PURPLE,alpha=.45,edgecolors='none',zorder=2)
    iqr=np.percentile(v,75)-np.percentile(v,25)
    c.text(pos[i],51.,f'IQR {iqr:.1f}',ha='center',va='center',family=NARROW,size=4.6,color=SLATE)
c.set_xlim(.5,4.5)
c.set_ylim(-2.3,54.)
c.set_yticks([0,10,20,30,40])
c.yaxis.set_minor_locator(AutoMinorLocator())
c.set_xticks(pos)
c.set_xticklabels([f"Q{g['q']}\n[{g['deg_lo']:.2f}, {g['deg_hi']:.2f}]" for g in bins],
                  family=NARROW,size=4.5,linespacing=1.1)
c.set_ylabel('SMHG overlap')
c.set_xlabel('Pairwise degree quartile')
header(X[2]+14,H-8,'Senate',size=4.9)

# D. Top-k intersections. Upper group = Senate, lower group = synthetic.
keys=['Deg_vs_Overlap','Deg_vs_Cluster','Betw_vs_Overlap','Betw_vs_Cluster']
ys=['Deg. vs Overlap','Deg. vs Cluster.','Betw. vs Overlap','Betw. vs Cluster.']
frac=[e['frac'] for e in sen['topk'][keys[0]]]
assert all([e['frac'] for e in group['topk'][key]]==frac for group in [sen,syn] for key in keys)
jac=np.array([[e['jaccard'] for e in group['topk'][key]] for group in [sen,syn] for key in keys])
im=matrix(d,jac,'YlGnBu',0)
d.set_xticklabels([f'{v:.0%}' for v in frac],size=4.65,family=NARROW,
                   rotation=45,rotation_mode='anchor',ha='right',va='top')
rows=d.set_yticklabels(ys*2,family=NARROW,size=4.65)
for i,row in enumerate(rows):
    row.set_color(DARK_TEAL if i<4 else PURPLE)
d.axhline(3.5,color='white',lw=.8)
d.set_xlabel('Top-$K$ fraction')
header(X[3]+14,H-8,'Senate',color=DARK_TEAL,size=4.9,weight='bold')
header(X[3]+39,H-8,'Synthetic',color=PURPLE,size=4.9,weight='bold')
colorbar(3,im,'Jaccard',np.linspace(0,1,6),'%.1f')

for ax in (b,c,d):
    ax.xaxis.set_label_coords(.5,(6.6-Y)/S)
for x,ax in zip(X,axlist):
    np.testing.assert_allclose(ax.get_position().bounds,[x/W,Y/H,S/W,S/H],atol=1e-10)
(HERE.parent/'results').mkdir(exist_ok=True)
fig.savefig(HERE.parent/'results/ablation_evidence.pdf')
plt.close(fig)
