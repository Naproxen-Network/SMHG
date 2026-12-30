#!/usr/bin/env python3
"""Render every pooled Monte Carlo observation, with vector text and axes.

A small antialiased point sprite is composited for every observation. This is
point rasterization, not density interpolation, subsampling, or synthetic jitter.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import layer_style as style
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, FuncFormatter, AutoMinorLocator
from numba import njit

DATA = Path(__file__).resolve().parent / 'results' / 'samples'
OUT = Path(__file__).resolve().parent / 'results' / 'plots'
PIXELS = 900


@njit(cache=True)
def paint_points(x, y, values, colors, vmax, xlo, xhi, ylo, yhi, dxs, dys, coverage, white, alpha):
    result=np.zeros((PIXELS,PIXELS,4),dtype=np.float32)
    sx=(PIXELS-1)/(xhi-xlo);sy=(PIXELS-1)/(yhi-ylo)
    for k in range(x.size):
        ix=int(round((x[k]-xlo)*sx));iy=int(round((y[k]-ylo)*sy))
        cv=values[k] if values.size>1 else values[0]
        ci=min(255,max(0,int(cv/vmax*255)))
        for j in range(dxs.size):
            xx=ix+dxs[j];yy=iy+dys[j]
            if 0<=xx<PIXELS and 0<=yy<PIXELS:
                aa=alpha*coverage[j];old=1-aa
                for c in range(3):
                    src=1. if white[j] else colors[ci,c]
                    result[yy,xx,c]=src*aa+result[yy,xx,c]*old
                result[yy,xx,3]=aa+result[yy,xx,3]*old
    out=np.empty((PIXELS,PIXELS,4),dtype=np.uint8)
    for yy in range(PIXELS):
        for xx in range(PIXELS):
            a=result[yy,xx,3]
            for c in range(3):out[yy,xx,c]=min(255,int(result[yy,xx,c]/a*255+.5)) if a>0 else 0
            out[yy,xx,3]=min(255,int(a*255+.5))
    return out


def cloud(ax,x,y,values,cmap,norm,limits,color=None,rank=False):
    if not len(x):return
    radius=1.45 if rank else 2.4
    offsets=[]
    for dx in range(-3,4):
        for dy in range(-3,4):
            distance=max(abs(dx),abs(dy)) if rank and color==style.AMBER else np.hypot(dx,dy)
            coverage=np.clip(radius+.5-distance,0,1)
            if coverage>0:offsets.append((dx,dy,coverage,distance>radius-.05 and not rank))
    dx,dy,cov,white=[np.asarray(a) for a in zip(*offsets)]
    colors=np.tile(to_rgb(color),(256,1)) if color else plt.get_cmap(cmap)(np.linspace(0,1,256))[:,:3]
    image=paint_points(np.asarray(x),np.asarray(y),np.asarray(values),colors,norm.vmax,
                       *limits,dx.astype(np.int32),dy.astype(np.int32),cov.astype(np.float32),white.astype(np.bool_),.52 if rank else .80)
    ax.imshow(image,origin='lower',extent=[limits[0],limits[1],limits[2],limits[3]],
              interpolation='none',aspect='auto',zorder=3)


def smooth_fast(values,window):
    # Exactly the same zero-padded, centered box average as np.convolve(...,'same').
    n=len(values);left=window//2;right=(window-1)//2
    cs=np.r_[0.,np.cumsum(values,dtype=np.float64)]
    at=np.arange(n)
    return (cs[np.minimum(n,at+right+1)]-cs[np.maximum(0,at-left)])/window


def correlation(x,y):
    # Pearson calculation in float64; all node-realization samples contribute.
    xx=np.asarray(x,dtype=float);yy=np.asarray(y,dtype=float)
    if xx.std()<1e-12 or yy.std()<1e-12:return None
    return float(np.corrcoef(xx,yy)[0,1])


def norm_for_dataset(folder,pairs,key):
    positive=[]
    for p in pairs:
        with np.load(folder/p['file']) as z:arr=z[key]
        positive.append(arr[arr>0])
    pooled=np.concatenate(positive);del positive
    norm=Normalize(0,max(.01,float(np.percentile(pooled,95)))) if len(pooled) else Normalize(0,1)
    extended=bool(np.any(pooled>norm.vmax));del pooled;gc.collect()
    return norm,extended


def row(fig,height,row_idx,folder,pair,norms):
    with np.load(folder/pair['file']) as z:
        da,db,sa,sb,ov,cl=[z[k].ravel() for k in ('d_a','d_b','s_a','s_b','ov','cl')]
    la,lb=pair['name_a'],pair['name_b']
    yy=height-style.HEADER-style.SIDE-row_idx*style.PITCH
    axes=[style.axis(fig,style.LEFT+j*(style.SIDE+style.GAP),yy,height) for j in range(4)]
    rs=[]
    for ax,x,y,values,cmap,norm,metric in [
        (axes[0],da,db,ov,'RdYlBu_r',norms[0],'Hyperdeg.'),
        (axes[1],sa,sb,cl,'viridis',norms[1],'Strength')]:
        limit=max(float(x.max()),float(y.max()),1e-6)*1.05
        ax.plot([0,limit],[0,limit],'--',color='.55',lw=1.5,zorder=1)
        cloud(ax,x,y,values,cmap,norm,(0,limit,0,limit))
        ax.set(xlim=(0,limit),ylim=(0,limit),xlabel=f'{metric} ({la})',ylabel=f'{metric} ({lb})')
        r=correlation(x,y);rs.append(r)
        if r is not None:ax.text(.97,.035,rf'$r = {r:.2f}$',transform=ax.transAxes,
                    fontsize=23,ha='right',va='bottom',bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1))
    style.pair_text(axes[0],la,lb)
    common=(da>1e-6)&(db>1e-6)
    dh=(db[common]-da[common])/(db[common]+da[common]+1e-6)
    ds=(sb[common]-sa[common])/(sb[common]+sa[common]+1e-6)
    ax=axes[2]
    if len(dh):ax.hexbin(dh,ds,gridsize=36,cmap='inferno',mincnt=1,linewidths=.2,zorder=1)
    cloud(ax,dh,ds,ov[common],'RdYlBu_r',norms[0],(-1.05,1.05,-1.05,1.05))
    ax.axhline(0,color='.65',lw=1.1,zorder=4);ax.axvline(0,color='.65',lw=1.1,zorder=4)
    ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),xlabel=r'Hyperdeg. divergence $\Delta_D$',ylabel=r'Strength divergence $\Delta_S$')
    ax.set_xticks([-1,-.5,0,.5,1]);ax.set_yticks([-1,-.5,0,.5,1])
    for x,y,text,ha,va in [(.035,.97,f'{la}\nspecialist','left','top'),(.965,.035,f'{lb}\nactivist','right','bottom')]:
        ax.text(x,y,text,transform=ax.transAxes,fontproperties=style.ANNOT,fontsize=18,
                ha=ha,va=va,zorder=5,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
    del dh,ds
    rank=np.argsort(-(da+db));x=np.arange(1,len(rank)+1,dtype=np.float32)
    ax=axes[3];right=ax.twinx();w=max(5,int(len(rank)*.04))
    for a,values,color,line,label in [(ax,ov[rank],style.TEAL,'-','Cross-layer overlap'),(right,cl[rank],style.AMBER,'--','Clustering coeff.')]:
        limit=max(.01,float(values.max()))*1.05
        cloud(a,x,values,np.array([1.]),None,Normalize(0,1),(0,len(x)*1.015,0,limit),color=color,rank=True)
        smooth=smooth_fast(values,w)
        # The full curve is computed; line-vertex reduction is solely below pixel resolution.
        stride=max(1,len(x)//5000);sel=np.unique(np.r_[np.arange(0,len(x),stride),len(x)-1])
        a.plot(x[sel],smooth[sel],color=color,lw=2.2,ls=line,zorder=5)
        a.set_ylim(0,limit);a.set_ylabel(label,color=color,fontsize=20);a.tick_params(axis='y',colors=color)
        a.yaxis.set_major_locator(MaxNLocator(5));a.yaxis.set_major_formatter(FuncFormatter(style.fmt));a.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlim(0,len(x)*1.015);ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    ax.set_xlabel('Node–realization rank',fontsize=20)
    # Large ranks use an explicit scale factor to prevent colliding tick labels.
    if len(x)>1000000:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1e6:g}'))
        ax.set_xlabel(r'Node–realization rank ($\times10^6$)',fontsize=18)
    elif len(x)>10000:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1e3:g}'))
        ax.set_xlabel(r'Node–realization rank ($\times10^3$)',fontsize=18)
    for letter,a in zip('abcd',axes):a.text(0,1.045,f'{letter})',transform=a.transAxes,fontsize=23,fontweight='bold',ha='left',va='bottom')
    return dict(alpha=pair['alpha'],beta=pair['beta'],n_samples=len(da),n_common_samples=int(common.sum()),r_degree=rs[0],r_strength=rs[1])


def render(stem,args):
    start=time.monotonic();folder=args.data/stem
    meta=json.loads((folder/'manifest.json').read_text());pairs=meta['pairs']
    ov,extov=norm_for_dataset(folder,pairs,'ov');cl,extcl=norm_for_dataset(folder,pairs,'cl')
    pages=(len(pairs)+2)//3;report={'draws':meta['draws'],'pairs':[],'point_raster_pixels':PIXELS,'subsampled':False}
    with PdfPages(args.out/f'{stem}.pdf') as pdf:
        for page in range(pages):
            batch=pairs[page*3:(page+1)*3];h=style.HEADER+style.SIDE+(len(batch)-1)*style.PITCH+style.BOTTOM
            fig=plt.figure(figsize=(style.WIDTH,h))
            for j,pair in enumerate(batch):
                report['pairs'].append(row(fig,h,j,folder,pair,(ov,cl)));gc.collect()
            fig.text(.5,1-.12/h,meta['name']+(f' · {page+1}/{pages}' if pages>1 else ''),ha='center',va='top',fontproperties=style.ANNOT,fontsize=22)
            for x,cmap,norm,ext,label in [(.12,'RdYlBu_r',ov,extov,'Cross-layer overlap'),(.60,'viridis',cl,extcl,'Clustering coeff.')]:
                cax=fig.add_axes([x,1-1.19/h,.28,.15/h]);bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',extend='max' if ext else 'neither')
                bar.set_label(label,fontsize=21,labelpad=8);bar.ax.xaxis.set_ticks_position('top');bar.ax.xaxis.set_label_position('top');bar.ax.xaxis.set_major_locator(MaxNLocator(6));bar.ax.xaxis.set_major_formatter(FuncFormatter(style.fmt));bar.ax.tick_params(labelsize=17,pad=4);bar.outline.set_linewidth(.8)
            pdf.savefig(fig,dpi=300);plt.close(fig);gc.collect()
            print(f'{stem}: page {page+1}/{pages}; {time.monotonic()-start:.1f}s',flush=True)
    report['elapsed_seconds']=time.monotonic()-start
    (args.out/f'{stem}.json').write_text(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('datasets',nargs='*');p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=OUT);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for stem in args.datasets or style.ORDER:render(stem,args)


if __name__=='__main__':main()
