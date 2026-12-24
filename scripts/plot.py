import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def plot(indexed, output, otc, alpha):
    matplotlib.rcParams.update({'pdf.fonttype':42,'font.size':8.4,'font.family':'DejaVu Sans'})
    fig, axes = plt.subplots(2, 1, figsize=(3.46,3.35), gridspec_kw={'height_ratios':[10,3]}, sharex=True)
    for ds,ax,ss in [('OTC',axes[0],otc), ('Alpha',axes[1],alpha)]:
        x = np.array([[indexed.loc[(ds,s,'full'),m] - indexed.loc[(ds,s,'no_gnn_time'),m]
                       for m in ('AUC','AP')] for s in ss]) * 100
        ys=np.arange(len(ss))[::-1]
        for i,y in enumerate(ys):
            if i%2==0: ax.axhspan(y-.5,y+.5,color='#f0f4f6',zorder=-1)
        ax.axvline(0,lw=1,color='#465463')
        ax.hlines(ys,x[:,0],x[:,1],color='#9eaebb',lw=1.3)
        for i,(c,marker,label) in enumerate([('#0a507d','o','AUC'),('#bb4c0e','D','AP')]):
            ax.scatter(x[:,i],ys,c=c,marker=marker,s=19,zorder=4,label=label)
        ax.set_yticks(ys,[str(s) for s in ss])
        ax.set_ylim(-.5,len(ss)-.5)
        ax.set_xlim(-1.6,4.2)
        ax.set_xticks(range(-1,5))
        ax.tick_params(length=0,pad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',lw=.4,color='#c3d0d5')
        ax.set_title('Bitcoin '+ds,loc='left',fontsize=9,fontweight='bold',pad=4)
        if ds=='OTC':ax.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1.03,.98),handletextpad=.25,columnspacing=.5,borderpad=.1)
        else:ax.set_xlabel('Full minus no graph time (percentage points)',fontsize=8)

    fig.subplots_adjust(left=.14,right=.975,bottom=.136,top=.925,hspace=.31)
    fig.savefig(output/'recency.pdf')
    fig.savefig(output/'recency.png', dpi=220)
    plt.close(fig)
