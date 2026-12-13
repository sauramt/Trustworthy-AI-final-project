"""Render prediction plots from the compact, audited curve_data.npz export."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
METHODS=['A','B','Dent50','Drand50','D50']
COLORS=['#737b85','#1647a0','#af7216','#637f9b','#17796e']


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    with np.load(HERE/'curve_data.npz',allow_pickle=False) as data:
        fig,axes=plt.subplots(1,2,figsize=(6.2,2),layout='constrained')
        coverage=np.arange(1,10001)/10000
        for m,color in zip(METHODS,COLORS):
            v=data[f'risk_{m}'];mu=v.mean(0);sd=v.std(0,ddof=1)
            for ax in axes:
                ax.plot(coverage,mu,lw=1.1,label=m,color=color)
                ax.fill_between(coverage,np.maximum(0,mu-sd),mu+sd,color=color,alpha=.09)
        axes[0].set_xlim(0,1);axes[1].set_xlim(.75,1)
        axes[0].set_title('Full coverage');axes[1].set_title('High coverage detail')
        for ax in axes:ax.set_xlabel('Coverage');ax.set_ylabel('Selective error rate');ax.grid(alpha=.15)
        axes[0].legend(fontsize=6,frameon=False,ncol=2)
        fig.savefig(HERE/'figures/risk_coverage.pdf',bbox_inches='tight');plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(6.2,1.9),layout='constrained')
        axes[0].plot([0,1],[0,1],':',color='gray',lw=1)
        for i,(m,color) in enumerate(zip(METHODS,COLORS)):
            b=data[f'bins_{m}'];keep=b[:,0]>0
            axes[0].plot(b[keep,2]/b[keep,0],b[keep,1]/b[keep,0],'-o',ms=2,lw=.8,label=m,color=color)
            v=data[f'ece_{m}']
            axes[1].scatter(v,i+np.linspace(-.12,.12,5),s=8,color='#a2a6ad')
            axes[1].errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='o',ms=4,capsize=3,color=color)
        axes[0].set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1))
        axes[0].legend(fontsize=6,frameon=False,ncol=2)
        axes[1].set_yticks(range(5),METHODS);axes[1].invert_yaxis();axes[1].set_xlabel('ECE')
        fig.savefig(HERE/'figures/calibration.pdf',bbox_inches='tight');plt.close(fig)


if __name__=='__main__':main()
