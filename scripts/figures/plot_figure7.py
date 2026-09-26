"""Figure 7: unchanged pre-existing deltas; no new subtraction or inference."""
from plot_common import *
from matplotlib.lines import Line2D

p=FrozenPlot('figure7_metric_divergence')
core=p.load('E03');llm=p.load('E04')
fig,axes=plt.subplots(1,3,figsize=(6.27,3.9),sharex=True,sharey=True)
fig.subplots_adjust(left=.105,right=.985,bottom=.395,top=.84,wspace=.16)
panels=(('E03',core,('M1-A1',),'(a) M1 − A1'),
        ('E03',core,('Revised-PDPL-v1-B2',),'(b) Revised v1 − B2'),
        ('E04',llm,('M3-M1','M3-M2'),'(c) M3 − M1 / M2'))
for ax,(sid,source,comparisons,title) in zip(axes,panels):
 for comparison in comparisons:
  for dataset,color in zip(DATASETS,(BLUE,ORANGE)):
   for seed in SEEDS:
    r=next(r for r in source if (r['dataset'],r['seed'],r['comparison'])==(dataset,seed,comparison))
    assert r['left_binding_id'].endswith('/replicate_1') and r['right_binding_id'].endswith('/replicate_1')
    x=p.value(sid,r,'fixed_macro_f1_delta',f'{comparison}/{dataset}/seed_{seed}/x_fixed_Macro_F1_delta')
    y=p.value(sid,r,'ap_delta',f'{comparison}/{dataset}/seed_{seed}/y_AP_delta')
    assert -.021 <= x <= .024 and -.04 <= y <= .08, ('Point outside fixed viewport',comparison,dataset,seed,x,y)
    ax.plot(x,y,marker=SEED_MARKERS[seed],ls='none',markersize=4.7,
      markerfacecolor='white' if comparison=='M3-M2' else color,
      markeredgecolor=color,markeredgewidth=1.0,zorder=4)
 ax.axhline(0,color='#555555',lw=ZERO_LINE_WIDTH);ax.axvline(0,color='#555555',lw=ZERO_LINE_WIDTH)
 ax.set_xlim(-.021,.024);ax.set_ylim(-.04,.08)
 ax.set_xticks((-.02,0,.02),('−.02','0','.02'))
 ax.set_yticks((-.04,0,.04,.08),('−.04','0','.04','.08'))
 ax.set_xlabel('Δ Macro-F1 (fixed 0.5)',fontsize=9.5)
 panel_label(ax,title)
 grid(ax,'both')
axes[0].set_ylabel('Δ AP')
legend1=fig.legend(handles=[Line2D([],[],color=c,lw=2,label=lab) for c,lab in ((BLUE,'Amazon CG/OR'),(ORANGE,'BFRD Bengali'))],loc='lower center',bbox_to_anchor=(.52,.20),ncol=2,frameon=False,handlelength=1.3,columnspacing=1.8)
legend2=fig.legend(handles=[Line2D([],[],marker=SEED_MARKERS[s],ls='none',ms=4.7,color='#555555',label='Seed '+s) for s in SEEDS],loc='lower center',bbox_to_anchor=(.52,.108),ncol=3,frameon=False,handlelength=.9,columnspacing=1.3)
legend3=fig.legend(handles=[Line2D([],[],marker='o',ls='none',ms=4.7,color='#555555',mfc=fill,label=lab) for fill,lab in (('#555555','M3 − M1'),('white','M3 − M2'))],loc='lower center',bbox_to_anchor=(.52,.024),ncol=2,frameon=False,handlelength=.9,columnspacing=1.6)
p.save(fig,[
 'x is the existing fixed_macro_f1_delta field; y is the existing ap_delta field. Every coordinate is copied from E03/E04 without recomputing differences.',
 'Panels contain six M1−A1 points, six Revised-v1−Original-B2 points, and twelve M3−M1/M3−M2 points; all two datasets and three prespecified seeds retained.',
 'Dataset is color; seed is marker shape; in panel (c), filled markers mean M3−M1 and hollow markers mean M3−M2. No jitter or data-coordinate displacement is applied.',
 'All source comparisons bind replicate_1 instances. Replicate_2 is excluded.',
 'The zero lines indicate direction only, not null-hypothesis tests; no significance or causal inference is drawn.'
])
