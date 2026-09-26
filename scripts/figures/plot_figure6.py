"""Four-panel paired-difference view from pre-existing sealed contrast cells."""
from plot_common import *
from matplotlib.lines import Line2D

p=FrozenPlot('figure6_llm_contrasts')
rows=p.load('E04')
fig,axes=plt.subplots(2,2,figsize=(6.27,4.8))
fig.subplots_adjust(left=.10,right=.985,bottom=.13,top=.88,wspace=.38,hspace=.68)
specs=(('ap_delta','AP difference',(-.045,.045),(-.04,-.02,0,.02,.04)),('fixed_macro_f1_delta','Fixed Macro-F1 difference',(-.0105,.0105),(-.01,0,.01)))
letters=iter('abcd')
for ri,dataset in enumerate(DATASETS):
 for ci,(column,ylabel,lim,ticks) in enumerate(specs):
  ax=axes[ri,ci]
  for comparison,color,marker,offset in (('M3-M1',BLUE,'o',-.13),('M3-M2',ORANGE,'s',0),('M2-M1','#009E73','^',.13)):
   selected=[next(r for r in rows if (r['dataset'],r['seed'],r['comparison'])==(dataset,seed,comparison)) for seed in SEEDS]
   ys=[p.value('E04',r,column,f'{dataset}/{comparison}/{column}/seed_{r["seed"]}') for r in selected]
   assert all(lim[0] <= value <= lim[1] for value in ys), 'A complete contrast is outside the presentation viewport'
   ax.plot([i+offset for i in range(3)],ys,marker=marker,linestyle='none',color=color,markersize=POINT_SIZE)
  ax.axhline(0,color='#555555',linewidth=ZERO_LINE_WIDTH)
  ax.set_xlim(-.35,2.35);ax.set_ylim(*lim);ax.set_yticks(ticks)
  ax.set_xticks((0,1,2),SEEDS);ax.set_xlabel('Training seed');ax.set_ylabel(ylabel)
  panel_label(ax,f'({next(letters)}) '+('Amazon CG/OR' if dataset=='amazon_cg_or' else 'BFRD Bengali'))
  grid(ax,'y')
fig.legend(handles=[Line2D([],[],marker='o',markersize=POINT_SIZE,ls='none',color=BLUE,label='M3 − M1'),Line2D([],[],marker='s',markersize=POINT_SIZE,ls='none',color=ORANGE,label='M3 − M2'),Line2D([],[],marker='^',markersize=POINT_SIZE,ls='none',color='#009E73',label='M2 − M1')],loc='upper center',bbox_to_anchor=(.5,.996),ncol=3,frameon=False)
p.save(fig,[
 'Exactly four panels: datasets as rows, AP and fixed-0.5 Macro-F1 differences as columns.',
 'All M3−M1, M3−M2 and M2−M1 contrasts for all three seeds copied directly from the existing comparison rows in sealed E04; no new subtraction or aggregation.',
 'Negative, zero and positive contrasts retained. AP is not threshold indexed.',
 'Validation-selected Macro-F1 and the shared seedless M4 predictor remain in Table 2; they are not plotted or omitted from the manuscript evidence.'
])
