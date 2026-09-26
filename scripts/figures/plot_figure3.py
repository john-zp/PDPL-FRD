"""Original-manuscript dot/whisker style; Protocol A trained models only."""
from plot_common import *
from matplotlib.lines import Line2D

p=FrozenPlot('figure3_protocol_a_final')
rows=p.load('E01')
individual=p.load('E02')
fig,axes=plt.subplots(2,3,figsize=(6.27,4.70),sharey=True)
fig.subplots_adjust(left=.14,right=.96,bottom=.17,top=.86,wspace=.30,hspace=.88)
methods=('A1','A2','M1','M2','M3')
specs=(('fixed_macro_f1','Fixed Macro-F1'),('validation_selected_macro_f1','Selected Macro-F1'),('ap','AP'))
letters=iter('abcdef');checks=[]
for ri,dataset in enumerate(DATASETS):
 for ci,(key,label) in enumerate(specs):
  ax=axes[ri,ci]
  for yi,method in enumerate(methods):
   r=next(r for r in rows if (r['dataset'],r['protocol'],r['method'])==(dataset,'A',method))
   assert r['n']=='3'
   mean=p.value('E01',r,key+'_mean',f'{dataset}/{method}/{key}/sealed_mean')
   sd=p.value('E01',r,key+'_sd',f'{dataset}/{method}/{key}/sealed_sample_SD')
   # Geometric containment of the sealed whisker; not a metric recalculation.
   assert .92 <= mean-sd and mean+sd <= 1
   checks.append({'dataset':dataset,'method':method,'metric':key,'viewport':[.915,1.0],'full_whisker_visible':True})
   for seed in SEEDS:
    sr=next(r for r in individual if (r['dataset'],r['protocol'],r['method'],r['seed'],r['replicate'])==(dataset,'A',method,seed,'replicate_1'))
    value=p.value('E02',sr,key,f'{dataset}/{method}/{key}/seed_{seed}/replicate_1')
    assert .92 <= value <= 1, ('Seed point outside viewport', dataset,method,key,seed,value)
    ax.plot(value,yi+SEED_OFFSETS[seed],marker=SEED_MARKERS[seed],ls='none',
     markersize=3.0,color=SEED_COLOR,markeredgewidth=.55,zorder=3)
   dot_whisker(ax,mean,yi,sd)
  ax.set_yticks(range(5),methods)
  ax.set_ylim(4.6,-.6)
  ax.set_xlim(.915,1)
  ax.set_xticks((.92,.96,1),('.92','.96','1.00'))
  if ri==1:ax.set_xlabel('Score')
  panel_label(ax,f'({next(letters)}) {label}')
  grid(ax)
 # Dataset-block headers are separate from the metric labels, matching the
 # original horizontal multi-metric visual grammar without dense legends.
 dataset_title(fig,axes[ri],dataset)
fig.legend(handles=[
 Line2D([],[],marker='o',ms=POINT_SIZE,ls='-',color=BLUE,label='Mean ± SD'),
 *[Line2D([],[],marker=SEED_MARKERS[s],ms=3,ls='none',color=SEED_COLOR,label='Seed '+s) for s in SEEDS]
 ],loc='lower center',bbox_to_anchor=(.54,.006),ncol=4,frameon=False,handlelength=1.2,columnspacing=.9)
p.save(fig,[
 'All three independent training seeds are overlaid as smaller lighter markers with fixed vertical offsets; offsets are for visual separation only.',
 'Each seed point is copied from E02 replicate_1; replicate_2 is never used as a seed. All prior E01 means and sample SD values are retained.',
 'Protocol A trained models A1/A2/M1/M2/M3 only; no Protocol B or M4 is placed on this axis.',
 'The original manuscript Figure 3 on PDF page 24 supplies only the visual grammar: left method rows, horizontal metric panels, blue dots, thin gray horizontal whiskers, white background.',
 'All 30 means and 30 sample SDs copied directly from sealed E01; no metric, mean, SD, ranking or difference recomputation.',
 'One continuous 0.915–1.00 x-axis in every panel; no broken axis. Complete SD whiskers remain visible.',
 'Selected Macro-F1 denotes frozen validation-selected thresholds applied to final test; AP is not threshold indexed.'
],checks)
