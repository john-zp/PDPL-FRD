"""Protocol B final-test dot/whisker plot from sealed means and sample SDs."""
from plot_common import *
from matplotlib.lines import Line2D

p=FrozenPlot('figure4_protocol_b_final')
rows=p.load('E01')
individual=p.load('E02')
fig,axes=plt.subplots(2,3,figsize=(6.27,4.10),sharey=True)
fig.subplots_adjust(left=.14,right=.96,bottom=.19,top=.83,wspace=.30,hspace=.94)
methods=('B1','B2','Revised-PDPL-v1')
labels=('B1','Original B2','Revised v1')
specs=(('fixed_macro_f1','Fixed Macro-F1'),('validation_selected_macro_f1','Selected Macro-F1'),('ap','AP'))
letters=iter('abcdef');checks=[]
for ri,dataset in enumerate(DATASETS):
 for ci,(key,label) in enumerate(specs):
  ax=axes[ri,ci]
  for yi,method in enumerate(methods):
   r=next(r for r in rows if (r['dataset'],r['protocol'],r['method'])==(dataset,'B',method))
   assert r['n']=='3'
   mean=p.value('E01',r,key+'_mean',f'{dataset}/{method}/{key}/sealed_mean')
   sd=p.value('E01',r,key+'_sd',f'{dataset}/{method}/{key}/sealed_sample_SD')
   # Only validate plotted whisker containment; these are not re-estimated statistics.
   assert .92 <= mean-sd and mean+sd <= 1
   checks.append({'dataset':dataset,'method':method,'metric':key,'viewport':[.915,1.0],'full_whisker_visible':True})
   for seed in SEEDS:
    sr=next(r for r in individual if (r['dataset'],r['protocol'],r['method'],r['seed'],r['replicate'])==(dataset,'B',method,seed,'replicate_1'))
    value=p.value('E02',sr,key,f'{dataset}/{method}/{key}/seed_{seed}/replicate_1')
    assert .92 <= value <= 1, ('Seed point outside viewport', dataset,method,key,seed,value)
    ax.plot(value,yi+SEED_OFFSETS[seed],marker=SEED_MARKERS[seed],ls='none',
     markersize=3.0,color=SEED_COLOR,markeredgewidth=.55,zorder=3)
   dot_whisker(ax,mean,yi,sd)
  ax.set_yticks(range(3),labels);ax.set_ylim(2.6,-.6)
  ax.set_xlim(.915,1);ax.set_xticks((.92,.96,1),('.92','.96','1.00'))
  if ri==1:ax.set_xlabel('Score')
  panel_label(ax,f'({next(letters)}) {label}')
  grid(ax)
 dataset_title(fig,axes[ri],dataset)
fig.legend(handles=[
 Line2D([],[],marker='o',ms=POINT_SIZE,ls='-',color=BLUE,label='Mean ± SD'),
 *[Line2D([],[],marker=SEED_MARKERS[s],ms=3,ls='none',color=SEED_COLOR,label='Seed '+s) for s in SEEDS]
 ],loc='lower center',bbox_to_anchor=(.54,.006),ncol=4,frameon=False,handlelength=1.2,columnspacing=.9)
p.save(fig,[
 'All three independent training seeds are overlaid as smaller lighter markers with fixed vertical offsets; offsets are for visual separation only.',
 'Each seed point is copied from E02 replicate_1; replicate_2 is never used as a seed. All prior E01 means and sample SD values are retained.',
 'Protocol B final-test comparison only: B1, Original B2, Revised v1. M4 is not placed on these trained-model axes.',
 'All 18 means and 18 sample SDs copied directly from sealed E01. No mean, SD, result metric or paired difference is recomputed.',
 'The same continuous 0.915–1.00 range and dot/whisker visual grammar as Protocol A. No broken axis; complete SD whiskers remain visible.',
 'Selected Macro-F1 uses previously frozen validation-derived thresholds on final test; AP is threshold independent.',
 'The unfavorable BFRD Revised-v1 comparison remains visible alongside the favorable Amazon comparison.'
],checks)
