"""Compact BFRD precision/contamination, all seeds and aligned rounds."""
from plot_common import *
from matplotlib.lines import Line2D

p=FrozenPlot('figure5_mining_dynamics')
all_rows=p.load('E21')
rows=[r for r in all_rows if r['dataset']=='bfrd_bengali' and r['replicate']=='replicate_1']
eligibility=p.load('E22')
assert len(rows)==12
fig,axes=plt.subplots(2,3,figsize=(6.27,4.80),sharex=True,sharey=True)
fig.subplots_adjust(left=.105,right=.985,bottom=.38,top=.92,wspace=.22,hspace=.34)
specs=(('pseudo_fake_precision','Precision'),('genuine_contamination_rate','Contamination'))
for ci,seed in enumerate(SEEDS):
 selected=sorted((r for r in rows if r['seed']==seed),key=lambda r:int(r['round_index']))
 assert [r['round_index'] for r in selected]==['1','2','3','4']
 for ri,(key,label) in enumerate(specs):
  ax=axes[ri,ci]
  for prefix,color,marker,style in (('original',ORANGE,'s','--'),('revised',BLUE,'o','-')):
   xs=[p.value('E21',r,'source_optimizer_steps',f'seed_{seed}/{key}/{prefix}/round_{r["round_index"]}/construction_step') for r in selected]
   ys=[p.value('E21',r,prefix+'_'+key,f'seed_{seed}/{key}/{prefix}/round_{r["round_index"]}') for r in selected]
   ax.plot(xs,ys,color=color,marker=marker,linestyle=style,linewidth=1.1,markersize=POINT_SIZE)
  ax.set_ylim(-.045,1.045);ax.set_xlim(165,835)
  ax.set_xticks((200,400,600,800));ax.set_yticks((0,.5,1),('0','.5','1'))
  if ci==0:ax.set_ylabel(label)
  if ri==0:panel_label(ax,'Seed '+seed)
  if ri==1:ax.set_xlabel('Construction step')
  grid(ax,'y')
fig.legend(handles=[Line2D([],[],color=ORANGE,marker='s',markersize=POINT_SIZE,linewidth=1.1,linestyle='--',label='Original B2'),Line2D([],[],color=BLUE,marker='o',markersize=POINT_SIZE,linewidth=1.1,linestyle='-',label='Revised v1')],loc='lower center',bbox_to_anchor=(.5,.23),ncol=2,frameon=False)
# Small Amazon counterexample inset, displayed as exact-source decimal proportions.
# Includes both methods' Q contamination and the existing Revised E/Q precision.
inset=fig.add_axes([.11,.025,.865,.15]);inset.set_axis_off()
inset.text(0,1.09,'Amazon / seed 42: counterexample rounds',ha='left',va='bottom',fontsize=10,fontweight='bold',transform=inset.transAxes)
columns=(.02,.17,.40,.65)
headers=('Round','Original Q contam.','Revised Q contam.','Revised E → Q precision')
for x,title in zip(columns,headers):inset.text(x,.91,title,fontsize=9.5,ha='left',va='center',transform=inset.transAxes)
for round_index,y in (('3',.54),('4',.15)):
 r=next(r for r in all_rows if (r['dataset'],r['seed'],r['replicate'],r['round_index'])==('amazon_cg_or','42','replicate_1',round_index))
 e=next(r for r in eligibility if (r['dataset'],r['seed'],r['replicate'],r['round'])==('amazon_cg_or','42','replicate_1',round_index))
 vals=[p.value('E21',r,prefix+'_genuine_contamination_rate',f'Amazon_seed42_round{round_index}/{prefix}/Q_contamination') for prefix in ('original','revised')]
 precision=[p.value('E22',e,k,f'Amazon_seed42_round{round_index}/Revised/{k}') for k in ('E_precision','Q_precision')]
 display=(round_index,f'{vals[0]:.4f}',f'{vals[1]:.4f}',f'{precision[0]:.4f} → {precision[1]:.4f}')
 for x,text in zip(columns,display):inset.text(x,y,text,fontsize=10,ha='left',va='center',transform=inset.transAxes)
inset.plot([0,1],[.74,.74],color='#888888',lw=.55,transform=inset.transAxes,clip_on=False)
p.save(fig,[
 'Amazon/42 rounds 3 and 4 added as a small counterexample inset. Q contamination comes directly from E21; Revised E and Q precision come directly from E22. Display is decimal rounding only, not metric recomputation.',
 'Inset reports both Original and Revised contamination rather than suppressing the unfavorable Revised rounds.', 
 'Two rows × three seeds: precision and contamination only. Recall remains in the diagnostic table.',
 'All BFRD seeds 42/2024/2025 and all four aligned rounds included; only the prespecified replicate_1 instance is shown.',
 'Post-run training-pool diagnostics, not test metrics; hidden truth was used only after training and sealing.',
 'Original epochs 2–5 align with Revised rounds 1–4 at 200/400/600/800 updates; histories differ. Rounds are not independent replicates.',
 'All precision/contamination cells copied directly rather than derived from counts or each other.'
])
