"""Stage 5.4: CPU-only vector presentation of existing sealed CSV cells.

No model, API, raw review, prediction, label, checkpoint or metric execution.
Mean, sample SD, and paired differences are copied as already-sealed values.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT
OUT = Path(os.environ.get('PDPL_FIGURE_OUT', str(ROOT/'build/figures')))
OUT.mkdir(parents=True,exist_ok=True)
SOURCES = {'E01': ('results/final/final_test_results_summary.csv', '0852354a0049af09b3ae2823bb343ee4f29dd0df0ac744d2f65eb86fc382f2c8'), 'E02': ('results/final/final_test_results_all.csv', '277553f5c79636cb1a60229b90eff6d290631458e025341a394a42c329d90b19'), 'E03': ('results/final/final_test_core_comparisons.csv', 'f6478f2367741667ca8da057f6ac9685fe6722b63f2eeb0edcd86f5dee9aa7b9'), 'E04': ('results/final/final_test_llm_comparisons.csv', '79e8529a04734229f9ca006c6009c06fac238e4609737451d527af5612dadc82'), 'E21': ('results/final/mining_comparisons.csv', 'f1466415b70224fadac6a8a2a54a3a0129a35638eb1c74871303f8f15660529a'), 'E22': ('results/final/revised_v1_eligibility_audit.csv', '1e6c8a9adc2259a802d1f59516986839f95e9d07ddbc1147471e725c4145b1e1')}
SEEDS=('42','2024','2025')
DATASETS=('amazon_cg_or','bfrd_bengali')
DATASET_LABELS={'amazon_cg_or':'Amazon CG/OR','bfrd_bengali':'BFRD Bengali'}
BLUE='#0072B2'
ORANGE='#D55E00'
POINT_SIZE=4.6
SEED_MARKERS={'42':'o','2024':'s','2025':'^'}
SEED_OFFSETS={'42':-.15,'2024':0,'2025':.15}
SEED_COLOR='#84B8D4'
WHISKER_WIDTH=.75
ZERO_LINE_WIDTH=.75
plt.rcParams.update({
 'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
 'font.size':10,'axes.labelsize':10,'xtick.labelsize':9.5,'ytick.labelsize':10,
 'legend.fontsize':10,'mathtext.fontset':'stix',
 'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':180,
})

def sha(path):
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class FrozenPlot:
 def __init__(self,name):
  self.name=name;self.bindings=[];self.sources={}
 def load(self,sid):
  rel,expected=SOURCES[sid];source=EVIDENCE/rel;actual=sha(source)
  registry=json.loads((ROOT/'manifests/result_source_index.json').read_text(encoding='utf-8'))
  rec=next(x for x in registry['records'] if x['id']==sid)
  assert actual==rec['sha256']
  if expected: assert actual==expected
  self.sources[sid]={'path':rel,'sha256':actual}
  with source.open(encoding='utf-8-sig',newline='') as f:
   return [dict(row,__csv_line=i+2) for i,row in enumerate(csv.DictReader(f))]
 def value(self,sid,row,column,target):
  literal=row[column];assert literal!=''
  self.bindings.append({'target':target,'source_id':sid,'csv_line':row['__csv_line'],
   'column':column,'source_decimal_literal':literal,'plot_numeric_value':float(literal),
   'row_identity':{k:row[k] for k in ('dataset','protocol','method','seed','replicate','comparison','round_index','round','original_epoch','binding_id','left_binding_id','right_binding_id') if k in row},
   'transformation':'DECIMAL_TO_FLOAT_FOR_PLOTTING_ONLY'})
  return float(literal)
 def save(self,fig,notes,viewport_checks=None):
  fig.savefig(OUT/(self.name+'.pdf'),metadata={'Title':self.name,'Author':'','Creator':'Frozen evidence plotting; CPU only'})
  fig.savefig(OUT/(self.name+'.svg'),metadata={'Title':self.name,'Creator':'Frozen evidence plotting; CPU only'})
  fig.savefig(OUT/(self.name+'_preview.png'))
  plt.close(fig)
  payload={'status':'FROZEN_CELL_PRESENTATION_ONLY','stage':'5.4','figure':self.name,
   'GPU_USED':False,'GPU_REQUIRED':False,'metric_recomputation':False,'new_aggregation':False,'new_delta_computation':False,
   'raw_predictions_or_labels_read':False,'model_execution':False,'API_calls':False,
   'notes':notes,'sources':self.sources,'displayed_value_bindings':self.bindings,
   'viewport_checks':viewport_checks or [],
   'artifacts':{ext:{'path':self.name+'.'+ext,'sha256':sha(OUT/(self.name+'.'+ext))} for ext in ('pdf','svg')}}
  (OUT/(self.name+'_source_binding.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def panel_label(ax,text):
 ax.text(0,1.055,text,transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=10)

def grid(ax,direction='x'):
 ax.grid(axis=direction,color='#DDDDDD',linewidth=.5)
 ax.set_axisbelow(True)

def dot_whisker(ax,mean,row,sd):
 # Exact SD=0 stays zero. No minimum display width or fabricated interval.
 ax.errorbar(mean,row,xerr=sd,fmt='o',color=BLUE,ecolor='#666666',
  elinewidth=WHISKER_WIDTH,capsize=2,markersize=POINT_SIZE,
  markeredgecolor='white',markeredgewidth=.35)

def dataset_title(fig,axes_row,dataset):
 # Same physical separation and font in both result figures.
 pos=axes_row[0].get_position()
 fig.text(pos.x0,pos.y1+22/(72*fig.get_figheight()),DATASET_LABELS[dataset],
  ha='left',va='bottom',fontsize=11,fontweight='bold')
