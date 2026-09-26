"""Prepare local author-acquired processed splits. Does not download data."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pdpl_frd.data_preparation import prepare, DATASETS
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=Path,required=True,help='Original processed review_text,label train/valid/test CSV root')
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--dataset',choices=DATASETS,action='append')
 a=p.parse_args();r=prepare(a.source,a.output,tuple(a.dataset or DATASETS))
 print(json.dumps({'protocol':r['protocol'],'output_files':r['output_files']},indent=2))
if __name__=='__main__':main()
