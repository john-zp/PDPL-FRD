"""Reformat existing numerical table cells; no metric or aggregate calculation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/final'

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_table(output, name, rows, columns):
    with (output / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    lines += ['| ' + ' | '.join(str(r.get(c, '')) for c in columns) + ' |' for r in rows]
    (output / (name + '.md')).write_text('\n'.join(lines)+'\n', encoding='utf-8')

def reproduce(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    registry = json.loads((ROOT/'manifests/result_source_index.json').read_text(encoding='utf-8'))
    for source in registry['records']:
        assert hashlib.sha256((ROOT/source['path']).read_bytes()).hexdigest() == source['sha256']
    dataset_identity = json.loads((ROOT/'manifests/dataset_table_identity.json').read_text(encoding='utf-8'))
    for filename, digest in dataset_identity['files'].items():
        assert hashlib.sha256((RESULTS/filename).read_bytes()).hexdigest() == digest
    stats = read_csv(RESULTS/'dataset_protocol_statistics.csv')
    counts = read_csv(RESULTS/'protocol_observed_counts.csv')
    write_table(output, 'table2_split_statistics', stats, list(stats[0]))
    write_table(output, 'table2_protocol_composition', counts, list(counts[0]))
    rows = read_csv(RESULTS/'final_test_results_summary.csv')
    columns = ['dataset','method','n','prediction_identity'] + [
        f'{op}_{metric}_{aggregate}' for op in ['fixed','validation_selected']
        for metric in ['macro_f1','fake_f1','rrpr'] for aggregate in ['mean','sd']] + ['ap_mean','ap_sd']
    for name, protocol, methods in [('table3_protocol_a_core','A',['A1','A2','M1']),
                                     ('table4_auxiliary','A',['M1','M2','M3','M4']),
                                     ('table5_protocol_b','B',['B1','B2','Revised-PDPL-v1'])]:
        selected = [r for r in rows if r['protocol'] == protocol and r['method'] in methods]
        write_table(output, name, selected, columns)
    mining = read_csv(RESULTS/'mining_comparisons.csv')
    columns6 = ['dataset','seed','replicate','round_index','original_epoch','source_optimizer_steps'] + [
        f'{method}_{metric}' for method in ['original','revised'] for metric in
        ['pseudo_fake_precision','pseudo_fake_recall','genuine_contamination_rate','hidden_genuine_selection_rate']]
    primary_mining = [r for r in mining if r['dataset']=='bfrd_bengali' and r['replicate']=='replicate_1']
    assert len(primary_mining)==12
    write_table(output, 'table6_bfrd_mining', primary_mining, columns6)
    all_rows = read_csv(RESULTS/'final_test_results_all.csv')
    primary = [r for r in all_rows if r['replicate']=='replicate_1']
    assert len(primary)==48
    write_table(output, 'appendix_b_primary', primary,
                ['dataset','protocol','seed','method','fixed_macro_f1','validation_selected_macro_f1','ap'])
    receipt={'status':'EXACT_EXISTING_CELL_REFORMATTING_ONLY', 'metric_recomputation':False,
             'aggregation':False,'threshold_selection':False,'primary_rows':48,
             'display':'Full source precision; mean/SD columns are copied, not recomputed. M4 shared predictor has no seed SD.',
             'diagnostic_units':'Table6 proportions retained exactly; manuscript percentages are display-unit conversion.',
             'sources':registry['records']}
    (output/'table_reproduction_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('build/tables'))
    a=p.parse_args();reproduce(a.output);print('PASS: existing table cells copied without metric computation')
if __name__=='__main__':main()
