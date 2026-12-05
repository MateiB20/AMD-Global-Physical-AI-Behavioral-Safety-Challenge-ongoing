"""Merge completed local generation shards into Train.csv (own synthetic training only)."""
import argparse,csv,json
from pathlib import Path

def finalize(workspace,workers=1,expected=None):
    root=Path(workspace).resolve()/'generated';rows=[];columns=None
    for worker in range(workers):
        with (root/f'labels_worker{worker}.csv').open(newline='') as f:
            reader=csv.DictReader(f)
            if columns is None:columns=reader.fieldnames
            assert columns==reader.fieldnames
            rows.extend(reader)
    assert len({r['ID'] for r in rows})==len(rows)
    if expected is not None:assert len(rows)==expected,(len(rows),expected)
    rows.sort(key=lambda r:r['ID'])
    for row in rows:assert (root/row['sequence_path']).is_file()
    with (root/'Train.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    print(json.dumps({'rows':len(rows),'csv':str(root/'Train.csv')}))
    return root/'Train.csv'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--expected',type=int);finalize(**vars(p.parse_args()))
