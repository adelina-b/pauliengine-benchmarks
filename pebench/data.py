"""Read the selected samples, independently reconstruct the statistics."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
KEY=('interface','library','threads','scan','op','n_terms','n_qubits','weight')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())
def key(row):return tuple(row[k] for k in KEY)


def samples(folder):
    with gzip.open(folder/'timings.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            for name in ('threads','n_terms','n_qubits','instance','repetition','seed_base','batch_size'):r[name]=int(r[name])
            r['weight']=int(r['weight']) if r['weight'] else None
            r['time_s']=float(r['time_s']);yield r


def records(folder):
    with gzip.open(folder/'records.jsonl.gz','rt') as f:
        for line in f:yield json.loads(line)


def validation_coverage(rows):
    counts=collections.Counter();maxdev=collections.defaultdict(float)
    for r in rows:
        t=r['task'];v=r.get('validation',{});scope=v.get('scope','complete_coefficients') if v.get('checked') else 'not_checked';k=(t['interface'],t['library'],scope);counts[k]+=1
        if v.get('max_deviation') is not None:maxdev[k]=max(maxdev[k],v['max_deviation'])
    return [dict(interface=i,library=l,scope=s,records=n,max_abs_deviation=maxdev.get((i,l,s))) for (i,l,s),n in sorted(counts.items())]


def statistics_check(folder, recs, inputs, builds):
    rows=read(folder/'summary.json');index={key(r):r for r in rows};assert len(index)==len(rows)
    groups=collections.defaultdict(lambda:collections.defaultdict(dict));count=0
    for r in samples(folder):
        k=key(r);assert k in index and r['time_s']>0 and math.isfinite(r['time_s'])
        rec=recs[r['task_id']];assert rec['input_id']==r['input_id'] and r['input_id'] in inputs
        assert rec['source_record_sha256']==r['source_record_sha256'] and rec['implementation_hash']==r['implementation_hash'] and r['implementation_hash'] in builds
        group=groups[k][r['instance']];assert r['repetition'] not in group;group[r['repetition']]=r['time_s'];count+=1
    complete=0
    from benchmarks.cluster.model import statistics_for_instances
    for k,row in index.items():
        g=groups[k];values=[list(g[i].values()) for i in sorted(g)];stats=statistics_for_instances(values)
        for field,v in stats.items():
            w=row.get(field)
            assert (v is None and w is None) or (v is not None and w is not None and math.isclose(v,w,rel_tol=1e-10,abs_tol=1e-16)),(k,field,v,w)
        if row['status']=='complete':
            assert set(g)==set(range(10)) and all(set(x)==set(range(10)) for x in g.values()),k
            complete+=1
    return dict(points=len(rows),complete_points=complete,timings=count)


def verify(release,checksums=True):
    if checksums:
        for rel,h in read(release/'checksums.json').items():assert sha(release/rel)==h,rel
    ordinary=release/'data/ordinary';builds=read(release/'provenance/builds.json');inputs=read(ordinary/'inputs.json')
    recs={r['record_id']:r for r in records(ordinary)};assert len(recs)==46180
    assert validation_coverage(recs.values())==read(release/'reports/validation-coverage.json')
    with gzip.open(release/'provenance/task-sources.jsonl.gz','rt') as f:
        source_index={r['record_id']:r for r in map(json.loads,f)}
    snapshots=read(release/'provenance/source-snapshots.json');assert set(source_index)==set(recs)
    for r in recs.values():
        assert r['input_id'] in inputs and r['implementation_hash'] in builds
        assert source_index[r['record_id']]['benchmark_commit'] in snapshots
    report=statistics_check(ordinary,recs,inputs,builds);assert report==dict(points=4802,complete_points=4134,timings=414460)
    ext=ordinary/'extended-qubits';extra=statistics_check(ext,read(ext/'records.json'),read(ext/'inputs.json'),builds)
    assert extra==dict(points=24,complete_points=24,timings=2400)
    # Check every distributed plot's data dependencies and exact numerical cells.
    index={key(r):r for r in read(ordinary/'summary.json')}
    count=0
    for spec in read(release/'figures.yaml'):
        for suffix in ('.pdf','.svg','.png'):assert (release/(spec['path']+suffix)).is_file()
        with (release/spec['points']).open() as f:
            for row in csv.DictReader(f):
                for k in ('threads','n_terms','n_qubits'):row[k]=int(row[k])
                if spec['kind']=='runtime_factors':
                    weight=4 if row['scan'].endswith('local') else None
                    r=index.get(tuple(row[k] if k!='weight' else weight for k in KEY)); ref=index.get((row['interface'],'pauliengine',row['threads'],row['scan'],row['op'],row['n_terms'],row['n_qubits'],weight))
                    expected=r['mean_s']/ref['mean_s'] if r and ref and r['status']==ref['status']=='complete' else None
                    assert (expected is None and not row['runtime_factor']) or (expected is not None and math.isclose(expected,float(row['runtime_factor']),rel_tol=1e-12))
                else:
                    row['weight']=int(row['weight']) if row['weight'] else None
                    r=index[key(row)];assert row['status']==r['status']
                    for field in ('mean_s','input_mean_sem_s'):
                        if r.get(field) is not None:assert math.isclose(float(row[field]),r[field],rel_tol=1e-12)
                count+=1
    with (ordinary/'operation-ratios.csv').open() as f:actual=list(csv.DictReader(f))
    expected=operation_ratios(ordinary);assert len(actual)==len(expected)==30
    for a,b in zip(actual,expected):
        assert a['scan']==b['scan'] and int(a['n_qubits'])==b['n_qubits']
        for k in ('mean_product_s','mean_commutator_s','time_ratio','paired_delta_sem'):assert math.isclose(float(a[k]),b[k],rel_tol=1e-10)
    return dict(passed=True,ordinary=report,extended_qubits=extra,records=len(recs),input_recipes=len(inputs),figure_rows_verified=count,ratios_verified=len(expected))


def operation_ratios(folder):
    group=collections.defaultdict(list);pair_ids=collections.defaultdict(set)
    for source in (folder,folder/'extended-qubits'):
        for r in samples(source):
            if r['interface']=='frontend' and r['library']=='pauliengine' and r['threads']==1 and r['n_terms']==316 and r['scan'] in ('qubits_dense','qubits_local'):
                k=(r['scan'],r['n_qubits'],r['op'],r['instance']);group[k].append(r['time_s']);pair_ids[k[:2]+(k[3],)].add(r['input_id'])
    assert all(len(v)==1 for v in pair_ids.values())
    ratios=[]
    for scan,n in sorted({(x[0],x[1]) for x in group}):
        assert all(len(group[(scan,n,op,i)])==10 for i in range(10) for op in ('product','commutator'))
        a=[statistics.mean(group[(scan,n,'product',i)]) for i in range(10)];b=[statistics.mean(group[(scan,n,'commutator',i)]) for i in range(10)]
        ma,mb=statistics.mean(a),statistics.mean(b);ratio=ma/mb;sem=statistics.stdev([(x-ratio*y)/mb for x,y in zip(a,b)])/math.sqrt(10)
        ratios.append(dict(scan=scan,n_qubits=n,n_terms=316,mean_product_s=ma,mean_commutator_s=mb,time_ratio=ratio,paired_delta_sem=sem))
    return ratios
