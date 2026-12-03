"""Commands for verifying, rendering, and rerunning the benchmark artifact."""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace

from .data import ROOT,read,verify,records


def smoke(out,measure):
    # Run the same frontend adapter and independent table reference as production.
    from benchmarks.cluster.model import identify
    from benchmarks.cluster.worker import run_frontend
    import importlib.metadata
    out.mkdir(parents=True,exist_ok=False)
    registry={'frontends':{'pauliengine':{'status':'ready','python':sys.executable,'version':importlib.metadata.version('pauliengine')}},'sources':{},'environment':{'kind':'local smoke'}}
    result=[]
    for weight in (None,4):
        for op in ('product','commutator','string'):
            if op=='string' and weight is not None:continue
            t=identify(dict(interface='frontend',library='pauliengine',name='PauliEngine',threads=1,threaded=True,instance=0,instances=1,repeats=3 if measure else 1,seed_base=0,scan='string' if op=='string' else 'terms_local' if weight else 'terms_dense',weight=weight,op=op,n_terms=1 if op=='string' else 8,n_qubits=8,profile='smoke',protocol='local-smoke'),registry)
            row=run_frontend(t,registry,out/'unused.json',out/(t['task_id']+'.jsonl'));assert row['validation']['passed'];result.append(dict(task=t,**row))
    report={'passed':True,'profile':'smoke','package_version':registry['frontends']['pauliengine']['version'],'records':result};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':True,'checks':len(result),'report':str(out/'report.json')}))


def prepare_replay(release,registry_path,out,interface,library,threads,limit,implementation,extended,scan,op,n_terms):
    """Recreate selected tasks for a newly prepared implementation registry."""
    from benchmarks.cluster import cli
    from benchmarks.cluster.model import identify,atomic
    reg=read(registry_path);package='pauliengine' if library in ('parts','unweighted','pauliengine_dense','unweighted_dense') else library
    entry=reg['native' if interface=='native' else 'frontends'][package];assert entry['status']=='ready'
    tasks=[];source=release/'data/ordinary'
    selected=read(source/'extended-qubits/records.json').values() if extended else records(source)
    for r in selected:
        t=r['task']
        if t['interface']==interface and t['library']==library and t['threads']==threads and (implementation is None or r['implementation_hash']==implementation) and (scan is None or t['scan']==scan) and (op is None or t['op']==op) and (n_terms is None or t['n_terms']==n_terms):
            tasks.append(identify(dict(t,previous_record_id=t['task_id'],independent_sizes=True),reg))
    tasks=sorted(tasks,key=lambda t:(t['scan'],t['op'],t['n_qubits'],t['n_terms'],t['instance']))
    if limit:tasks=tasks[:limit]
    if not tasks:raise ValueError('No matching archived tasks')
    blocks=[dict(route={k:t[k] for k in ('interface','library','name','threaded')},threads=threads,instance=t['instance'],tasks=[t]) for t in tasks]
    cli.create(SimpleNamespace(registry=registry_path,profile='production',instances=10,repeats=10,seed=0,run_dir=out,blocks=blocks))
    print(f'{len(blocks)} independently restartable tasks in {out}')


def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='command',required=True)
    for name in ('list-figures','verify-data','render','render-tables','validate','run','prepare-replay','run-block','aggregate'):
        p=subs.add_parser(name);p.add_argument('--release',default='paper-v1')
        if name=='render':
            select=p.add_mutually_exclusive_group(required=True);select.add_argument('--all',action='store_true');select.add_argument('--figure');p.add_argument('--out',type=Path,default=Path('build'));p.add_argument('--font-collection',type=Path)
        if name=='render-tables':p.add_argument('--out',type=Path,default=Path('build/tables'))
        if name in ('validate','run'):
            p.add_argument('--out',type=Path,required=True);p.add_argument('--profile',choices=['smoke'],default='smoke')
            if name=='run':p.add_argument('--experiment',choices=['ordinary'],default='ordinary')
        if name=='prepare-replay':
            p.add_argument('--registry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--interface',choices=['frontend','native','pairloop'],required=True);p.add_argument('--library',required=True);p.add_argument('--threads',type=int,choices=[1,16,64],required=True);p.add_argument('--limit',type=int);p.add_argument('--implementation',help='Filter archived measured implementation fingerprint');p.add_argument('--extended-qubits',action='store_true')
            p.add_argument('--scan');p.add_argument('--op');p.add_argument('--n-terms',type=int)
        if name in ('run-block','aggregate'):p.add_argument('--run-dir',type=Path,required=True)
        if name=='run-block':p.add_argument('--index',type=int,required=True);p.add_argument('--max-call',type=float,default=60.);p.add_argument('--retry-errors',action='store_true')
    a=parser.parse_args();release=ROOT/'releases'/a.release
    if a.command=='verify-data':print(json.dumps(verify(release),indent=2))
    elif a.command=='list-figures':
        for figure in read(release/'figures.yaml'):print(figure['id'],figure['path']+'.pdf')
    elif a.command=='render':
        from .render import render
        out=a.out.resolve()
        if out==release or release in out.parents:raise ValueError('Write regenerated figures outside the release')
        render(release,out,a.figure,a.font_collection)
    elif a.command=='render-tables':
        from .data import operation_ratios,validation_coverage
        from .render import Data,v,write_csv
        out=a.out.resolve()
        if out==release or release in out.parents:raise ValueError('Write regenerated tables outside the release')
        write_csv(out/'runtime-factors.csv',v.factor_rows(Data(release)))
        write_csv(out/'operation-ratios.csv',operation_ratios(release/'data/ordinary'))
        (out/'validation-coverage.json').write_text(json.dumps(validation_coverage(records(release/'data/ordinary')),indent=2)+'\n')
    elif a.command in ('validate','run'):
        for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','JULIA_NUM_THREADS']:os.environ[var]='1'
        smoke(a.out,a.command=='run')
    elif a.command=='prepare-replay':prepare_replay(release,a.registry.resolve(),a.out.resolve(),a.interface,a.library,a.threads,a.limit,a.implementation,a.extended_qubits,a.scan,a.op,a.n_terms)
    elif a.command=='run-block':
        from benchmarks.cluster.cli import run_block
        run_block(a)
    elif a.command=='aggregate':
        from benchmarks.cluster.cli import aggregate
        a.plot=False;report=aggregate(a);sys.exit(0 if report['passed'] else 1)


if __name__=='__main__':main()
