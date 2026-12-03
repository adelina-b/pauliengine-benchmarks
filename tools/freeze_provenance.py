"""Capture the exact executed benchmark source lineage for an imported release.

This maintainer command uses the original archives and benchmark Git history.
Readers need only the resulting release files for verification or plotting.
"""
from __future__ import annotations

import argparse, collections, gzip, hashlib, io, json, subprocess, tarfile
from pathlib import Path
from pebench.data import records,read
from tools.export_release import public, gztext, dump, reconstruct
from benchmarks.cluster.model import digest


def freeze(source, history, release):
    out=release/'provenance';ordinary=release/'data/ordinary'
    selected=collections.defaultdict(list)
    for r in records(ordinary): selected[r['source_campaign']].append(r)
    origins=collections.defaultdict(list);index={}
    for campaign,rows in selected.items():
        idx={}
        files=sorted((source/campaign/'provenance').glob('*manifest.json'),key=lambda p:(p.name.count('base-'),'addition' not in p.name),reverse=True)
        for path in files:
            m=read(path);revision=m['benchmark_commit']
            origins[revision].append(dict(run=campaign,manifest=path.name,manifest_hash=m['manifest_hash']))
            if 'composition' in m:continue
            for block in m['blocks']:
                for t in block['tasks']:idx[t['task_id']]=(revision,m['manifest_hash'])
        for r in rows:
            tid=r['record_id'];revision,mhash=idx[tid];index[tid]=dict(record_id=tid,benchmark_commit=revision,manifest_hash=mhash)
    ext=source/'20261130-licca-ratio-extension-v2-production'/'provenance/manifest.json';m=read(ext)
    origins[m['benchmark_commit']].append(dict(run=ext.parents[1].name,manifest=ext.name,manifest_hash=m['manifest_hash']))
    with gztext(out/'task-sources.jsonl.gz') as f:
        for tid,r in sorted(index.items()):f.write(json.dumps(r,separators=(',',':'))+'\n')
    snapshots={}
    for revision,refs in sorted(origins.items()):
        names=subprocess.check_output(['git','ls-tree','-r','--name-only',revision,'benchmarks/related','benchmarks/cluster'],cwd=history,text=True).splitlines()
        files=[x for x in names if x.startswith('benchmarks/related/') or Path(x).name in ('model.py','worker.py','cli.py','setup.py','sparse_refresh.py','lowweight_completion.py','ratio_extension.py','weight4.py','qubits_local.py')]
        archive=out/'source-snapshots'/(revision+'.tar.gz');archive.parent.mkdir(exist_ok=True)
        hashes={}
        with archive.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w') as tree:
            for name in files:
                original=subprocess.check_output(['git','show',revision+':'+name],cwd=history)
                normalized=public(original.decode()).encode();hashes[name]={'original_sha256':hashlib.sha256(original).hexdigest(),'public_sha256':hashlib.sha256(normalized).hexdigest()}
                info=tarfile.TarInfo(name);info.size=len(normalized);tree.addfile(info,io.BytesIO(normalized))
        snapshots[revision]=dict(manifest_origins=refs,source_archive=str(archive.relative_to(release)),files=hashes)
    dump(out/'source-snapshots.json',snapshots)
    recipes=read(ordinary/'inputs.json')
    for iid,r in recipes.items():
        recipe={k:v for k,v in r.items() if k not in ('input_id','operand_sha256','reconstructed_sha256')};assert digest(recipe)==iid
        if recipe['generator']=='ordinary':
            h=digest(reconstruct(recipe));assert r.get('operand_sha256',h)==h;r['reconstructed_sha256']=h
    dump(ordinary/'inputs.json',recipes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--release',type=Path,required=True);a=p.parse_args();freeze(a.source,a.history,a.release)
