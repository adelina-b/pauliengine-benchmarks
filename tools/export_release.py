"""Normalize an imported ordinary campaign into the portable release schema.

Run with --source pointing at the directory containing the imported campaigns.
Internal source archives remain immutable. The released input descriptions plus
the archived deterministic Python generator reconstruct the operands exactly.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from benchmarks.cluster.model import digest, inputs
from benchmarks.related.paulistring_comparison import random_strings

FINAL = '20261130-licca-lowweight-commutators-production'
EXTENSION = '20261130-licca-ratio-extension-v2-production'
KEY = ('interface','library','threads','scan','op','n_terms','n_qubits','weight')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def public(value):
    """Keep build identities and scientific fields, remove machine-local paths."""
    if isinstance(value, dict):
        return {public(k): public(v) for k,v in value.items() if k not in {
            'host','hostname','slurm_job_id','slurm_array_id','job_id','job_ids',
            'source_root','account','username','user','home','cwd'}}
    if isinstance(value, list):
        return [public(v) for v in value]
    if isinstance(value, str):
        # Remove site-specific scheduler account defaults from archived launchers.
        value = re.sub(r'--account=[A-Za-z0-9._-]+', '--account=<account>', value)
        # Derive account aliases only from paths or historical USER defaults.
        accounts=set(re.findall(r'/(?:hpc/)?gpfs\d+/(?:scratch|home)/u/([^/\s]+)',value))
        accounts.update(re.findall(r"os\.environ\.get\(['\"]USER['\"],\s*['\"]([^'\"]+)['\"]\)",value))
        value = re.sub(r'/(?:hpc/)?gpfs\d+/(?:scratch|home)/u/[^/]+/pauliengine-benchmarks-runs/', '', value)
        value = re.sub(r'/(?:hpc/)?gpfs\d+/(?:scratch|home)/u/[^/]+/', '<cluster-work>/', value)
        value = re.sub(r'/Users/[^\n"\']*?(?=/(?:pauliengine_benchmarks(?:-licca|-plots)?)(?:/|$))', '<local-work>', value)
        value = re.sub(r'/Users/[^\s"\']+', '<local-path>', value)
        value = re.sub(r'/private/(?:tmp|var)/[^\s"\']+', '<temporary-path>', value)
        value = re.sub(r'\blicca\d{3}\b', '<compute-node>', value)
        for account in accounts:
            if re.fullmatch(r'[A-Za-z0-9._-]+',account):value=value.replace(account,'<account>')
        return value
    return value


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def gztext(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return io.TextIOWrapper(gzip.GzipFile(filename='', mode='wb', fileobj=path.open('wb'), mtime=0), encoding='utf8', newline='')


def input_descriptor(t):
    p = {k:t[k] for k in ('n_terms','n_qubits','weight','instance','seed_base')}
    if t['interface']=='pairloop':
        p['generator']='pairloop'; p['attempt']=t['seed_base']*1000+t['instance']
    else:
        p.update(generator='ordinary', input_scan=t.get('input_scan',t['scan']),
                 op='string' if t['op']=='string' else 'product')
    if 'explicit_operands' in t: p['explicit_operands']=t['explicit_operands']
    return p


def reconstruct(p):
    if p['generator']=='pairloop':
        return random_strings(p['attempt'],p['n_qubits'],p['n_terms'])
    return inputs(dict(p, scan=p['input_scan']))


def records(source, selected):
    raw=source/'raw'
    if raw.exists():
        for tid in selected:
            yield tid,(raw/(tid+'.json')).read_bytes()
    else:
        archive=source/'archive'/(source.name+'.tar.gz')
        with tarfile.open(archive,'r|gz') as tree:
            for m in tree:
                path=Path(m.name)
                if m.isfile() and path.parent.name=='raw' and path.suffix=='.json' and path.stem in selected:
                    yield path.stem,tree.extractfile(m).read()


def export(source, release):
    base=source/FINAL; combined=base/'combined/summaries'; out=release/'data/ordinary'; prov=release/'provenance'
    selection=json.loads((base/'combined/selection.json').read_text())['records']
    assert len(selection)==46180
    descriptors={}; task_index={}; build_catalog={}; source_registries={}; all_records=[]
    grouped=collections.defaultdict(dict)
    for tid,entry in selection.items(): grouped[Path(entry['source_run']).name][tid]=entry
    # Explicit selection binds even repeated task IDs to their new record hash.
    for campaign,selected in sorted(grouped.items()):
        print('Reading', campaign,len(selected),flush=True)
        seen=set()
        src=source/campaign
        for tid,raw in records(src,selected):
            assert tid not in seen; seen.add(tid)
            entry=selected[tid]; assert sha(raw)==entry['source_record_sha256'],tid
            row=json.loads(raw); t=row['task']; p=input_descriptor(t); iid=digest(p)
            if iid not in descriptors:
                # The recipe is an exact deterministic description. For measured
                # sparse input fingerprints also retain the recorded content hash.
                descriptors[iid]=dict(p,input_id=iid)
            if row.get('input_sha256'):
                old=descriptors[iid].setdefault('operand_sha256',row['input_sha256']);assert old==row['input_sha256']
            rec=dict(task=public(t),input_id=iid,record_id=tid,source_campaign=campaign,
                     source_record_sha256=entry['source_record_sha256'],implementation_hash=entry['implementation_hash'])
            for k in ('status','reason','error','validation','batch_size','result_terms','affinity','cpu_topology','main_thread_affinity_at_finish','thread_environment','os_threads_at_finish','peak_rss_kib','watchdog_seconds','timeout_stage','operand_types','result_type','expected_result_type','sparse_threshold','version','string_type','notes','thread_observations','meta'):
                if k in row: rec[k]=public(row[k])
            if 'routes' in row:rec['routes']=[public({k:v for k,v in x.items() if k!='times_s'}) for x in row['routes']]
            all_records.append(rec);task_index[tid]=rec
        assert seen==set(selected),(campaign,len(seen),len(selected))
    # Source descriptors are keyed by the original implementation fingerprints.
    for interface in ('frontend','native'):
        payload=json.loads((combined/(interface+'.json')).read_text())
        builds=payload['build_variants']; build_catalog.update(public(builds))
        dump(out/(interface+'.json'),public({k:payload[k] for k in ('libraries','hardware','config','sources','build_variants')}))
    # Pair-loop build fingerprints use the corresponding frontend package.
    byimpl={rec['implementation_hash']:rec for rec in all_records}
    for campaign in grouped:
        p=source/campaign/'provenance'
        for path in p.glob('*registry.json'):
            reg=json.loads(path.read_text());name=campaign+'/'+path.name
            source_registries[name]=public(reg)
            from benchmarks.cluster.model import implementation_fingerprint
            for tid,rec in list(byimpl.items()):
                if tid not in build_catalog and implementation_fingerprint(reg,rec['task'])==tid:
                    t=rec['task']; lib=t['library'];lib='pauliengine' if lib in ('parts','unweighted','pauliengine_dense','unweighted_dense') else lib
                    sec='native' if t['interface']=='native' else 'frontends'; build_catalog[tid]=public(dict(entry=reg.get(sec,{}).get(lib),source=reg.get('sources',{}).get(lib),environment=reg.get('environment',{})))
    assert set(byimpl)<=set(build_catalog),set(byimpl)-set(build_catalog)
    dump(prov/'builds.json',build_catalog);dump(prov/'registries.json',source_registries)
    for campaign in grouped:
        p=source/campaign/'provenance'
        for file in p.iterdir():
            if file.is_file() and ('freeze.txt' in file.name or 'conda-explicit.txt' in file.name or file.name.endswith(('Cargo.lock','Manifest.toml','environment.yml','build.json','native-build.json'))):
                target=release.parent.parent/'environments'/'ordinary'/'recorded'/campaign/file.name
                target.parent.mkdir(parents=True,exist_ok=True);target.write_text(public(file.read_text()))
    # Distribute source record statuses and one timing table, avoiding duplicate raw samples.
    with gztext(out/'records.jsonl.gz') as f:
        for rec in sorted(all_records,key=lambda r:r['record_id']):f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
    dump(out/'inputs.json',descriptors)
    summaries=json.loads((combined/'summary.json').read_text());dump(out/'summary.json',public(summaries))
    with (combined/'timings.csv').open() as src,gztext(out/'timings.csv.gz') as dst:
        reader=csv.DictReader(src);fields=reader.fieldnames+['input_id','source_campaign','source_record_sha256'];writer=csv.DictWriter(dst,fieldnames=fields);writer.writeheader();n=0
        for r in reader:
            rec=task_index[r['task_id']];r.update(input_id=rec['input_id'],source_campaign=rec['source_campaign'],source_record_sha256=rec['source_record_sha256'],implementation_hash=rec['implementation_hash']);writer.writerow(public(r));n+=1
    assert n==414460
    dump(prov/'selection.json',dict(records=len(all_records),timings=n,points=len(summaries),complete_points=sum(r['status']=='complete' for r in summaries),campaigns={k:len(v) for k,v in grouped.items()},source_summary_sha256=sha((combined/'summary.json').read_bytes()),source_timing_sha256=sha((combined/'timings.csv').read_bytes()),source_selection_sha256=sha((base/'combined/selection.json').read_bytes()),source_import=public(json.loads((base/'LOCAL-IMPORT.json').read_text()))))
    # Additional operation-ratio sweep is independent of the comparator grids.
    ex=source/EXTENSION;receipt=json.loads((ex/'LOCAL-IMPORT-VERIFIED.json').read_text());assert receipt['passed']
    ext=release/'data/ordinary/extended-qubits';ext.mkdir(parents=True,exist_ok=True);ext_inputs={};ext_records={}
    spec=json.loads((ex/'provenance/manifest.json').read_text())
    for b in spec['blocks']:
        for t in b['tasks']:
            tid=t['task_id'];raw=(ex/'raw'/(tid+'.json')).read_bytes();r=json.loads(raw);p=input_descriptor(t);iid=digest(p);ext_inputs[iid]=dict(p,input_id=iid,operand_sha256=r['input_sha256']);ext_records[tid]=dict(input_id=iid,task=public(t),status=r['status'],source_campaign=EXTENSION,source_record_sha256=sha(raw),validation=r['validation'],operand_types=r['operand_types'],result_type=r['result_type'],implementation_hash=t['implementation_hash'])
    dump(ext/'inputs.json',ext_inputs);dump(ext/'records.json',ext_records);dump(ext/'summary.json',json.loads((ex/'summaries/summary.json').read_text()));dump(ext/'import-report.json',public(receipt))
    with (ex/'summaries/timings.csv').open() as src,gztext(ext/'timings.csv.gz') as dst:
        reader=csv.DictReader(src);writer=csv.DictWriter(dst,fieldnames=reader.fieldnames+['input_id','source_record_sha256']);writer.writeheader()
        for r in reader:writer.writerow(public(dict(r,input_id=ext_records[r['task_id']]['input_id'],source_record_sha256=ext_records[r['task_id']]['source_record_sha256'])))
    print('Exported',n,'ordinary timings,',len(descriptors),'distinct input recipes and 2400 extended timings',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--release',type=Path,required=True);a=p.parse_args();export(a.source,a.release)
