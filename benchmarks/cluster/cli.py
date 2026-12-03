"""Manifest creation, checkpointed execution, validation, export and Slurm submission."""
from __future__ import annotations
import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from .model import atomic,catalog,digest,inputs,manifest,read_jsonl,statistics_for_instances,valid_result,THREAD_VARS,pair_routes,watchdog_budget,reviewed_pilot_cutoff

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(os.environ.get("PE_BENCH_ROOT",ROOT/"work"))

def load_run(run):
    spec=json.loads((run/"provenance/manifest.json").read_text())
    expected=spec.pop("manifest_hash")
    if digest(spec)!=expected:raise ValueError("Manifest hash mismatch")
    spec["manifest_hash"]=expected
    registry=json.loads((run/"provenance/registry.json").read_text())
    if digest(registry)!=spec["registry_hash"]:raise ValueError("Registry hash mismatch")
    return spec,registry

def registry_entry(registry,task):
    lib=task["library"]
    if task["interface"]=="native":return registry.get("native",{}).get(lib)
    if task["interface"]=="pairloop" and lib in {"parts","unweighted","pauliengine_dense","unweighted_dense"}:lib="pauliengine"
    return registry.get("frontends",{}).get(lib)

def create(args):
    registry=json.loads(args.registry.read_text())
    blocks=getattr(args,"blocks",None)
    if blocks is None:
        blocks=manifest(args.profile,args.instances,args.repeats,args.seed,
                        routes=getattr(args,"routes",None),threads=getattr(args,"threads",None))
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    tracked_dirty=subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip()
    if tracked_dirty:raise RuntimeError("Commit benchmark changes before creating a frozen run.")
    if registry.get("benchmark_commit")!=sha:raise ValueError("Registry was built for a different source revision")
    args.run_dir.mkdir(parents=True,exist_ok=False)
    for name in ["raw","logs","summaries","figures","provenance","tasks"]: (args.run_dir/name).mkdir()
    for name,expected in registry.get("provenance_files",{}).items():
        path=args.registry.parent/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f"Setup provenance changed: {name}")
        shutil.copy2(path,args.run_dir/"provenance"/name)
    atomic(args.run_dir/"provenance/registry.json",registry)
    spec=dict(profile=args.profile,instances=args.instances or (2 if args.profile=="pilot" else 10),
              repeats=args.repeats or (2 if args.profile=="pilot" else 10),seed_base=args.seed,
              benchmark_commit=sha,upstream_commit=registry.get("benchmark_upstream"),
              registry_hash=digest(registry),source_root=str(ROOT),created=dt.datetime.now(dt.timezone.utc).isoformat(),blocks=blocks)
    spec.update(getattr(args,"metadata",{}))
    spec["manifest_hash"]=digest(spec)
    atomic(args.run_dir/"provenance/manifest.json",spec)
    # Every expected route remains in the manifest, including setup failures.
    for block in blocks:
        for task in block["tasks"]:
            atomic(args.run_dir/"tasks"/(task["task_id"]+".json"),task)
    print(len(blocks),flush=True)

def run_block(args):
    run=args.run_dir;spec,registry=load_run(run)
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=spec["benchmark_commit"]:raise ValueError("Source revision changed")
    if spec.get("pilot_run"):
        pilot,pilot_registry=load_run(Path(spec["pilot_run"]))
        report=json.loads((Path(spec["pilot_run"])/"validation_report.json").read_text())
        if not report["passed"] or digest(pilot_registry)!=digest(registry):raise ValueError("Matching pilot has not passed")
    block=spec["blocks"][args.index];start=time.monotonic()
    from .model import implementation_fingerprint
    for task in block["tasks"]:
        if task.get("implementation_hash"):
            if task["implementation_hash"]!=implementation_fingerprint(registry,task):raise ValueError("Measured implementation mismatch")
            entry=registry_entry(registry,task) or {}
            artifacts=dict(entry.get("artifacts",{}))
            if entry.get("executable_sha256"):artifacts[entry["command"][0]]=entry["executable_sha256"]
            for name,expected in artifacts.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise ValueError("Measured artifact changed: "+name)
            break
    for task in block["tasks"]:
        dest=run/"raw"/(task["task_id"]+".json")
        if dest.exists():
            prior=json.loads(dest.read_text())
            if not valid_result(prior,task):raise ValueError(f"Corrupt/mismatched checkpoint {dest}")
            if not args.retry_errors or prior["status"] not in {"error","out_of_memory"}:continue
            dest.rename(dest.with_name(dest.name+f".retry-{time.time_ns()}"))
        if time.monotonic()-start>3.7*3600:raise TimeoutError("Checkpointed block needs resubmission before 4h walltime.")
        entry=registry_entry(registry,task)
        if not entry or entry.get("status")!="ready":
            atomic(dest,dict(status="error",times_s=[],task=task,config_hash=task["config_hash"],
                             error="setup unavailable",setup=entry));continue
        # Stop subsequent sizes after the same method/scan/op exceeds the call limit.
        stopped=run/"raw"/f'stop-{digest({k:task[k] for k in ("interface","library","threads","instance","scan","op")})[:24]}.json'
        if stopped.exists() and not task.get("independent_sizes",False):
            atomic(dest,dict(status="predicted_stop",times_s=[],task=task,config_hash=task["config_hash"],
                             reason=json.loads(stopped.read_text())));continue
        journal=run/"raw"/(task["task_id"]+".samples.jsonl")
        out=run/"raw"/(task["task_id"]+".worker.json")
        # Incomplete attempts are archived, never silently appended as fresh repetitions.
        for path in [journal,out]:
            if path.exists():path.rename(path.with_name(path.name+f".retry-{time.time_ns()}"))
        env={**os.environ,**{k:str(task["threads"]) for k in THREAD_VARS},
             "PYTHONPATH":str(ROOT),"OMP_PROC_BIND":"close","OMP_PLACES":"cores","MPLBACKEND":"Agg","PE_WORKER_MEMORY_GIB":os.environ.get("PE_WORKER_MEMORY_GIB","96")}
        env.update(entry.get("env",{}))
        if task["threads"]==1:env["QISKIT_IN_PARALLEL"]="TRUE"
        else:env.pop("QISKIT_IN_PARALLEL",None)
        python=entry.get("python",registry["python"])
        command=[python,"-m","benchmarks.cluster.worker","--task",str(run/"tasks"/(task["task_id"]+".json")),
                 "--registry",str(run/"provenance/registry.json"),"--out",str(out),"--journal",str(journal)]
        log=(run/"logs"/(task["task_id"]+".log")).open("a")
        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
        last_progress=time.monotonic();last_size=0;has_started=False;timed_out=False;phase="startup"
        while child.poll() is None:
            size=journal.stat().st_size if journal.exists() else 0
            if size!=last_size:
                last_size=size;last_progress=time.monotonic();has_started=True
                events=read_jsonl(journal)
                if events:
                    event=events[-1]
                    if event["kind"]=="stage":phase=event["stage"]
                    elif event["kind"] in {"start","sample"}:phase="arithmetic"
            # Only arithmetic uses the per-call limit. Untimed import, counting,
            # canonicalization and reference work have a separate bounded allowance.
            if time.monotonic()-last_progress>watchdog_budget(phase,args.max_call):
                os.killpg(child.pid,signal.SIGKILL);child.wait();timed_out=True;break
            time.sleep(.2)
        log.close()
        samples=[x for x in read_jsonl(journal) if x["kind"]=="sample"]
        if out.exists():record=json.loads(out.read_text())
        else:
            record=dict(status="timeout" if timed_out else ("out_of_memory" if child.returncode==-9 else "error"),
                        times_s=[x["time_s"] for x in samples],task=task,config_hash=task["config_hash"],
                        exit_code=child.returncode,journal=str(journal.relative_to(run)))
            if task["interface"]=="pairloop":record["routes"]=pair_routes(journal,record["status"])
        record["watchdog_seconds"]=args.max_call
        if timed_out:record.update(reason=f"{phase} watchdog",timeout_stage=phase)
        if not valid_result(record,task):
            record.update(status="error",error="result contract failed")
        atomic(dest,record)
        predicted=record["status"]=="complete" and record.get("times_s") and sorted(record["times_s"])[len(record["times_s"])//2]*task.get("growth",0)>args.max_call
        if not task.get("independent_sizes",False) and (record["status"]=="timeout" or predicted) and task["scan"] not in {"string","pairloop","validation"}:
            atomic(stopped,dict(reason="predicted next call exceeds watchdog" if predicted else "previous point exceeded per-call watchdog",task_id=task["task_id"]))
        print(task["library"],task["threads"],task["instance"],task["scan"],task["n_terms"],task["n_qubits"],record["status"],flush=True)

def aggregate(args):
    run=args.run_dir;spec,registry=load_run(run)
    expected=[t for b in spec["blocks"] for t in b["tasks"]]
    records=[];failures=[];missing=[];groups=collections.defaultdict(list);flat=[]
    for task in expected:
        path=run/"raw"/(task["task_id"]+".json")
        if not path.exists():missing.append(task["task_id"]);continue
        try:
            row=json.loads(path.read_text())
            if not valid_result(row,task):raise ValueError("invalid checkpoint or configuration mismatch")
        except Exception as exc:failures.append(dict(task_id=task["task_id"],reason=str(exc)));continue
        records.append(row)
        if row["status"] in {"error","out_of_memory"}:failures.append(dict(task_id=task["task_id"],reason=row.get("error",row["status"])))
        if task["interface"]=="pairloop":
            series=[(r["route"],r["op"],r["times_s"],r.get("status",row["status"])) for r in row.get("routes",[])]
        else:series=[(task["library"],task["op"],row.get("times_s",[]),row["status"])]
        for route,op,times,route_status in series:
            key=(task["interface"],route,task["threads"],task["scan"],op,task["n_terms"],task["n_qubits"],task["weight"])
            groups[key].append((task["instance"],times,route_status))
            for repetition,t in enumerate(times):
                flat.append(dict(interface=key[0],library=route,threads=key[2],scan=key[3],op=op,n_terms=key[5],
                                 n_qubits=key[6],weight=key[7],instance=task["instance"],repetition=repetition,seed_base=task["seed_base"],batch_size=row.get("batch_size",1),
                                 time_s=t,status=route_status,task_id=task["task_id"],
                                 implementation_hash=task.get("implementation_hash"),
                                 source_run=spec.get("selection",{}).get(task["task_id"],{}).get("source_run",str(run))))
    summaries=[]
    for key,values in groups.items():
        complete=len(values)==spec["instances"] and all(len(ts)==spec["repeats"] and status=="complete" for _,ts,status in values)
        summaries.append(dict(zip(["interface","library","threads","scan","op","n_terms","n_qubits","weight"],key),
                              status="complete" if complete else "incomplete",
                              **statistics_for_instances([ts for _,ts,_ in values if ts])))
    for name,rows in [("timings",flat),("summary",summaries)]:
        if rows:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            target=run/"summaries"/(name+".csv");tmp=target.with_suffix(".tmp");tmp.write_text(buf.getvalue());tmp.replace(target)
    atomic(run/"summaries/summary.json",summaries)
    atomic(run/"summaries/status.json",dict(counts=dict(collections.Counter(r["status"] for r in records)),
                                            missing=missing,failures=failures))
    # Legacy plotters consume flattened raw samples; hierarchical summaries are separate.
    from benchmarks.related import python_frontends as pf
    for interface in ["frontend","native"]:
        measurements={};libraries={}
        for row in records:
            task=row["task"]
            if task["interface"]!=interface:continue
            lib=task["library"];meta=libraries.setdefault(lib,dict(name=task["name"],threads=[],errors=[],stopped=[],version=None))
            if task["threads"] not in meta["threads"]:meta["threads"].append(task["threads"])
            point_complete=next((s["status"]=="complete" for s in summaries if all(s[k]==task[k] for k in ["interface","library","threads","scan","op","n_terms","n_qubits","weight"])),False)
            if not point_complete:continue
            k=tuple(task[x] for x in ["scan","op","n_terms","n_qubits"])
            if task["scan"]=="validation":continue
            m=measurements.setdefault(k,{x:task[x] for x in ["scan","op","n_terms","n_qubits","weight"]})
            m.setdefault(f'{lib}_t{task["threads"]}_times_s',[]).extend(row["times_s"])
            m[f'{lib}_t{task["threads"]}_result_terms']=row.get("result_terms")
            meta["version"]=row.get("version",row.get("build",{}).get("version"))
        payload=dict(schema_version=2,benchmark="python_frontends" if interface=="frontend" else "native_backends",
                     timestamp=spec["created"],config=dict(threads=sorted({t["threads"] for t in expected if t["interface"]==interface}),instances=spec["instances"],repeats=spec["repeats"],
                     scans=spec.get("scan_definitions",[dict(name=s[0],title=s[1],axis=s[2],values=s[3],fixed=s[4],weight=s[5]) for s in pf.SCANS])),
                     hardware=registry.get("hardware",{}),libraries=libraries,measurements=list(measurements.values()),
                    provenance=spec["benchmark_commit"],builds=registry.get("native" if interface=="native" else "frontends",{}),
                    sources=registry.get("sources",{}),selection=spec.get("composition"),verification={})
        atomic(run/"summaries"/(interface+".json"),payload)
    checked=[r for r in records if r.get("validation",{}).get("checked")]
    # Each ordinary available route/thread must have independent checks; pair-loop
    # semantics are validated through its adapter tests, not timed by the harness.
    ordinary={(t["interface"],t["library"],t["threads"],t["op"]) for t in expected if t["interface"]!="pairloop"}
    verified={(r["task"]["interface"],r["task"]["library"],r["task"]["threads"],r["task"]["op"]) for r in checked if r["validation"]["passed"]}
    # Pilot arithmetic cutoffs require an explicit, hash-bound review. Mandatory
    # fixtures, reference checks, startup and PauliEngine stress cases must pass.
    reviewed=[r["task"]["task_id"] for r in records if reviewed_pilot_cutoff(r,spec)]
    pilot_stops=[r["task"]["task_id"] for r in records if spec["profile"]=="pilot" and r["status"] in {"timeout","predicted_stop"} and r["task"]["task_id"] not in reviewed]
    validation=dict(passed=not missing and not failures and not pilot_stops and ordinary<=verified,
                    profile=spec["profile"],expected_tasks=len(expected),recorded_tasks=len(records),
                    missing_tasks=missing,failures=failures,unverified_routes=sorted(ordinary-verified),
                    pilot_stops=pilot_stops,reviewed_capacity_cutoffs=reviewed,checked_records=len(checked),manifest_hash=spec["manifest_hash"],benchmark_commit=spec["benchmark_commit"],
                    accepted_stops=dict(collections.Counter(r["status"] for r in records if r["status"] in {"timeout","predicted_stop","unsupported"})))
    atomic(run/"validation_report.json",validation)
    print(json.dumps(validation,indent=2))
    if args.plot:
        from benchmarks.related.plot_frontends import plot
        for interface in ["frontend","native"]:
            try:plot(run/"summaries"/(interface+".json"))
            except Exception as exc:print(f"Plot failed ({interface}): {exc}",file=sys.stderr)
    return validation
