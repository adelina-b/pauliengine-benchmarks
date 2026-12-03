"""One isolated timing task. Parent watchdogs retain the flushed sample journal."""
from __future__ import annotations
import argparse
import gc
import importlib.metadata
import json
import os
import platform
import resource
import time
from pathlib import Path
from types import SimpleNamespace
from .model import atomic, inputs, reference, deviation, read_jsonl, pair_routes, digest

def emit(path,row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()

def stage(journal,name):
    emit(journal,dict(kind="stage",stage=name))

def measured(fn,repeats,journal,batch=1,retain_result=False):
    emit(journal,dict(kind="start"))
    fn()  # untimed warm-up (also bounded by the parent watchdog)
    gc.collect();gc.disable()
    try:
        samples=[]
        for i in range(repeats):
            start=time.perf_counter()
            if retain_result:
                result=fn();elapsed=(time.perf_counter()-start)/batch;del result
            else:
                fn();elapsed=(time.perf_counter()-start)/batch
            samples.append(elapsed)
            emit(journal,dict(kind="sample",time_s=elapsed,batch_size=batch,repetition=i))
        return samples
    finally:gc.enable()

def run_frontend(task,registry,out,journal):
    if task.get("ratio_extension"):
        from .ratio_extension import run_task
        return run_task(task,registry,out,journal)
    stage(journal,"startup")
    from benchmarks.related import python_frontends as pf
    entry=registry["frontends"][task["library"]]
    args=SimpleNamespace(paulib_path=entry.get("python_path"),dll_dir=None)
    adapter=pf.LIBRARIES[task["library"]][1](args)
    if adapter.max_qubits and task["n_qubits"]>adapter.max_qubits:
        return dict(status="unsupported",times_s=[],reason=f"max_qubits={adapter.max_qubits}")
    stage(journal,"construction")
    a,b=inputs(task)
    if task.get("input_sha256") and digest((a,b))!=task["input_sha256"]:raise ValueError("Input fingerprint mismatch")
    reference_fn=reference
    if task.get("sparse_validation"):
        from .sparse_refresh import reference as reference_fn
    result_type=None
    if task["op"]=="string":
        lhs,rhs=adapter.string(a[0][0]),adapter.string(b[0][0])
        call=lambda:adapter.string_product(lhs,rhs)
        term_reader=adapter.string_terms
        expected=reference_fn(a,b,"product")
        batch=1
        emit(journal,dict(kind="start"))
        while True:
            start=time.perf_counter()
            for _ in range(batch):call()
            if time.perf_counter()-start>=.001 or batch>=1_048_576:break
            batch*=4
        def loop():
            for _ in range(batch):call()
        samples=measured(loop,task["repeats"],journal,batch)
        result_terms=1
    else:
        lhs,rhs=adapter.build(a),adapter.build(b)
        call=lambda:(adapter.product(lhs,rhs) if task["op"]=="product" else adapter.commutator(lhs,rhs))
        term_reader=adapter.terms;batch=1
        samples=measured(call,task["repeats"],journal)
        stage(journal,"arithmetic")
        r=call()
        stage(journal,"result_count")
        result_terms=int(adapter.count(r));result_type=type(r).__name__;del r
        stage(journal,"reference")
        expected=reference_fn(a,b,task["op"]) if task["n_terms"]<=task.get("verify_max_terms",100) else None
    validation={"checked":False,"passed":None}
    if expected is not None:
        stage(journal,"arithmetic")
        result=call()
        stage(journal,"validation")
        actual=pf.serial_terms(term_reader(result));del result
        worst=deviation(actual,expected)
        validation=dict(checked=True,passed=worst<=1e-10,max_deviation=worst,reference="independent Pauli multiplication table")
        if not validation["passed"]:raise ValueError(f"independent reference mismatch: {worst}")
    if expected is None and task.get('validation_probes'):
        from .lowweight_completion import projected_reference
        import pauliengine as pe
        stage(journal,"reference");expected=projected_reference(a,b,task['validation_probes'],task['op'])
        result=call();actual={}
        for word in task['validation_probes']:
            label=','.join(str(i)+p for i,p in enumerate(word) if p!='I')
            c=complex(result.contains(pe.PauliString(1.,word)));actual[label]=[c.real,c.imag]
        del result
        worst=deviation(actual,expected)
        validation=dict(checked=True,passed=worst<=1e-10,max_deviation=worst,reference='independent Pauli-table coefficient hash joins',scope='selected_coefficients',n_probes=len(expected))
        if not validation['passed']:raise ValueError(f'Coefficient probe mismatch: {worst}')
    expected_type=None
    if task.get('sparse_result_policy')=='adaptive-mean':
        from .sparse_refresh import expected_result_type
        expected_type=expected_result_type(task,expected)
        if result_type!=expected_type:raise ValueError(f'Representation dispatch mismatch: {result_type} != {expected_type}')
    distribution=pf.LIBRARIES[task["library"]][2]
    representation={}
    if task.get("sparse_validation"):
        import pauliengine as pe
        representation=dict(operand_types=[type(lhs).__name__,type(rhs).__name__],result_type=result_type,
                            sparse_threshold=pe.get_sparse_threshold(),input_sha256=digest((a,b)))
        if expected_type is not None:representation["expected_result_type"]=expected_type
        validation["reference"]="independent sitewise sparse AB-BA reference; cross-checked against dense Pauli table"
    return dict(status="complete",times_s=samples,batch_size=batch,result_terms=result_terms,**representation,
                validation=validation,string_type=adapter.string_type,notes=adapter.notes,
                version=importlib.metadata.version(distribution) if distribution else entry.get("version"))

def run_native(task,registry,out,journal):
    import subprocess
    entry=registry["native"][task["library"]]
    limit=entry.get("max_qubits")
    if limit and task["n_qubits"]>limit:
        return dict(status="unsupported",times_s=[],reason=f"max_qubits={limit}")
    work=out.parent/(out.stem+"-input");work.mkdir(exist_ok=True)
    a,b=inputs(task)
    data=work/"operands.txt"
    data.write_text("\n".join([f"{len(a)} {len(b)}",*[f"{s} {c!r}" for s,c in a],*[f"{s} {c!r}" for s,c in b]])+"\n")
    manifest=work/"manifest.txt"
    manifest.write_text(f'{task["scan"]} {task["n_terms"]} {task["n_qubits"]} {task["weight"] if task["weight"] is not None else -1} 0 {data}\n')
    raw=work/"native.jsonl"
    env={**os.environ,"PE_BENCH_REPEATS":str(task["repeats"]),"PE_BENCH_OP":task["op"],
         "PE_BENCH_SAMPLE_JOURNAL":str(journal),"PE_BENCH_VERIFY":"1",
         "PE_BENCH_VERIFY_MAX_TERMS":str(task.get("verify_max_terms",100)),**entry.get("env",{})}
    if task.get('validation_probes'):
        probes=work/'probes.txt';probes.write_text('\n'.join(task['validation_probes'])+'\n');env['PE_BENCH_PROBES_FILE']=str(probes)
    stage(journal,"startup")
    completed=subprocess.run([*entry["command"],str(manifest),str(raw),"1e9","60"],env=env)
    records=read_jsonl(raw)
    errors=[x for x in records if x["kind"]=="error"]
    if errors and task['library']=='binsim' and task['scan'].startswith('qubits_local'):
        known=all('UndefVarError' in x.get('message','') and 'BinaryQubit' in x.get('message','') for x in errors)
        if known and not reference(a,b,task['op']):
            return dict(status='unsupported',times_s=[],reason='Pinned BinSim zero-result constructor references undefined BinaryQubit',
                        zero_reference_verified=True,native_errors=errors,build=entry)
    if completed.returncode or errors:raise RuntimeError(f"native exit={completed.returncode}: {errors}")
    timing=next((x for x in records if x["kind"]=="time" and x["op"]==task["op"]),None)
    if timing is None:return dict(status="unsupported",times_s=[],reason="backend did not emit this operation/size")
    checks=[x for x in records if x["kind"]=="verify" and x["op"]==task["op"]]
    validation=dict(checked=False,passed=None)
    if checks:
        stage(journal,"validation")
        reference_fn=reference
        if task.get('sparse_validation'):
            from .sparse_refresh import reference as reference_fn
        expected=reference_fn(a,b,"product" if task["op"]=="string" else task["op"])
        worst=deviation(checks[-1]["terms"],expected)
        validation=dict(checked=True,passed=worst<=1e-10,max_deviation=worst,reference="independent Pauli multiplication table")
        if worst>1e-10:raise ValueError(f"native independent reference mismatch: {worst}")
    representation={}
    if task.get('sparse_result_policy')=='adaptive-mean':
        from .lowweight_completion import projected_reference
        from .sparse_refresh import expected_result_type
        evidence=next(r for r in records if r['kind']=='adaptive_evidence')
        if not checks:
            expected=projected_reference(a,b,task['validation_probes'],task['op']);worst=deviation(evidence['probe_terms'],expected)
            validation=dict(checked=True,passed=worst<=1e-10,max_deviation=worst,reference='independent Pauli-table coefficient hash joins',scope='selected_coefficients',n_probes=len(expected))
            if not validation['passed']:raise ValueError(f'Native coefficient probe mismatch: {worst}')
        predicted=expected_result_type(task,expected)
        if predicted!=evidence['result_type']:raise ValueError('Native adaptive result dispatch mismatch')
        representation=dict(operand_types=evidence['operand_types'],result_type=evidence['result_type'],expected_result_type=predicted,
            sparse_threshold=dict(min_qubits=256.,max_density=1/256),input_sha256=digest((a,b)))
    samples=read_jsonl(journal)
    batches=[x.get("batch_size",1) for x in samples if x["kind"]=="sample"]
    return dict(status="complete",times_s=timing["times_s"],result_terms=timing["result_terms"],
                batch_size=batches[-1] if batches else 1,validation=validation,**representation,
                meta=[x for x in records if x["kind"]=="meta"],build=entry,
                thread_observations=[x for x in records if x["kind"]=="thread_observation"])

def run_pairloop(task,registry,out,journal):
    from benchmarks.related import paulistring_comparison as pc
    strings=pc.random_strings(task["seed_base"]*1000+task["instance"],task["n_qubits"],task["n_terms"])
    routes=[]
    def save_route(route):
        route["status"]="complete"
        routes.append(route)
        emit(journal,dict(kind="route",**route))
    if task["library"]=="parts":
        parts,extras,as_dict=pc.build_parts()
        import pauliengine as pe
        for name,fn in parts.items():
            emit(journal,dict(kind="route_start",route=name,op="build_parts"))
            samples=measured(lambda:fn(strings),task["repeats"],journal,retain_result=True)
            save_route(dict(route=name,op="build_parts",times_s=samples))
        words=[pe.PauliString(s) for s in strings]
        weighted=[pe.PauliString(1.,as_dict(s)) for s in strings]
        for name,(kind,fn) in extras.items():
            emit(journal,dict(kind="route_start",route=name,op="extra"))
            samples=measured(lambda:fn(words if kind=="unweighted" else weighted),task["repeats"],journal)
            save_route(dict(route=name,op="extra",times_s=samples))
    else:
        build,commutes,multiply=pc.ADAPTERS[task["library"]][0]()
        for name,operation in [("build",None),("commutes_with",commutes),("multiply",multiply)]:
            emit(journal,dict(kind="route_start",route=task["library"],op=name))
            if name=="build":samples=measured(lambda:build(strings),task["repeats"],journal,retain_result=True)
            else:
                operands=build(strings)
                samples=measured(lambda:operation(operands),task["repeats"],journal)
            semantics = ("commutator proxy" if task["library"] in {"pauliengine","unweighted","pauliengine_dense","unweighted_dense"} else "Boolean commutation") if name=="commutes_with" else ("phase discarded" if task["library"] in {"pauliengine","unweighted","pauliengine_dense","unweighted_dense","paulie"} else "phase retained") if name=="multiply" else "construction"
            save_route(dict(route=task["library"],op=name,times_s=samples,semantics=semantics))
    return dict(status="complete",times_s=[],routes=routes,
                protocol_note="PauliArray uses operator product; commutation proxies and phase-free legacy routes are retained as labelled workloads")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",type=Path,required=True);p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--journal",type=Path,required=True)
    args=p.parse_args();task=json.loads(args.task.read_text());registry=json.loads(args.registry.read_text())
    allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else []
    topology={}
    pinned=[]
    if allowed:
        if len(allowed)<task["threads"]:raise ValueError("Allocation has fewer CPUs than requested threads")
        os.sched_setaffinity(0,allowed[:task["threads"]])
        pinned=sorted(os.sched_getaffinity(0))
        for cpu in pinned:
            p=Path(f"/sys/devices/system/cpu/cpu{cpu}")
            topology[str(cpu)]={name:(p/"topology"/name).read_text().strip() for name in ["physical_package_id","core_id"]}
            topology[str(cpu)]["numa_nodes"]=[x.name for x in p.glob("node[0-9]*")]
        if len({(v["physical_package_id"],v["core_id"]) for v in topology.values()})!=task["threads"]:
            raise ValueError("Affinity contains repeated physical cores")
    if os.environ.get("PE_WORKER_MEMORY_GIB") and platform.system()=="Linux":
        limit=int(os.environ["PE_WORKER_MEMORY_GIB"])*1024**3
        _,hard=resource.getrlimit(resource.RLIMIT_AS)
        if hard!=resource.RLIM_INFINITY:limit=min(limit,hard)
        resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    try:
        row={"frontend":run_frontend,"native":run_native,"pairloop":run_pairloop}[task["interface"]](task,registry,args.out,args.journal)
    except MemoryError:
        row=dict(status="out_of_memory",times_s=[],error="MemoryError")
    except Exception as exc:
        row=dict(status="error",times_s=[],error=repr(exc))
    row.update(config_hash=task["config_hash"],task=task,host=platform.node(),
               affinity=pinned,cpu_topology=topology,main_thread_affinity_at_finish=sorted(os.sched_getaffinity(0)) if allowed else [],python=platform.python_version(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"),slurm_array_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
               thread_environment={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","RAYON_NUM_THREADS","JULIA_NUM_THREADS","OPENBLAS_NUM_THREADS")},
               os_threads_at_finish=len(list(Path('/proc/self/task').iterdir())) if Path('/proc/self/task').exists() else None,
               peak_rss_kib=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
    if row["status"]!="complete":
        entries=read_jsonl(args.journal)
        if task["interface"]=="pairloop":row["routes"]=pair_routes(args.journal,row["status"])
        else:row["times_s"]=[r["time_s"] for r in entries if r["kind"]=="sample"]
    atomic(args.out,row)

if __name__=="__main__":main()
