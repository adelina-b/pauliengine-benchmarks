"""Dependency-free manifests, independent algebra reference, and result contracts."""
from __future__ import annotations
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from benchmarks.related import python_frontends as pf
from benchmarks.related.native_build import BACKENDS
from benchmarks.related import paulistring_comparison as pc

PROTOCOL = "licca-ordinary-v1"
THREAD_VARS = (*pf.THREAD_VARS, "JULIA_NUM_THREADS")
PAIR_OPS = ("build", "commutes_with", "multiply")

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def read_jsonl(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: break  # interrupted final append is not a record
    return rows

def catalog():
    rows = []
    for lib, info in pf.LIBRARIES.items():
        if lib != "pauliengine_gxx":
            rows.append(dict(interface="frontend", library=lib, name=info[0], threaded=info[4]))
    for lib, b in BACKENDS.items():
        if lib != "pauliengine_msvc":
            rows.append(dict(interface="native", library=lib, name=b.name, threaded=b.threaded))
    for lib, info in pc.ADAPTERS.items():
        rows.append(dict(interface="pairloop", library=lib, name=info[3], threaded=False))
    rows.append(dict(interface="pairloop", library="parts", name="PauliEngine construction parts", threaded=False))
    return rows

def points(profile, interface):
    if interface == "pairloop":
        qs = [10, 100] if profile == "pilot" else pc.QUBITS
        return [dict(scan="pairloop", op="all", n_terms=50 if profile=="pilot" else pc.LENGTH,
                     n_qubits=q, weight=None) for q in qs]
    if profile == "pilot":
        # Dense/sparse sums, identity/cancellation, and every packed-word transition.
        sums = [dict(scan="validation", op=op, n_terms=3, n_qubits=2, weight=None)
                for op in pf.OPERATIONS]
        sums += [dict(scan="terms_dense", op=op, n_terms=10, n_qubits=8, weight=None)
                 for op in pf.OPERATIONS]
        sums += [dict(scan="terms_local", op=op, n_terms=10, n_qubits=64, weight=4)
                 for op in pf.OPERATIONS]
        sums += [dict(scan="packed_sums", op=op, n_terms=3, n_qubits=q, weight=None)
                 for q in [128,129,256,257,512,513] for op in pf.OPERATIONS]
        sums += [dict(scan="threading", op=op, n_terms=100, n_qubits=512, weight=None) for op in pf.OPERATIONS]
        qs = [8, 64, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024]
    else:
        sums = []
        for scan, _, axis, values, fixed, weight, growth in pf.SCANS:
            for value in values:
                n, q = (value, fixed) if axis == "n_terms" else (fixed, value)
                sums += [dict(scan=scan, op=op, n_terms=n, n_qubits=q, weight=weight, growth=growth)
                         for op in pf.OPERATIONS]
        qs = pf.STRING_QUBITS
    return sums + [dict(scan="string", op="string", n_terms=1, n_qubits=q, weight=None) for q in qs]

PE_LIBRARIES = {"pauliengine", "unweighted", "pauliengine_dense", "unweighted_dense", "parts"}

def route_key(task):
    return task["interface"]+":"+task["library"]

def package_for(task):
    return "pauliengine" if task["library"] in PE_LIBRARIES else task["library"]

def implementation_fingerprint(registry, task):
    package=package_for(task)
    section="native" if task["interface"]=="native" else "frontends"
    return digest(dict(entry=registry.get(section,{}).get(package),
                       source=registry.get("sources",{}).get(package),
                       environment=registry.get("environment",{})))

def identify(task, registry=None):
    task={k:v for k,v in task.items() if k not in {"task_id","config_hash"}}
    if registry is not None:task["implementation_hash"]=implementation_fingerprint(registry,task)
    task["task_id"]=digest(task)[:24]
    task["config_hash"]=digest(task)
    return task

def manifest(profile, instances=None, repeats=None, seed=0, routes=None, threads=None, registry=None):
    instances = instances if instances is not None else (2 if profile=="pilot" else 10)
    repeats = repeats if repeats is not None else (2 if profile=="pilot" else 10)
    if instances < 1 or repeats < 1: raise ValueError("instances and repeats must be positive")
    selected=set(routes) if routes is not None else None
    if selected is not None and selected-{route_key(r) for r in catalog()}:raise ValueError("Unknown route")
    thread_counts=[1,16] if threads is None else list(dict.fromkeys(threads))
    if not thread_counts or any(t<1 for t in thread_counts):raise ValueError("Positive thread counts required")
    result = []
    for route in catalog():
        if selected is not None and route_key(route) not in selected:continue
        for threads in (thread_counts if route["threaded"] else ([1] if 1 in thread_counts else [])):
            for instance in range(instances):
                tasks = []
                for p in points(profile, route["interface"]):
                    task = dict(**route, **p, threads=threads, instance=instance, repeats=repeats,
                                instances=instances, seed_base=seed, profile=profile, protocol=PROTOCOL)
                    # Keep legacy IDs unchanged when no implementation binding is requested.
                    if registry is not None:task["implementation_hash"]=implementation_fingerprint(registry,task)
                    task["task_id"] = digest(task)[:24]
                    task["config_hash"] = digest(task)
                    tasks.append(task)
                result.append(dict(route=route, threads=threads, instance=instance, tasks=tasks))
    return result

def inputs(task):
    if "explicit_operands" in task:
        operands=task["explicit_operands"]
        if len(operands)!=2 or any(len(word)!=task["n_qubits"] or set(word)-set("IXYZ")
                                  for terms in operands for word,_ in terms):
            raise ValueError("Invalid explicit Pauli operands")
        return tuple([(word,float(coeff)) for word,coeff in terms] for terms in operands)
    if task["scan"] == "validation":
        return ([("II",1.),("XI",1.),("YX",-.5)], [("II",-1.),("XI",1.),("ZY",.75)])
    seed = f'{task["seed_base"]}:instance-{task["instance"]}'
    input_scan = task.get("input_scan", task["scan"])
    result = tuple(pf.random_terms(task["n_terms"], task["n_qubits"], task["weight"],
                 f'{input_scan}-{task["n_terms"]}-{task["n_qubits"]}-{tag}-{seed}') for tag in "ab")
    if task["op"] == "string": return tuple([(terms[0][0], 1.)] for terms in result)
    return result

_MUL = {
    ("X","Y"):(1j,"Z"),("Y","Z"):(1j,"X"),("Z","X"):(1j,"Y"),
    ("Y","X"):(-1j,"Z"),("Z","Y"):(-1j,"X"),("X","Z"):(-1j,"Y"),
}
def product_word(a,b):
    if len(a)!=len(b): raise ValueError("Pauli words must have equal lengths")
    coeff=1+0j; out=[]
    for u,v in zip(a,b):
        if u=="I":out.append(v)
        elif v=="I":out.append(u)
        elif u==v:out.append("I")
        else:
            c,p=_MUL[u,v]; coeff*=c; out.append(p)
    return coeff,"".join(out)

def reference(a,b,op):
    out={}
    for left,right,sign in [(a,b,1)]+([(b,a,-1)] if op=="commutator" else []):
        for s,c in left:
            for t,d in right:
                phase,label=product_word(s,t)
                key=",".join(f"{q}{p}" for q,p in enumerate(label) if p!="I")
                out[key]=out.get(key,0j)+sign*c*d*phase
    return {k:[v.real,v.imag] for k,v in out.items() if abs(v)>1e-12}

def deviation(actual,expected):
    return max((abs(complex(*actual.get(k,[0,0]))-complex(*expected.get(k,[0,0])))
                for k in actual.keys()|expected.keys()),default=0.)

def valid_result(record,task):
    if record.get("config_hash")!=task["config_hash"]:return False
    if record.get("status") not in {"complete","unsupported","timeout","predicted_stop","error","out_of_memory"}:return False
    if record.get("task") != task: return False
    samples=list(record.get("times_s",[]))
    samples += [t for r in record.get("routes",[]) for t in r.get("times_s",[])]
    if not all(isinstance(t,(float,int)) and math.isfinite(t) and t>0 for t in samples):return False
    if record["status"]=="complete":
        if task["interface"]=="pairloop":
            routes=record.get("routes",[])
            return len(routes)==(10 if task["library"]=="parts" else 3) and len({(r["route"],r["op"]) for r in routes})==len(routes) and all(len(x["times_s"])==task["repeats"] for x in routes)
        return len(samples)==task["repeats"] and record.get("validation",{}).get("passed") is not False
    return True

def pair_routes(journal, failure_status):
    routes=[];current=None
    for row in read_jsonl(journal):
        if row["kind"]=="route_start":current=dict(route=row["route"],op=row["op"],times_s=[],status=failure_status)
        elif row["kind"]=="sample" and current is not None:current["times_s"].append(row["time_s"])
        elif row["kind"]=="route":
            routes.append({k:v for k,v in row.items() if k!="kind"});current=None
    if current and current["times_s"]:routes.append(current)
    return routes

def statistics_for_instances(groups):
    samples=[x for g in groups for x in g]
    means=[statistics.mean(g) for g in groups if g]
    if not samples:return {}
    sd=statistics.stdev(means) if len(means)>1 else None
    return dict(n_samples=len(samples),n_instances=len(means),mean_s=statistics.mean(samples),
                stdev_s=statistics.stdev(samples) if len(samples)>1 else 0.,
                median_s=statistics.median(samples),geometric_mean_s=math.exp(statistics.mean(map(math.log,samples))),
                input_mean_stdev_s=sd,input_mean_sem_s=sd/math.sqrt(len(means)) if sd is not None else None)


def watchdog_budget(phase, arithmetic_seconds):
    return arithmetic_seconds if phase == "arithmetic" else 600.0

def reviewed_pilot_cutoff(record,spec):
    """Accept only individually reviewed capacity limits, never mandatory checks."""
    task=record["task"]
    review=spec.get("reviewed_capacity_cutoffs",{}).get(task["task_id"])
    return bool(review and spec["profile"]=="pilot" and record["status"]=="timeout"
                and task["scan"]=="threading" and task["library"]!="pauliengine"
                and not record.get("times_s") and review.get("phase")=="arithmetic"
                and review.get("source_record_sha256")==digest(record))
