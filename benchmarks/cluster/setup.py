"""Login-node preparation; package exceptions to conda are isolated and frozen.

Most comparison libraries and the requested development revision are not supplied
by the conda specification at their measured versions. Their pip installations
live in separate venvs on top of the managed conda-forge Python, never in base.
"""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from .model import atomic

ROOT=Path(__file__).resolve().parents[2]
UPSTREAM="09e106caeb3f97b796c56d4778a9a677ceb90af8"
SOURCES={
    "pauliengine":("tequilahub/pauliengine","main"),
    "PauLIB":("Flousen/PauLIB","cbdf68e"),
    "Stim":("quantumlib/Stim","ffe0d04"),
    "qulacs":("qulacs/qulacs","66a0aaf"),
    "fastfermion":("hfawzi/fastfermion","2dc495d"),
    "fast-pauli":("Qognitive/fast-pauli","0225a88"),
    "tket":("CQCL/tket","dbf6e1a"),
    "qiskit":("Qiskit/qiskit","cf8c5ae"),
    "BinSim":("halili138/BinSim","6fa8a4e"),
    "PauliStrings.py":("nicolasloizeau/PauliStrings.py","main"),
    "pauliarray":("algolab-quantique/pauliarray","main"),
}
PACKAGES={
    "qiskit":"qiskit==2.6.2", "zixy":"zixy==0.4.3", "paulie":"paulie==0.2.3",
    "struqture":"struqture-py==2.6.0", "qulacs":"qulacs==0.6.14",
    "fastfermion":"fastfermion==0.2.0", "stim":"stim==1.16.0",
    "pauliarray":"pauliarray==0.0.1", "symmer":"symmer==0.0.10",
    "openfermion":"openfermion==1.8.1", "pennylane":"pennylane==0.42.3",
    "cirq":"cirq-core==1.5.0", "pytket":"pytket==2.18.5",
}

def execute(command,log,env=None,cwd=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a") as f:
        f.write("\n$ "+" ".join(map(str,command))+"\n");f.flush()
        subprocess.run(list(map(str,command)),stdout=f,stderr=subprocess.STDOUT,check=True,env=env,cwd=cwd)

def output(command,cwd=None):
    return subprocess.check_output(list(map(str,command)),cwd=cwd,text=True).strip()

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--source-pins",type=Path,required=True,help="JSON mapping source names to [repository, commit]");parser.add_argument("--only",nargs="+",help="Retry selected frontend:NAME or native:NAME preparations")
    parser.add_argument("--julia",default="julia")
    args=parser.parse_args()
    if os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Install on the login node")
    latest=UPSTREAM
    pins=json.loads(args.source_pins.read_text())
    if any(len(ref)!=40 for repo,ref in pins.values()):raise ValueError("Full source commits are required")
    if output(["git","status","--porcelain"],ROOT):raise RuntimeError("Source checkout must be clean")
    root=Path(os.environ["PE_BENCH_ROOT"]);src=root/"src";build=root/"build";prov=root/"provenance"
    for path in [src,build,prov]:path.mkdir(parents=True,exist_ok=True)
    registry=dict(python=sys.executable,benchmark_upstream=latest,benchmark_commit=output(["git","rev-parse","HEAD"],ROOT),
                  frontends={},native={},sources={},environment=dict(architecture=os.environ["PE_BENCH_ARCH"],
                  compiler=output(["g++","--version"]),platform=platform.platform()),hardware={})
    if args.only and (prov/"registry.json").exists():
        registry=json.loads((prov/"registry.json").read_text())
        for section in ["frontends","native"]:
            for entry in registry[section].values():entry.setdefault("benchmark_build_commit",registry["benchmark_commit"])
        registry["benchmark_commit"]=output(["git","rev-parse","HEAD"],ROOT)
    try:
        from benchmarks.utils.hardware import collect
        registry["hardware"]=collect()
    except (ImportError,AttributeError):registry["hardware"]={"cpu":output(["lscpu"]),"system":platform.platform()}
    # Never update an existing frozen source checkout behind a running campaign.
    for name,(repo,ref) in pins.items():
        path=src/name;log=prov/(name+"-source.log")
        try:
            if not path.exists():
                execute(["git","clone","https://github.com/"+repo+".git",path],log)
                execute(["git","-C",path,"checkout","--detach",ref],log)
                execute(["git","-C",path,"submodule","update","--init","--recursive"],log)
            sha=output(["git","-C",path,"rev-parse","HEAD"])
            if ref=="main":
                current=output(["git","ls-remote","https://github.com/"+repo+".git","refs/heads/main"]).split()[0]
                if sha!=current:raise RuntimeError(f"{name} main changed; use a new preparation root for {current}")
            elif not sha.startswith(ref):raise RuntimeError(f"wrong source revision for {name}")
            registry["sources"][name]=dict(repository=repo,requested=ref,commit=sha,status="ready")
        except Exception as exc:registry["sources"][name]=dict(status="error",error=repr(exc))
        atomic(prov/"registry.json",registry)

    for name in ["pauliengine","paulib",*PACKAGES,"fast_pauli","paulistrings"]:
        if args.only and "frontend:"+name not in args.only:continue
        log=prov/(name+"-install.log");venv=root/"envs"/name;python=venv/"bin/python"
        try:
            if not python.exists():execute([sys.executable,"-m","venv","--system-site-packages",venv],log)
            env={**os.environ,"CXXFLAGS":"-O3 -march="+os.environ["PE_BENCH_ARCH"],"CFLAGS":"-O3 -march="+os.environ["PE_BENCH_ARCH"]}
            if name=="paulib":
                destination=build/"paulib-python"
                execute(["cmake","-S",src/"PauLIB","-B",destination,"-G","Ninja","-DCMAKE_BUILD_TYPE=Release",
                         "-DBUILD_PYTHON_BINDINGS=ON","-DBUILD_TESTING=OFF","-DBUILD_BENCHMARKS=OFF",
                         f"-DPython_EXECUTABLE={python}",f"-DPYTHON_EXECUTABLE={python}","-DCMAKE_CXX_COMPILER=/usr/bin/g++"],log,env)
                execute(["cmake","--build",destination,"--target","_paulib","--parallel","4"],log,env)
                package=src/"PauLIB/python"
                site=output([python,"-c","import sysconfig;print(sysconfig.get_path('purelib'))"])
                (Path(site)/"paulib-source.pth").write_text(str(package)+"\n")
            else:
                requirement=PACKAGES.get(name)
                extra=[]
                if name in {"pauliengine","fast_pauli","paulistrings","pauliarray"}:
                    requirement=str(src/{"pauliengine":"pauliengine","fast_pauli":"fast-pauli","paulistrings":"PauliStrings.py","pauliarray":"pauliarray"}[name])
                    if name=="fast_pauli":extra=["--config-settings=cmake.define.CMAKE_POLICY_VERSION_MINIMUM=3.5"]
                    if name=="pauliengine":
                        toolchain=build/"gcc-toolchain.cmake"
                        toolchain.write_text(f'set(CMAKE_CXX_COMPILER /usr/bin/g++)\nset(CMAKE_PREFIX_PATH "{sys.prefix}")\n')
                        extra=["--no-build-isolation","--config-settings=cmake.define.nanobind_DIR="+output([python,"-m","nanobind","--cmake_dir"]),"--config-settings=cmake.define.CMAKE_POLICY_VERSION_MINIMUM=3.5",f"--config-settings=cmake.args=-DCMAKE_TOOLCHAIN_FILE={toolchain}","--config-settings=build.tool-args=-j4"]
                execute([python,"-m","pip","install",*extra,requirement,*(["cirq-core==1.6.1","openfermion==1.8.1"] if name=="fastfermion" else [])],log,env)
            execute([python,"-m","pip","check"],log)
            frozen=output([python,"-m","pip","freeze","--all"])
            (prov/(name+"-pip-freeze.txt")).write_text(frozen+"\n")
            (prov/(name+"-pip-inspect.json")).write_text(output([python,"-m","pip","inspect"])+"\n")
            keys=["qiskit_spo","qiskit_so"] if name=="qiskit" else [name]
            for key in keys:registry["frontends"][key]=dict(status="ready",python=str(python),requirement=PACKAGES.get(name),
                                      python_path=str(src/"PauLIB/python") if name=="paulib" else None,
                                      freeze_sha256=fingerprint(prov/(name+"-pip-freeze.txt")),benchmark_build_commit=registry["benchmark_commit"])
        except Exception as exc:
            for key in (["qiskit_spo","qiskit_so"] if name=="qiskit" else [name]):registry["frontends"][key]=dict(status="error",error=repr(exc),log=str(log))
        atomic(prov/"registry.json",registry)

    os.environ["PE_NATIVE_BUILD_LOG"]=str(prov/"native-build.log")
    from benchmarks.related.native_build import BACKENDS,build_backend
    native_args=SimpleNamespace(work_dir=build/"native",src_root=src,pauliengine=src/"pauliengine",paulib=src/"PauLIB",cargo=str(Path(sys.prefix)/"bin/cargo"),julia=args.julia)
    native_args.work_dir.mkdir(parents=True,exist_ok=True)
    for lib in BACKENDS:
        if lib=="pauliengine_msvc" or (args.only and "native:"+lib not in args.only):continue
        try:
            product=build_backend(lib,native_args)
            entry=dict(status="ready",**dataclasses.asdict(product),env={k:os.environ[k] for k in ["LD_LIBRARY_PATH","JULIA_DEPOT_PATH"] if k in os.environ})
            if lib=="binsim":entry["env"].update(BINSIM_ROOT=str(src/"BinSim"),BINSIM_COMMIT=registry["sources"]["BinSim"]["commit"])
            if lib in {"fastfermion","binsim","paulib"}:entry["max_qubits"]={"fastfermion":128,"binsim":256,"paulib":1024}[lib]
            entry["executable_sha256"]=fingerprint(product.command[0]);entry["benchmark_build_commit"]=registry["benchmark_commit"]
            registry["native"][lib]=entry
        except Exception as exc:registry["native"][lib]=dict(status="error",error=repr(exc))
        atomic(prov/"registry.json",registry)
    for path in [build/"native/rust/Cargo.lock",ROOT/"benchmarks/related/native/julia/Manifest.toml",ROOT/"environments/ordinary/environment.yml"]:
        if path.exists():shutil.copy2(path,prov/path.name)
    mamba=os.environ.get("PE_MAMBA")
    if mamba:(prov/"conda-explicit.txt").write_text(output([mamba,"list","--prefix",sys.prefix,"--explicit"])+"\n")
    registry["hardware"].setdefault("packages",{})["pauliengine"]=registry.get("sources",{}).get("pauliengine",{}).get("commit")
    registry["provenance_files"]={p.name:fingerprint(p) for p in prov.iterdir() if p.is_file() and p.name!="registry.json"}
    atomic(prov/"registry.json",registry)
    errors=[(kind,key) for kind in ["frontends","native"] for key,value in registry[kind].items() if value["status"]!="ready"]
    print(json.dumps(dict(registry=str(prov/"registry.json"),unavailable=errors),indent=2))
    if errors:sys.exit(1)

if __name__=="__main__":main()
