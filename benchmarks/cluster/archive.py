"""Checksum-verified archival and local import; never promotes manuscript data."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from .model import atomic

def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):h.update(block)
    return h.hexdigest()

def verify(run):
    checks=json.loads((run/"checksums.json").read_text())
    for name,value in checks.items():
        path=run/name
        if path.is_symlink() or not path.is_file() or checksum(path)!=value:raise ValueError(f"Checksum mismatch: {name}")
    return checks

def package(run,destination,compresslevel=9):
    report=json.loads((run/"validation_report.json").read_text())
    if not report["passed"]:raise ValueError("Run has not passed validation; retain partial results in scratch")
    destination.mkdir(parents=True,exist_ok=True)
    archive=destination/(run.name+".tar.gz")
    if archive.exists():raise FileExistsError(archive)
    temporary=archive.with_suffix(".tmp")
    # Snapshot before hashing: the finalizer's own log can still be growing.
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        frozen=Path(scratch)/run.name
        shutil.copytree(run,frozen,ignore=shutil.ignore_patterns("checksums.json","*.tmp"))
        checks={str(p.relative_to(frozen)):checksum(p) for p in sorted(frozen.rglob("*")) if p.is_file()}
        atomic(frozen/"checksums.json",checks);verify(frozen)
        with tarfile.open(temporary,"w:gz",compresslevel=compresslevel) as tar:tar.add(frozen,arcname=run.name)
    temporary.replace(archive)
    archive.with_suffix(archive.suffix+".sha256").write_text(checksum(archive)+"  "+archive.name+"\n")
    print(archive)
    return archive

def import_archive(archive,destination):
    sidecar=archive.with_suffix(archive.suffix+".sha256")
    if checksum(archive)!=sidecar.read_text().split()[0]:raise ValueError("Archive checksum mismatch")
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        staging=Path(scratch)
        with tarfile.open(archive,"r:gz") as tar:
            members=tar.getmembers()
            roots={Path(m.name).parts[0] for m in members if Path(m.name).parts}
            if len(roots)!=1:raise ValueError("Archive needs one run root")
            for member in members:
                p=Path(member.name)
                if p.is_absolute() or ".." in p.parts or not (member.isfile() or member.isdir()):raise ValueError("Unsafe archive member")
            tar.extractall(staging,members=members,filter="data")
        run=staging/roots.pop();verify(run)
        for p in run.rglob("*.json"):
            json.loads(p.read_text())
        final=destination/run.name
        if final.exists():raise FileExistsError(final)
        shutil.move(str(run),final)
    print(final)
    return final

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("package");q.add_argument("--run-dir",type=Path,required=True)
    q.add_argument("--destination",type=Path,required=True)
    q=sub.add_parser("import");q.add_argument("--archive",type=Path,required=True);q.add_argument("--destination",type=Path,required=True)
    q=sub.add_parser("verify");q.add_argument("--run-dir",type=Path,required=True)
    a=p.parse_args()
    if a.command=="package":package(a.run_dir,a.destination)
    elif a.command=="import":import_archive(a.archive,a.destination)
    else:verify(a.run_dir)

if __name__=="__main__":main()
