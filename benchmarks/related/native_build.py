"""Builds the programs of ``native_backends``. Nothing here is stored with a local path."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent / "native"
CPP = HERE / "cpp"
CXX_FLAGS = ["-std=c++20", "-O3", f"-march={os.environ.get('PE_BENCH_ARCH', 'native')}", "-fopenmp", "-DNDEBUG"]
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat")
BOOST_URL = "https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.gz"


@dataclass
class Backend:
    name: str
    kind: str
    build: Callable
    threaded: bool = True               # measured with several threads


@dataclass
class Product:
    command: list[str]
    version: str | None
    description: str


def run(command: list[str], cwd: Path | None = None, env: dict | None = None) -> str:
    done = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, errors="replace")
    if os.environ.get("PE_NATIVE_BUILD_LOG"):
        with Path(os.environ["PE_NATIVE_BUILD_LOG"]).open("a") as log:
            log.write(repr(command)+"\n"+done.stdout+done.stderr+"\n")
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))[:300]}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    return done.stdout


def commit(path: Path) -> str:
    return run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"]).strip()


def gxx_version() -> str:
    return "g++ " + run(["g++", "-dumpfullversion"]).strip()


def define(name: str, text: str) -> str:
    return f'-D{name}="{text}"'


def compile_gxx(lib: str, args, flags: list[str], sources: list[Path], libs: list[str] | None = None) -> Path:
    out = args.work_dir / "bin" / f"{lib}{'.exe' if os.name == 'nt' else ''}"
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["g++", *CXX_FLAGS, *flags, f"-I{CPP}", *map(str, sources), "-o", str(out), *(libs or [])])
    return out


def conan_package(pattern: str, compiler: str) -> Path:
    """A package in the Conan cache for this compiler; SymEngine and GMP come from there."""
    root = Path.home() / ".conan2" / "p" / "b"
    for directory in sorted(root.glob(f"{pattern}*/p")):
        info = directory / "conaninfo.txt"
        if info.exists() and f"compiler={compiler}" in info.read_text(encoding="utf-8"):
            return directory
    raise RuntimeError(f"no Conan package {pattern} for {compiler}; install symengine/0.14.0 for it")


def symengine_flags() -> tuple[list[str], list[str]]:
    prefix = os.environ.get("PE_NATIVE_PREFIX")
    if prefix:
        return [f"-I{prefix}/include"], [f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib", "-lsymengine", "-lgmp"]
    """Compile and link flags for g++."""
    symengine, gmp = conan_package("symen", "gcc"), conan_package("gmp", "gcc")
    return [f"-I{symengine / 'include'}", f"-I{gmp / 'include'}"], [str(symengine / "lib" / "libsymengine.a"), str(gmp / "lib" / "libgmp.a")]


def build_pauliengine(args) -> Product:
    version = commit(args.pauliengine)
    adaptive = os.environ.get("PE_ADAPTIVE_NATIVE") == "1"
    include, link = ([], []) if adaptive else symengine_flags()
    flags = [f"-I{args.pauliengine / 'include'}", *include, *([] if adaptive else ["-DHAVE_SYMENGINE"]), "-DPAULIENGINE_HAS_OPENMP",
             define("PAULIENGINE_VERSION_TEXT", version)]
    exe = compile_gxx("pauliengine", args, flags, [CPP / ("pauliengine_adaptive.cpp" if adaptive else "pauliengine.cpp")], link)
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def build_pauliengine_msvc(args) -> Product:
    version = commit(args.pauliengine)
    out = args.work_dir / "bin" / "pauliengine_msvc.exe"
    out.parent.mkdir(parents=True, exist_ok=True)
    symengine, gmp = conan_package("symen", "msvc"), conan_package("gmp", "msvc")
    includes = " ".join(f'/I"{p}"' for p in (args.pauliengine / "include", symengine / "include", gmp / "include", CPP))
    flags = ("/std:c++20 /O2 /MD /DNDEBUG /EHsc /openmp:llvm /DHAVE_SYMENGINE /DPAULIENGINE_HAS_OPENMP "
             f'/DPAULIENGINE_VERSION_TEXT=\\"{version}\\" {includes}')
    libraries = f'"{symengine / "lib" / "symengine.lib"}" "{gmp / "lib" / "gmp.lib"}"'
    obj_dir = args.work_dir / "obj_msvc"
    obj_dir.mkdir(parents=True, exist_ok=True)
    script = obj_dir / "build.bat"
    script.write_text(f'@call "{VCVARS}" >nul\r\ncl /nologo {flags} /Fo"{obj_dir}\\\\" /Fe"{out}" "{CPP / "pauliengine.cpp"}" {libraries}\r\n',
                      encoding="ascii")
    run(["cmd", "/c", str(script)])
    return Product([str(out)], version, "MSVC /O2 /openmp:llvm, like the wheels, which also have no -march=native")


def build_paulib(args) -> Product:
    root = args.paulib or args.src_root / "PauLIB"
    version = commit(root) if (root / ".git").exists() else None
    flags = [f"-I{root / 'include'}", "-ffast-math", define("PAULIB_COMMIT_TEXT", version or "unknown")]
    exe = compile_gxx("paulib", args, flags, [CPP / "paulib.cpp"])
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])} -ffast-math, as its own build")


def build_stim(args) -> Product:
    root = args.src_root / "Stim"
    version = commit(root)
    build = args.work_dir / "build_stim"
    run(["cmake", "-S", str(root), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=g++",
         "-DSIMD_WIDTH=256", f"-DCMAKE_CXX_FLAGS=-march={os.environ.get('PE_BENCH_ARCH', 'native')}"])
    run(["cmake", "--build", str(build), "--target", "libstim", "--parallel", os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")])
    library = next(build.rglob("libstim.a"))
    flags = [f"-I{root / 'src'}", define("STIM_COMMIT_TEXT", version)]
    exe = compile_gxx("stim", args, flags, [CPP / "stim.cpp"], [str(library)])
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def fetch_headers(args, name: str, url: str, marker: str) -> Path:
    """Unpack a header-only dependency next to the build products."""
    target = args.work_dir / "headers" / name
    if not (target / marker).exists():
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "archive.tar.gz"
        run(["curl", "-sSL", "--max-time", "600", "-A", "benchmark-setup", "-o", str(archive), url])
        run(["tar", "-xzf", archive.name, "--strip-components=1"], cwd=target)
        archive.unlink()
    return target


def build_qulacs(args) -> Product:
    root = args.src_root / "qulacs"
    version = commit(root)
    eigen = fetch_headers(args, "eigen", "https://gitlab.com/libeigen/eigen/-/archive/3.3.7/eigen-3.3.7.tar.gz", "Eigen/Core")
    boost = fetch_headers(args, "boost", BOOST_URL, "boost/dynamic_bitset.hpp")
    src = root / "src"
    sources = [*sorted((src / "csim").glob("*.cpp")), *sorted((src / "csim").glob("*.c")), *sorted((src / "cppsim").glob("*.cpp"))]
    objects = args.work_dir / "obj_qulacs"
    objects.mkdir(parents=True, exist_ok=True)
    common = ["-O3", f"-march={os.environ.get('PE_BENCH_ARCH', 'native')}", "-fopenmp", "-DNDEBUG", "-D_USE_MATH_DEFINES", "-D_USE_SIMD", "-w",
              f"-I{src}", f"-I{eigen}", f"-I{boost}"]
    jobs = []
    linked = []
    for source in sources:
        obj = objects / f"{source.parent.name}_{source.stem}.o"
        linked.append(str(obj))
        if obj.exists():
            continue
        std = "-std=c++17" if source.suffix == ".cpp" else "-std=gnu11"
        jobs.append(subprocess.Popen(["g++" if source.suffix == ".cpp" else "gcc", *common, std, "-c", str(source), "-o", str(obj)],
                                     stderr=subprocess.PIPE, text=True, errors="replace"))
        if len(jobs) >= int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")):
            _finish(jobs)
    _finish(jobs)
    flags = [f"-I{src}", f"-I{eigen}", f"-I{boost}", "-D_USE_MATH_DEFINES", "-w", define("QULACS_COMMIT_TEXT", version)]
    exe = compile_gxx("qulacs", args, flags, [CPP / "qulacs.cpp"], linked)
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def _finish(jobs: list) -> None:
    for job in jobs:
        _, err = job.communicate()
        if job.returncode:
            raise RuntimeError(err[-3000:])
    jobs.clear()


def build_fastfermion(args) -> Product:
    root = args.src_root / "fastfermion"
    version = commit(root)
    flags = [f"-I{root / 'src'}", define("FASTFERMION_COMMIT_TEXT", version), "-w"]
    exe = compile_gxx("fastfermion", args, flags, [CPP / "fastfermion.cpp"])
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def build_fast_pauli(args) -> Product:
    root = args.src_root / "fast-pauli"
    version = commit(root)
    fmt = fetch_headers(args, "fmt", "https://github.com/fmtlib/fmt/archive/refs/tags/11.1.4.tar.gz", "include/fmt/format.h")
    mdspan = fetch_headers(args, "mdspan", "https://github.com/kokkos/mdspan/archive/b885a2c60ad42f9e1aaa0d317a38105b950cbed0.tar.gz",
                           "include/experimental/mdspan")
    flags = [f"-I{root / 'fast_pauli' / 'cpp' / 'include'}", f"-I{fmt / 'include'}", f"-I{mdspan / 'include'}", "-DFMT_HEADER_ONLY",
             define("FAST_PAULI_COMMIT_TEXT", version), "-w"]
    exe = compile_gxx("fast_pauli", args, flags, [CPP / "fast_pauli.cpp"])
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def build_tket(args) -> Product:
    """The few sources that hold its Pauli tensors, not its whole compiler."""
    root = args.src_root / "tket"
    version = commit(root)
    eigen = fetch_headers(args, "eigen5", "https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz", "Eigen/Core")
    boost = fetch_headers(args, "boost", BOOST_URL, "boost/dynamic_bitset.hpp")
    json = fetch_headers(args, "json", "https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz",
                         "include/nlohmann/json.hpp")
    export = args.work_dir / "headers" / "tket_export"
    export.mkdir(parents=True, exist_ok=True)
    (export / "tket_export.h").write_text("#define TKET_EXPORT\n", encoding="ascii")
    include, link = symengine_flags()
    tket, libs = root / "tket", root / "libs"
    flags = [f"-I{tket / 'include'}", f"-I{libs / 'tkassert' / 'include'}", f"-I{libs / 'tkassert' / 'include' / 'tkassert'}",
             f"-I{libs / 'tklog' / 'include'}", f"-I{libs / 'tklog' / 'include' / 'tklog'}", f"-I{export}",
             f"-I{eigen}", f"-I{boost}", f"-I{json / 'include'}", *include, "-w", *(["-Wa,-mbig-obj"] if os.name == "nt" else []),
             define("TKET_COMMIT_TEXT", version)]
    sources = [CPP / "tket.cpp", tket / "src" / "Utils" / "PauliTensor.cpp", tket / "src" / "Utils" / "UnitID.cpp",
               tket / "src" / "Utils" / "Expression.cpp", libs / "tkassert" / "src" / "AssertMessage.cpp",
               libs / "tklog" / "src" / "TketLog.cpp"]
    exe = compile_gxx("tket", args, flags, sources, link)
    return Product([str(exe)], version, f"{gxx_version()} {' '.join(CXX_FLAGS[1:])}")


def build_rust(package: str, args, source: str) -> Product:
    """The crate is copied to the work directory, with the Qiskit checkout filled in."""
    directory = args.work_dir / "rust"
    shutil.copytree(HERE / "rust" / "src", directory / "src", dirs_exist_ok=True)
    manifest = (HERE / "rust" / "Cargo.toml.in").read_text(encoding="utf-8")
    qiskit = args.src_root / "qiskit"
    (directory / "Cargo.toml").write_text(manifest.replace("@QISKIT@", qiskit.as_posix()), encoding="utf-8")
    env = {**os.environ, "RUSTFLAGS": "-C target-cpu=" + os.environ.get("PE_BENCH_ARCH", "native"), "CARGO_TARGET_DIR": str(args.work_dir / "cargo_target"),
           "QISKIT_COMMIT": commit(qiskit)}
    if not (directory / "Cargo.lock").exists():
        run([args.cargo, "generate-lockfile"], cwd=directory, env=env)
    run([args.cargo, "build", "--locked", "--release", "--bin", package], cwd=directory, env=env)
    exe = args.work_dir / "cargo_target" / "release" / f"{package}{'.exe' if os.name == 'nt' else ''}"
    rustc = Path(args.cargo).with_name("rustc" + Path(args.cargo).suffix)
    version = run([str(rustc) if rustc.parent != Path(".") else "rustc", "--version"]).split()[1]
    return Product([str(exe)], source, f"rustc {version} release, lto, codegen-units=1, target-cpu={os.environ.get('PE_BENCH_ARCH', 'native')}")


def build_zixy(args) -> Product:
    return build_rust("zixy_backend", args, "crate 0.4.3")


def build_struqture(args) -> Product:
    return build_rust("struqture_backend", args, "crate 2.6.0")


def build_qiskit_so(args) -> Product:
    return build_rust("qiskit_so_backend", args, commit(args.src_root / "qiskit"))


def julia_product(args, script: str, version_note: str | None) -> Product:
    project = HERE / "julia"
    return Product([args.julia, "-O3", f"--project={project}", "--startup-file=no", str(project / script)], version_note,
                   "Julia " + run([args.julia, "--version"]).split()[-1] + " -O3")


def instantiate_julia(args) -> None:
    run([args.julia, f"--project={HERE / 'julia'}", "--startup-file=no", "-e", "using Pkg; Pkg.instantiate(); Pkg.precompile()"])


def build_paulistrings_jl(args) -> Product:
    instantiate_julia(args)
    return julia_product(args, "paulistrings.jl", None)


def build_quantumclifford(args) -> Product:
    instantiate_julia(args)
    return julia_product(args, "quantumclifford.jl", None)


def build_binsim(args) -> Product:
    instantiate_julia(args)
    root = args.src_root / "BinSim"
    version = commit(root)
    os.environ["BINSIM_ROOT"] = str(root)
    os.environ["BINSIM_COMMIT"] = version
    return julia_product(args, "binsim.jl", version)


BACKENDS: dict[str, Backend] = {
    "pauliengine": Backend("PauliEngine", "C++", build_pauliengine),
    "pauliengine_msvc": Backend("PauliEngine, MSVC", "C++", build_pauliengine_msvc),
    "paulib": Backend("PauLIB", "C++", build_paulib),
    "stim": Backend("Stim, sums emulated", "C++", build_stim, threaded=False),
    "qulacs": Backend("Qulacs", "C++", build_qulacs),
    "fastfermion": Backend("fastfermion", "C++", build_fastfermion),
    "fast_pauli": Backend("fast-pauli", "C++", build_fast_pauli),
    "tket": Backend("tket, sums emulated", "C++", build_tket, threaded=False),
    "zixy": Backend("zixy", "Rust", build_zixy),
    "struqture": Backend("struqture", "Rust", build_struqture),
    "qiskit_so": Backend("Qiskit SparseObservable", "Rust", build_qiskit_so),
    "paulistrings_jl": Backend("PauliStrings.jl", "Julia", build_paulistrings_jl, threaded=False),
    "quantumclifford": Backend("QuantumClifford.jl, sums emulated", "Julia", build_quantumclifford, threaded=False),
    "binsim": Backend("BinSim", "Julia", build_binsim, threaded=False),
}


def build_backend(lib: str, args) -> Product:
    print(f"[{lib}] building", flush=True)
    return BACKENDS[lib].build(args)


__all__ = ["BACKENDS", "Product", "build_backend"]
