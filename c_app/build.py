import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

C_APP_DIR = Path(__file__).resolve().parent
WORK_DIR = C_APP_DIR.parent
OCV_ROOT = C_APP_DIR / "third_party" / "opencv_static"
FINAL_EXE = WORK_DIR / "LandslideAligner.exe"
UCRT_BIN = Path(r"C:\msys64\ucrt64\bin")


def run_cmd(args, env, capture=False):
    print("[cmd]", " ".join(str(a) for a in args), flush=True)
    res = subprocess.run(
        [str(a) for a in args],
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
    )
    if res.returncode != 0:
        if capture:
            print("STDOUT:", res.stdout, flush=True)
            print("STDERR:", res.stderr, flush=True)
        raise RuntimeError(f"Command failed with exit code {res.returncode}")
    return res


def main():
    parser = argparse.ArgumentParser(description="Build standalone LandslideAligner.exe")
    parser.add_argument("--keep-build", action="store_true", help="Keep temporary build directory")
    args = parser.parse_args()

    if not (UCRT_BIN / "gcc.exe").exists():
        raise RuntimeError(f"MinGW-w64 UCRT64 toolchain not found at {UCRT_BIN}")

    if not (OCV_ROOT / "OpenCVConfig.cmake").exists():
        raise RuntimeError(f"OpenCVConfig.cmake not found in {OCV_ROOT}")

    env = os.environ.copy()
    env["PATH"] = str(UCRT_BIN) + os.pathsep + env.get("PATH", "")

    build_dir = Path(tempfile.gettempdir()) / "LandslideAligner_build"
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    # Stage OpenCV static libs under an ASCII temp path because MinGW ld.exe
    # mangles non-ASCII (Chinese) characters in absolute .a archive paths.
    ocv_stage = build_dir / "opencv_static"
    shutil.copytree(OCV_ROOT, ocv_stage)

    cmake = UCRT_BIN / "cmake.exe"
    ninja = UCRT_BIN / "ninja.exe"
    gcc = UCRT_BIN / "gcc.exe"
    gxx = UCRT_BIN / "g++.exe"
    windres = UCRT_BIN / "windres.exe"
    objdump = UCRT_BIN / "objdump.exe"

    try:
        run_cmd([
            cmake,
            "-S", C_APP_DIR.as_posix(),
            "-B", (build_dir / "out").as_posix(),
            "-G", "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={ninja.as_posix()}",
            f"-DCMAKE_C_COMPILER={gcc.as_posix()}",
            f"-DCMAKE_CXX_COMPILER={gxx.as_posix()}",
            f"-DCMAKE_RC_COMPILER={windres.as_posix()}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DOpenCV_STATIC=ON",
            f"-DOpenCV_DIR={ocv_stage.as_posix()}",
        ], env)

        nproc = max(2, os.cpu_count() or 4)
        run_cmd([cmake, "--build", (build_dir / "out").as_posix(), "-j", str(nproc)], env)

        built_exe = build_dir / "out" / "LandslideAligner.exe"
        if not built_exe.exists():
            raise RuntimeError(f"Expected binary missing: {built_exe}")

        res_od = run_cmd([objdump, "-p", built_exe.as_posix()], env, capture=True)
        dlls = sorted(set(re.findall(r"DLL Name:\s+(\S+)", res_od.stdout, re.IGNORECASE)))
        print(f"Imported DLLs ({len(dlls)}): {dlls}", flush=True)
        bad = [d for d in dlls if any(k in d.lower() for k in ["opencv", "libstdc", "libgcc", "winpthread", "mingw", "python"])]
        if bad:
            raise RuntimeError(f"Non-system DLL dependencies found: {bad}")
        print("ZERO EXTERNAL DLL CHECK PASSED!", flush=True)

        shutil.copy2(built_exe, FINAL_EXE)
        size_mb = FINAL_EXE.stat().st_size / (1024 * 1024)
        print(f"Built {FINAL_EXE} ({size_mb:.2f} MB)", flush=True)
    finally:
        if not args.keep_build and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
            print(f"Cleaned temporary build dir: {build_dir}", flush=True)


if __name__ == "__main__":
    main()
