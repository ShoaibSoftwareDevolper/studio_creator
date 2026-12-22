"""Local, locked bootstrap for a trusted checkout. Invoke with Python 3.12."""

import argparse
import ast
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/"


def speech(source):
    tree = ast.parse((ROOT / "src/personalstudio/editorial/speech.py").read_text())
    files = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "FILES"
    )
    path = ROOT
    for name in ("models", "speech", "tiny"):
        path /= name
        if path.is_symlink():
            raise SystemExit("Refusing linked model directory")
        path.mkdir(exist_ok=True)
    for name, (size, digest) in files.items():
        dst = path / name
        if dst.is_symlink():
            raise SystemExit("Refusing linked model")
        if dst.exists():
            if (
                not dst.is_file()
                or dst.stat().st_size != size
                or hashlib.sha256(dst.read_bytes()).hexdigest() != digest
            ):
                raise SystemExit("Existing model differs. Preserve it and inspect " + name)
            continue
        with tempfile.TemporaryDirectory(dir=path) as folder:
            tmp = Path(folder) / name
            with (
                (
                    open(source / name, "rb")
                    if source
                    else urllib.request.urlopen(BASE + name, timeout=180)
                ) as inp,
                tmp.open("xb") as out,
            ):
                remaining = size
                h = hashlib.sha256()
                while buf := inp.read(min(1048576, remaining + 1)):
                    remaining -= len(buf)
                    if remaining < 0:
                        raise SystemExit("Unexpected checkpoint size")
                    h.update(buf)
                    out.write(buf)
                if remaining or h.hexdigest() != digest:
                    raise SystemExit("Checkpoint failed verification")
            os.link(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--core", action="store_true", help="Only organization, configuration and media intake"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--speech",
        action="store_true",
        help="Download verified multilingual Tiny files (about 78 MB)",
    )
    mode.add_argument("--speech-from", type=Path, help="Install from a local checkpoint folder")
    opt = ap.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise SystemExit("Use Ubuntu with Python 3.12")
    if opt.core and (opt.speech or opt.speech_from):
        ap.error("Speech requires recommended setup")
    required = ["uv", "ffmpeg", "ffprobe"] + ([] if opt.core else ["node", "npm"])
    missing = [n for n in required if not shutil.which(n)]
    if missing:
        raise SystemExit("Install prerequisites first via README — " + ", ".join(missing))
    if not opt.core:
        version = subprocess.check_output(["node", "-v"], text=True).strip().lstrip("v").split(".")
        if int(version[0]) != 22 or int(version[1]) < 22:
            raise SystemExit("Use Node 22.22.x or later 22.x")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT", "UV_WORKING_DIRECTORY")
    }
    env.update(UV_PYTHON_DOWNLOADS="never", UV_CONCURRENT_BUILDS="1", UV_CONCURRENT_DOWNLOADS="2")

    def run(*cmd):
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)

    args = ["uv", "sync", "--locked", "--no-dev", "--python", sys.executable]
    run(*args, *(() if opt.core else ("--group", "analysis", "--group", "creation")))
    if not opt.core:
        run(*args, "--project", "workers/speech")
        run("npm", "--prefix", "graphics", "ci", "--ignore-scripts", "--no-audit", "--no-fund")
        run("npm", "--prefix", "graphics", "run", "build")
        if opt.speech or opt.speech_from:
            speech(opt.speech_from)
    studio = str(ROOT / ".venv/bin/studio")
    run(studio, "status", "--json")
    run(studio, "acquisition", "init-assets")
    run(studio, "doctor")


if __name__ == "__main__":
    main()
