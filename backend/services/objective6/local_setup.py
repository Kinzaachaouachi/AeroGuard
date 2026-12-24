"""Local-only Objective 6 setup; never modifies shared project or scientific code."""
from __future__ import annotations

import argparse
import contextlib
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DESKTOP = Path.home() / "Desktop"
RUNTIME = HERE / ".runtime_v91"
DEFAULT_SOURCE = DESKTOP / "AeroGuard_Operations"
DEFAULT_PREVIEW_PY = DESKTOP / "AeroGuard_Objective6_venv" / "Scripts" / "python.exe"
TEAM_PY = ROOT / ".venv" / "Scripts" / "python.exe"
ENGINE = "AeroGuard_SO5B_COPILOT_V1"
PORTS = (8765, 8000, 5173)
URL = "http://127.0.0.1:5173/"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def file_list():
    data = json.loads((HERE / "runtime-files.json").read_text(encoding="utf-8"))
    paths = [Path(p) for p in data["files"]]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate runtime paths.")
    for p in paths:
        if p.is_absolute() or ".." in p.parts or any(
            x.lower() in {".env", ".git", "__pycache__", "history_v9"} or x.lower().startswith(".env.")
            for x in p.parts
        ):
            raise ValueError("Unsafe runtime list.")
    return paths


def plain_file(base, relative):
    p = base / relative
    # Do not copy symlinks or junctions, and never resolve outside the source.
    for part in [p, *p.parents]:
        if part == base:
            break
        if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
            raise ValueError(f"Linked path refused: {relative}")
    if not p.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Path outside runtime: {relative}")
    return p


def lfs_pointer(p):
    if p.stat().st_size > 1024:
        return False
    with p.open("rb") as f:
        return f.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def missing_runtime(base, paths):
    problems = []
    for rel in paths:
        p = plain_file(base, rel)
        if not p.is_file() or p.stat().st_size == 0:
            problems.append(f"Missing/empty: {rel}")
        elif lfs_pointer(p):
            problems.append(f"Git LFS pointer, not real bytes: {rel}")
    return problems


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locations(root):
    """Only new subdirectories owned by Objective 6."""
    return {
        "backend": root / "backend/services/objective6/operations_v91",
        "models": root / "assets/models/objective6/operations_v91",
        "data": root / "data/objective6/operations_v91",
        "research": root / "research/objective6/operations_v91",
        "tests": root / "tests/objective6/.standalone_v91",
        "runtime": root / "backend/services/objective6/.runtime_v91",
    }


def category(relative):
    """Keep original relative names within each category; runtime aliases preserve imports."""
    p = relative.as_posix()
    if relative.name.startswith("test_") and relative.suffix in {".py", ".js"}:
        return "tests"
    if p.startswith("assets/"):
        return "data"
    if p.startswith(ENGINE + "/"):
        sub = p[len(ENGINE)+1:]
        if (sub.startswith(("Example_Reports/", "validation/"))
            or "/evidence/" in sub
            or sub.startswith(("retrieval/benchmark_", "retrieval/dependency_inventory",
                               "retrieval/filter_test"))
            or sub.endswith(("retrieval_reproduction_audit.csv", "runtime_test_summary.json",
                             "independent_test_summary.json"))):
            return "research"
        if (sub.startswith(("retrieval/embedding_model_pretrained/",
                            "retrieval/embedding_tokenizer_tokenizer/"))
            or relative.suffix in {".pt", ".pth", ".safetensors", ".joblib", ".npy", ".npz"}
            or (sub.startswith("engines/so2c/") and relative.suffix != ".py")):
            return "models"
        if (sub.startswith("data/") or "/data/" in sub or "/knowledge/" in sub
            or sub.startswith("retrieval/")):
            return "data"
    return "backend"


def assert_destination_safe(root, dest):
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Destination outside repository: {dest}")
    for p in [dest, *dest.parents]:
        if p == root:
            break
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
            raise ValueError(f"Linked destination refused: {p}")


def prepare(source, apply=False, include_history=False, root=ROOT):
    source = source.resolve()
    root = root.resolve()
    targets = locations(root)
    for dest in targets.values():
        assert_destination_safe(root, dest)
        if dest.exists():
            raise ValueError(f"Destination already exists; nothing replaced: {dest}")
        if source == dest.resolve() or dest.resolve().is_relative_to(source):
            raise ValueError("Source and destination must be separate directories.")
    paths = file_list()
    problems = missing_runtime(source, paths)
    history = Path("history_v9/simulations.json")
    if include_history:
        problems.extend(missing_runtime(source, [history]))
    if problems:
        raise ValueError("Runtime incomplete:\n" + "\n".join(problems))
    total = sum((source / p).stat().st_size for p in paths)
    if include_history:
        total += (source / history).stat().st_size
    print(f"Source: {source}\nProject: {root}")
    for label, dest in targets.items():
        count = sum(category(p) == label for p in paths) if label != "runtime" else len(paths)
        print(f"  {label}: {count} files -> {dest.relative_to(root)}")
    print(f"Physical copy: {total/1024**2:.1f} MiB plus negligible link metadata; history copied: {include_history}")
    print("Originals are retained. The generated runtime uses hard links only to copied project files.")
    print("All six new directories are initially Git-ignored pending asset/privacy review.")
    stage_parent = root / "backend/services/objective6"
    if shutil.disk_usage(stage_parent).free < total + 100*1024**2:
        raise ValueError("Insufficient disk space (copy plus 100 MiB margin).")
    if apply and include_history and port_busy(8765):
        raise ValueError("Stop Operations before copying saved history.")
    if not apply:
        print("DRY RUN: no files changed. Add --apply to copy.")
        return
    stage = Path(tempfile.mkdtemp(prefix=".stage_v91-", dir=stage_parent))
    published = []
    created_parents = []
    try:
        for label in targets:
            (stage / label).mkdir()
            (stage / label / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8")
        manifest = []
        for rel in paths:
            inp = plain_file(source, rel)
            label = category(rel)
            out = stage / label / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inp, out)
            sha = digest(out)
            if digest(inp) != sha:
                raise ValueError(f"Copy verification failed: {rel}")
            alias = stage / "runtime" / rel
            alias.parent.mkdir(parents=True, exist_ok=True)
            # Same volume/NTFS supports links without administrative privileges.
            # Never link to the source; never change scientific files.
            try:
                os.link(out, alias)
            except OSError as e:
                raise ValueError("Cannot create local hard links. Use an NTFS project volume; no files were installed.") from e
            if not os.path.samefile(out, alias):
                raise ValueError(f"Runtime link verification failed: {rel}")
            manifest.append({"path": rel.as_posix(), "category": label,
                             "bytes": out.stat().st_size, "sha256": sha})
        if include_history:
            out = stage / "runtime" / history
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plain_file(source, history), out)
            if digest(out) != digest(source / history):
                raise ValueError("History copy verification failed.")
        (stage / "runtime" / "LOCAL_COPY_MANIFEST.json").write_text(
            json.dumps({"files": manifest}, indent=2), encoding="utf-8")
        # All data is staged and verified before publishing. Never merge into existing destinations.
        for dest in targets.values():
            assert_destination_safe(root, dest)
            if dest.exists():
                raise ValueError(f"Destination appeared during copy: {dest}")
        for label, dest in targets.items():
            parents = []
            parent = dest.parent
            while not parent.exists():
                parents.append(parent)
                parent = parent.parent
            for parent in reversed(parents):
                parent.mkdir()
                created_parents.append(parent)
            (stage / label).rename(dest)
            published.append(dest)
        print("Structured runtime installed and verified. Original work remains intact.")
    except BaseException:
        for dest in reversed(published):
            shutil.rmtree(dest)
        for parent in reversed(created_parents):
            try:
                parent.rmdir()
            except OSError:
                pass
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify(root=ROOT):
    targets = locations(root)
    manifest = json.loads((targets["runtime"] / "LOCAL_COPY_MANIFEST.json").read_text(encoding="utf-8"))
    rows = manifest["files"]
    known = set(file_list())
    if {Path(item["path"]) for item in rows} != known or len(rows) != len(known):
        raise ValueError("Manifest differs from the expected runtime file list.")
    for item in rows:
        rel = Path(item["path"])
        label = category(rel)
        if item["category"] != label:
            raise ValueError(f"Unexpected category: {rel}")
        base = plain_file(targets[label], rel)
        alias = plain_file(targets["runtime"], rel)
        if not os.path.samefile(base, alias) or digest(base) != item["sha256"]:
            raise ValueError(f"Changed or missing runtime file: {rel}")
    print(f"Verified {len(rows)} original files and their compatibility links. Saved history is excluded from immutable hashes.")

def python_info(executable, modules):
    if not executable.is_file():
        return None, modules
    probe = ("import importlib.util,json,sys; "
             "print(json.dumps({'version':list(sys.version_info[:2]),"
             "'missing':[n for n in sys.argv[1:] if importlib.util.find_spec(n) is None]}))")
    try:
        command = subprocess.run([str(executable), "-B", "-c", probe, *modules],
                                 capture_output=True, text=True, timeout=30, check=True)
        data = json.loads(command.stdout)
        return tuple(data["version"]), data["missing"]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, modules


def team_pointers(root):
    found = []
    for name in ("assets", "data"):
        path = root / name
        if not path.is_dir():
            continue
        for p in path.rglob("*"):
            if p.is_file() and lfs_pointer(p):
                found.append(p.relative_to(root))
    return found


def port_busy(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def preflight(source, preview_py, mode, verbose=True):
    failures = []
    if not (ROOT / "backend/services/objective6/preview.py").is_file() or not (
        ROOT / "frontend/src/modules/objective6/Objective6Sustainability.jsx").is_file():
        failures.append("Install the existing Objective 6 integration patches first.")
    problems = missing_runtime(source, file_list())
    if problems:
        failures.append(f"Runtime: {len(problems)} missing/invalid files.")
        failures.extend(problems[:12])
    version, missing = python_info(Path(sys.executable), ["openap", "pyarrow", "reportlab", "torch", "transformers", "pandas", "numpy", "scipy", "sklearn", "joblib", "requests", "jsonschema", "pycontrails"])
    if version != (3, 12) or missing:
        failures.append(f"Operations Python 3.12 environment: version={version}, missing={missing}. Use the original working interpreter.")
    backend_py = TEAM_PY if mode == "team" else preview_py
    modules = ["fastapi", "uvicorn", "pydantic"]
    if mode == "team":
        modules += ["dotenv", "pandas", "numpy", "sklearn", "joblib", "xgboost", "torch", "torchvision", "cv2", "tensorflow", "keras", "lightgbm", "librosa", "noisereduce", "transformers", "multipart"]
    version, missing = python_info(backend_py, modules)
    expected = (3, 10) if mode == "team" else (3, 12)
    if version != expected or missing:
        failures.append(f"{mode} backend: {backend_py}\n  expected Python {expected[0]}.{expected[1]}, detected {version}; missing={missing}")
    if mode == "team":
        pointers = team_pointers(ROOT)
        if pointers:
            failures.append(f"Team assets/data: {len(pointers)} Git LFS pointers, not actual data/model files.")
            failures.extend(str(p) for p in pointers[:8])
        for p in ["data/objective2/master_events.csv", "data/objective2/aircraft_cleaned.csv", "data/objective2/narratives_cleaned.csv"]:
            if not (ROOT / p).is_file():
                failures.append(f"Missing team dataset: {p}")
    node = shutil.which("node")
    if not node or not (ROOT / "frontend/node_modules/vite/bin/vite.js").is_file():
        failures.append("Frontend dependencies missing. Install existing team lock with npm ci in frontend.")
    if verbose:
        print(f"Mode: {mode}\nRuntime: {source}\nBackend interpreter: {backend_py}")
        for p in PORTS:
            print(f"Port {p}: {'occupied' if port_busy(p) else 'free'}")
        print("\n".join(failures) if failures else "Preflight checks passed (not a model validation).")
    return failures, backend_py, node


def request_json(url):
    with HTTP.open(url, timeout=5) as response:
        return json.load(response)


def wait_ready(proc, check, seconds, name):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} stopped; inspect logs.")
        try:
            if check():
                print(f"{name}: ready", flush=True)
                return
        except (OSError, ValueError):
            pass
        time.sleep(.8)
    raise RuntimeError(f"{name} readiness timed out; inspect logs.")


def operations_ready():
    data = request_json("http://127.0.0.1:8765/api/data")
    return isinstance(data.get("kpis"), dict) and isinstance(data.get("sim_references"), list) and data.get("engine_present") is True


def backend_ready(mode):
    res = request_json("http://127.0.0.1:8000/api/objective6/status")
    if res.get("status") != "ready" or res.get("engine_detected") is not True:
        return False
    if mode == "team":
        # Successful HTTP response from the actual team health endpoint.
        request_json("http://127.0.0.1:8000/api/health")
    return True


def frontend_ready():
    with HTTP.open(URL, timeout=5) as response:
        return response.status == 200 and b"/@vite/client" in response.read(65536)


def launch(source, preview_py, mode, open_browser=True):
    failures, backend_py, node = preflight(source, preview_py, mode)
    if failures:
        raise ValueError("Preflight failed. No service started.")
    busy = [p for p in PORTS if port_busy(p)]
    if busy:
        raise ValueError(f"Ports busy: {busy}. Stop your old terminals with Ctrl+C. No existing process was stopped.")
    env = dict(os.environ)
    # Ensure the copy uses its own colocated bundle rather than a stale path override.
    env["AEROGUARD_ENGINE_DIR"] = str(source / ENGINE)
    # Keep provider credentials in process memory only; never log them or put them in a command line.
    if not env.get("GROQ_API_KEY", "").strip():
        key = getpass.getpass("Optional GROQ_API_KEY (Enter to skip Copilot live access): ").strip()
        if key:
            env["GROQ_API_KEY"] = key
    logdir = HERE / "logs"
    logdir.mkdir(exist_ok=True)
    processes = []
    with contextlib.ExitStack() as stack:
        try:
            def start(name, args, cwd, child_env):
                log = stack.enter_context((logdir / f"{name}.log").open("wb"))
                proc = subprocess.Popen(args, cwd=cwd, env=child_env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
                processes.append(proc)
                return proc

            op = start("operations", [sys.executable, "-B", "server_v91.py", "--no-browser"], source, env)
            wait_ready(op, operations_ready, 120, "Operations V9.1")
            app = "backend.main:app" if mode == "team" else "backend.services.objective6.preview:app"
            # Keep the team's existing environment intact; only the newly prompted
            # Objective 6 key is restricted to Operations. Never pass a key to Vite.
            backend_env = dict(os.environ)
            child_env = dict(backend_env)
            child_env.pop("GROQ_API_KEY", None)
            api = start("backend", [str(backend_py), "-B", "-m", "uvicorn", app, "--host", "127.0.0.1", "--port", "8000"], ROOT, backend_env)
            wait_ready(api, lambda: backend_ready(mode), 300, "FastAPI")
            front = start("frontend", [node, str(ROOT / "frontend/node_modules/vite/bin/vite.js"), "--host", "127.0.0.1", "--port", "5173", "--strictPort"], ROOT / "frontend", child_env)
            wait_ready(front, frontend_ready, 60, "React/Vite")
            print(f"\nOpen {URL}\n{'Full team backend' if mode == 'team' else 'Objective 6 isolated preview (other objectives not running)'}\nCtrl+C stops only these launched processes. Logs: {logdir}", flush=True)
            if open_browser:
                webbrowser.open(URL)
            while all(p.poll() is None for p in processes):
                time.sleep(1)
            raise RuntimeError("A service has stopped; inspect logs.")
        except KeyboardInterrupt:
            print("\nStopping launched services.")
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes:
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Copy verified local runtime into project, dry run by default.")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--include-history", action="store_true", help="Copy existing local saved simulations. Stop Operations before copying history.")
    sub.add_parser("verify", help="Verify structured immutable runtime files and aliases.")
    for name in ["check", "run"]:
        p = sub.add_parser(name)
        p.add_argument("--mode", choices=["preview", "team"], default="preview")
        p.add_argument("--source", type=Path, default=None, help="Explicit Operations path; otherwise use local copy if present, else Desktop Operations.")
        p.add_argument("--preview-python", type=Path, default=DEFAULT_PREVIEW_PY)
        if name == "run":
            p.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.source, args.apply, args.include_history)
        elif args.command == "verify":
            verify()
        else:
            source = (args.source or (RUNTIME if RUNTIME.is_dir() else DEFAULT_SOURCE)).resolve()
            if args.command == "check":
                return int(bool(preflight(source, args.preview_python, args.mode)[0]))
            launch(source, args.preview_python, args.mode, not args.no_browser)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
