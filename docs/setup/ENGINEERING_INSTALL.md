# Engineering Studio setup

## Windows quick start

From the repository root, run:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\install-engineering.ps1
powershell.exe -ExecutionPolicy Bypass -File .\scripts\start-engineering.ps1
```

Open `http://127.0.0.1:5173/studio/design`.

The installer initializes the pinned Sculta submodule, builds its CLI with Rust,
installs the Python 3.10 engineering and knowledge API dependencies, installs
the frontend dependencies, installs or locates FreeCAD, downloads and verifies
Gmsh, installs CalculiX, creates local environment files from the checked-in
examples, and writes the discovered executable paths into the local
orchestration `.env`. It uses `%LOCALAPPDATA%\AeroGuard\engineering-tools` for
downloaded engineering tools. Python, Node.js, Rust, and the Sculta Windows
build toolchain are installed through `winget` when they are missing.
When `LLM_PROVIDER=ollama`, it also installs Ollama if needed, starts its local
service, and downloads the configured model. Pass `-SkipLocalModelDownload` to
defer the model download.

The first setup requires an internet connection and enough disk space for the
Python packages and engineering downloads. The Visual Studio C++ Build Tools
workload is needed to compile Sculta on Windows. The installer does not overwrite
existing `.env` files; it updates only tool path settings after locating the
tools. Keep provider keys and other machine-specific values in those ignored
local `.env` files.

If the included orchestrator database snapshot is present and the local
`data\orchestrator.db` does not exist, setup restores that snapshot as the
initial local database. Existing local databases are left intact.

## Solver notes

Sculta generates the canonical STEP and GLB geometry. FreeCAD, Gmsh, and
CalculiX are installed and configured for CAD, meshing, and structural solver
operations. OpenFOAM requires WSL 2, an Ubuntu distribution, and a local
OpenFOAM package; these host-level components are not installed by this script.
When present, the installer discovers the WSL distribution and OpenFOAM startup
file and configures them automatically. The official OpenFOAM Windows path uses
WSL 2 with Ubuntu ([installation guide](https://openfoam.org/download/windows/)).

Gmsh is downloaded from its [official Windows binary archive](https://gmsh.info/bin/Windows/)
and checked against the adjacent SHA-256 file. Sculta is a pinned submodule so
Git preserves the exact source revision and its GPL license text.

Use `-SkipFreeCAD` when only Sculta-based geometry, Gmsh, and CalculiX are
needed. Use `-PlanOnly` to inspect the install actions without changing the
machine or repository files.
