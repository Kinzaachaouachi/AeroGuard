# Objective 6 — structured local scientific runtime (Windows)

This is a strictly additive installation for the already working React/FastAPI
integration. The application, router, existing colleague modules, lockfiles and
scientific engine source are not rewritten.

## Project layout

- `backend/services/objective6/operations_v91/`: unchanged V9.1 and SO5-B source/configuration.
- `assets/models/objective6/operations_v91/`: neural weights, tokenizer, model metadata and numeric retrieval indexes.
- `data/objective6/operations_v91/`: application datasets, corpus and original environmental data/figures.
- `research/objective6/operations_v91/`: supplied original experiment evidence and validation artifacts. Original notebooks are a separate research deliverable, not installed by this script.
- `tests/objective6/.standalone_v91/`: original standalone scientific test scripts, intentionally outside the common pytest discovery. Execute them from their generated runtime path.
- `tests/objective6/test_bridge.py` and `test_local_setup.py`: focused isolated API and local setup regression tests.
- `backend/services/objective6/.runtime_v91/`: generated compatibility view of the preceding folders. Each immutable scientific file is a hard link to its newly copied canonical project file on the same filesystem. The original external Operations folder is never linked or altered. There is no second physical copy of the 1 GB embedding checkpoint inside the project. All original relative paths, production code and scientific configuration are preserved. Runtime history and generated reports are private and local.
- `START_AEROGUARD.cmd`: single local launcher.

The new scientific directories are initially Git-ignored, including source
copies, until the team reviews assets, credentials, licenses and repository size.
Do not force-add these folders or publish private runtime files.
The launcher, setup scripts and tests are ordinary new source files.
No shared Git policy was changed. The compatibility view is not a relocatable
Git artifact; the local setup creates it on each PC from a real complete
Operations installation. Later, after review, publish canonical source/assets
using the team's chosen Git/Git LFS/artifact strategy and establish reproducible
Python 3.12 installation. Do not commit the generated view.

## 1. Install additions from the extracted package

PowerShell, from the extracted package directory:

    py -3.12 -B install_structure.py "$HOME\Desktop\AeroGuard_Integration"
    py -3.12 -B install_structure.py "$HOME\Desktop\AeroGuard_Integration" --apply

First command is dry run. The second adds only new named files, refuses all
conflicts before any writes and never replaces files. If a previous installer
was used, leave its files intact; this package does not remove them.

## 2. Verify runtime sources and team prerequisites

    cd "$HOME\Desktop\AeroGuard_Integration"
    py -3.12 -B backend/services/objective6/local_setup.py prepare
    py -3.12 -B backend/services/objective6/local_setup.py check --mode team

No files are changed. The first checks the known local Operations package
(using the original SO5B release manifest and V9.1 release files). The second
checks the existing team .venv (Python 3.10) and real runtime assets, in addition
to the known Operations Python 3.12 installation and frontend.
The actual supplied integration ZIP contained 95 Git LFS pointers in assets/data.
If those remain in your real working copy, ask the team for actual LFS assets or
use authorized `git lfs pull` from the original checkout. Never replace with
fabricated data, and do not change team dependency pins.
The isolated preview check is:

    py -3.12 -B backend/services/objective6/local_setup.py check --mode preview

## 3. Copy (after dry run succeeds)

Stop all existing manual service terminals with Ctrl+C before switching to the
new launcher. If preserving the local saved simulations, select the command below
with --include-history after stopping Operations.

    py -3.12 -B backend/services/objective6/local_setup.py prepare --apply --include-history
    py -3.12 -B backend/services/objective6/local_setup.py verify

If you do not want to copy private history, omit --include-history.
Original history remains in the original Operations installation regardless.
Only explicit known source files are copied. No .env, virtual environments,
caches or newly generated reports are copied. The copy is staged, SHA-256
verified, then published into new Objective 6-only directories. It refuses
existing destination folders. Keep the original source. Use an NTFS Windows
volume supporting local hard links and allow about 1.2 GB free space (based
on actual source sizes). If any file or link fails, the script cleans up the
staging directory and leaves the existing project unchanged.

## 4. Start and test

Double-click START_AEROGUARD.cmd; select P for isolated preview, T for full
team backend. T requires the supported Python 3.10 environment and actual
team assets; not verified with this package.

    py -3.12 -B backend/services/objective6/local_setup.py run --mode preview

Operations remains Python 3.12; FastAPI preview uses the existing separate
Desktop/AeroGuard_Objective6_venv; full team mode uses existing .venv.
All services bind to loopback on the same existing ports (8765, 8000, 5173).
No package installations, no environment edits. The script refuses busy ports.
The optional Groq key is entered privately and stays in process memory; do not
share it. Live provider access is not guaranteed by key presence.
The isolated preview runs only Objective 6; the shared health indicator may
remain unavailable. Ctrl+C stops only services started by the launcher.

## Focused commands

From repository root:

    py -3.12 -B -m unittest discover -s tests/objective6 -p test_*.py -v
    py -3.12 -B backend/services/objective6/.runtime_v91/test_simulation_v91.py

From frontend:

    node --test src/modules/objective6/*.test.js

Actual Windows launch, full model assets, full team regression and a clean team
installation remain to be validated. The preparation checks included 12 local
layout tests and 7 API fixture tests on the supplied current project source,
17 native Objective 6 frontend tests, and 4 original V9.1 tests plus 19 legacy
interface assertions after building a compatibility view of the available core
scientific files. Full SO5-B models are on the user's own PC, not in this ZIP.
