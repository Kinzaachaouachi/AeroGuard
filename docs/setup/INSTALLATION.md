# Installation and runtime configuration

The checked dependency set targets Python 3.10 on Windows CPU and Node 20.19+
or 22.12+. CUDA, Linux, and macOS installs are not validated. Install Python
requirements from the repository root; the root `requirements.txt` includes
Objective 4's audio preprocessing dependency and Objective 5's Windows
TensorFlow Intel, Keras, LightGBM, and dill dependencies. TensorFlow's
compatible NumPy and protobuf versions are pinned in `constraints.txt`, and
the rest of the backend must be regression-tested after that dependency change.
The combined CPU PyTorch and TensorFlow installs are large: the earlier
4.85 GiB free-space check in this workspace was not enough to complete the
full install. Leave at least 6 GiB free before installing, in addition to
space used by the checkout and LFS assets. If pip reports `Errno 28`, recreate
the virtual environment after freeing space rather than reusing a partial one.

Retrieve required runtime Git LFS assets before model tests. Runtime bundles
under `assets/models/objective1-5/`, plus datasets under `data/objective2-3/`
and `data/objective5/`, are needed for the corresponding objectives. Objective
4's inference checkpoints are under `assets/models/objective4/`; its research
notebooks are kept separately under `research/objective4/notebooks/`. To fetch
only Objective 4 checkpoints, run this from the repository root:

```powershell
git lfs pull --include="assets/models/objective4/**"
```

The large source archives and unused Objective 5 U-Net file are not needed for
Objective 5 inference.

From the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
Set-Location frontend
npm.cmd ci
```

In one PowerShell terminal from the repository root, start the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In a second terminal:

```powershell
Set-Location frontend
npm.cmd run dev
```

Open the Vite URL (normally `http://localhost:5173`). The Vite development
server proxies `/api` requests to the backend on `127.0.0.1:8000`, so the UI
also works when opened from another device using the host machine's LAN address.
Check `/api/health` and `/api/objective5/status` through the same Vite origin;
the backend API docs are available at `http://localhost:8000/docs` on the host.

Objective 1 WavLM may additionally need a local Hugging Face cache or explicit
opt-in network download. Objective 2 NB04 is opt-in and uses its packaged
checkpoint/tokenizer. Groq is optional and needs a private provider key in
`.env`; never print or commit `.env` values.

## Objective 5 inputs and checks

Objective 5 accepts one supported engine image, one UTF-8 sensor CSV/pasted
CSV, or both. Sensor data must contain `motor_id`, `time_cycle`, three
`operational_setting_*` columns and the 21 `sensor_*` columns, with at least
40 valid cycles for one engine. The included
`data/objective5/sensor_demo_40_cycles_synthetic.csv` exercises the workflow
only; its output is not ground truth. The three supplied images in
`data/objective5/image_samples/` are available for manually exercising the
image workflow; they are not a verified validation set.

After both servers are running, open the application, select **Engine Health
Assistant**, check that its status reports all model assets and dependencies
available, then provide one or both inputs and submit. You can try
`image_samples/anomalie.png` or `image_samples/normale.png`, and upload
`sensor_demo_40_cycles_synthetic.csv` to exercise the sensor path. The UI shows
the actual inference response, decision threshold, optional remaining-life
estimate and image contour. Do not treat demo outputs as verified ground truth.
If `/status` lists missing assets/dependencies, inference is not available;
restore the listed files or install the declared requirements first.

## Objective 4 inputs and checks

Objective 4 accepts one recorded aircraft video in MP4, MOV, MKV, AVI, or M4V
format, up to 250 MB. Select **Airplane A & B Checks**, choose the video, review
the preview, and submit it. The API queues analysis at
`POST /api/objective4/analyze`; the page polls the job and displays visual and
audio observations when it completes. Its four checkpoints must be present
under `assets/models/objective4/`. Fusion scores are experimental and
unvalidated; all output requires qualified maintenance review.

Run its checkpoint and preprocessing tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests\objective4
```

Run backend tests from the repository root using `python -m pytest -v` and
frontend tests from `frontend/` using `npm.cmd test`; build the UI using
`npm.cmd run build`. For the complete Windows testing sequence, see the root
README.
