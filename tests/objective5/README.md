# Objective 5 tests

Run the module tests from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\objective5 -q
```

The tests cover API validation/response shapes, fusion calibration, CSV parsing,
sensor preprocessing, and image-mask localization. Model-loading smoke tests
require the Objective 5 model assets and TensorFlow runtime.
