# Objective 4 backend module

Objective 4 loads the trained image, audio-classifier, audio-autoencoder, and late-fusion state dictionaries from `assets/models/objective4/`. The source research notebooks are preserved under `research/objective4/notebooks/`. `Objective4ModelLoader` is constructed in the FastAPI lifespan and loads weights lazily on the first analysis job.

The image model is a 7-output ResNet-18 with ImageNet normalization at 224×224; its outputs are independent sigmoid scores. The audio model uses 3-second windows at 1.5-second hops, 16 kHz mono audio, 64-bin mel spectrograms (`n_fft=1024`, `hop_length=512`), per-window standardization, the 7 engine classes, and the per-class reconstruction thresholds from `AudioModality.ipynb`. The fusion checkpoint follows the current notebook architecture and is strictly checked against its 23-output head.

The `/api/objective4/analyze` endpoint accepts a multipart `video` upload and returns an asynchronous job. Completed results include image observations, per-window audio estimates, and explicitly unvalidated fusion logits. The fusion notebook currently uses a set-derived class order and shows synthetic training inputs/targets; its outputs are not labelled or maintenance findings. See `docs/integration/student-module-contract.md` for module ownership guidance.
