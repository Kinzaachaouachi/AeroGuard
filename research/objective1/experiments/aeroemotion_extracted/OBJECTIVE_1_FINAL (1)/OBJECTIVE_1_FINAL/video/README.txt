VIDEO BRANCH — FUSION-READY EXPORT

Contents:
- video_oof_predictions.csv: one held-out prediction per recording
- vgg16_fold0_best.pth through vgg16_fold4_best.pth: selected fold checkpoints
- video_manifest.csv: recording metadata
- face_crop_manifest.csv: sampled face-frame metadata
- video_decode_audit.csv: video decoding audit
- face_detection_audit.csv: face detection audit
- folds.json: actor-independent fold assignments
- video_metrics.json: held-out evaluation metrics

Evaluation:
1,440 recordings, 24 actors, 8 expression classes.
Pooled actor-independent test accuracy: 51.25%.
Pooled actor-independent test macro-F1: 49.84%.

This branch is ready for later multimodal fusion after cross-modal ID alignment.
RAVDESS uses acted expressions; these predictions are not validated pilot-state measurements.
