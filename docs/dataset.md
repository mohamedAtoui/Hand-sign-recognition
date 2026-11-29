# Dataset and evaluation

The original repository points to
[ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet).
Obtain it through the dataset provider and check its current terms before use.
Images are not bundled or downloaded automatically.

The new loader accepts any supported image dataset arranged into explicit
`train`, `validation`, and `test` class directories. It does not assume that the
original model's classes were A–Z or that its label order matches a new dataset.

Split by person/session before creating folders. Randomly separating adjacent
frames or near-identical images can exaggerate recognition accuracy. The loader
only checks exact file hashes and label consistency, not visual similarity or
identity. Keep a dataset card recording collection, permissions, people, session
IDs, class counts, and known gaps.

Validation monitors training. The test partition is used once for the final
report, after the saved model has been reloaded. Avoid repeatedly tuning against
test results. The report includes class counts through its manifest, raw test
predictions, confusion matrix, and per-class recall.

This CNN sees a single resized frame. Motion-dependent signs, unfamiliar camera
views, skin tones, backgrounds, and occlusions need separate evaluation. A high
score on a curated alphabet dataset does not establish real conversation or
complete sign-language recognition.
