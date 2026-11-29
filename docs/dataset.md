# Dataset and evaluation

The original repository points to
[ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet).
Obtain it through the dataset provider and check its current terms before use.
That dataset is not bundled. The optional `handsigns.prepare_mnist` command
uses a different public dataset: a pinned Voxel51 mirror of Sign Language MNIST.
Its 24 ground-truth letters exclude J and Z. The mirror reports the original
images as CC0; its packaging is MIT. The single included example retains its
source ID and file hash in `results/asl-mnist-small/example.json`.

The published small experiment selects 40 training and 10 validation images per
class from official training data, plus 20 official test images per class, with
seed 7. Selection is written before downloads and checked for exact duplicates
before any fit. Signer/session IDs are absent, and augmented captures may overlap
across partitions. This is not a signer-disjoint evaluation; see the
[experiment report](../results/asl-mnist-small/README.md).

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
predictions, confusion matrix, and per-class precision, recall, F1, and support.

This CNN sees a single resized frame. Motion-dependent signs, unfamiliar camera
views, skin tones, backgrounds, and occlusions need separate evaluation. A high
score on a curated alphabet dataset does not establish real conversation or
complete sign-language recognition.
