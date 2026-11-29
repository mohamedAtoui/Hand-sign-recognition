# Original-model audit

The repository contains `model/saved_model.pb` (178,975 bytes) but no
`model/variables/` directory. SHA-256:

```
75040ea17c5af03cef2fa6a03f529509e8d35c97e3cefb40956fa5d43326fd43
```

Actual load attempt, using TensorFlow 2.16.2 and Python 3.11 on macOS:

```python
import tensorflow as tf
tf.saved_model.load("model")
```

The call fails with:

```text
FileNotFoundError: Unsuccessful TensorSliceReader constructor:
Failed to find any matching files for model/variables/variables
```

A graph alone cannot reconstruct learned variable values. The original class
mapping, preprocessing, dataset split, and measured accuracy are not established.
The graph is preserved unchanged for provenance; the replacement pipeline does
not silently treat it as a working pretrained classifier.

The new pipeline saves a complete native Keras checkpoint and reloads it before
evaluating the test set. Its tests verify a clean save/load/predict round trip.
A separate [ASL-MNIST experiment](../results/asl-mnist-small/README.md) now
provides measured results and a complete replacement checkpoint. It does not
restore or validate the original graph.
