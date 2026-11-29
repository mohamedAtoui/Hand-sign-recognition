# Legacy graph — incomplete

`saved_model.pb` is retained from the original project. Its required
`variables/variables` checkpoint is absent, so it is not a usable SavedModel.
See [the verified load failure](../docs/legacy-model.md).

The original note links to
[ASL Alphabet on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet).
That link does not recover the missing weights or establish the original label
mapping. Use the documented training pipeline to create a new complete model.
