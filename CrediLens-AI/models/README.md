# Models

`credilens_model.joblib` is the trained demo bundle (selected pipeline, comparison results, held-out
test predictions, reference sample used for explanations). `model_info.json` records when and with
which library versions it was trained.

- Regenerate it with `python train_model.py` from the project root (takes a few seconds).
- If the file is missing, corrupt, or was saved with a different scikit-learn version, the app
  retrains the demo model automatically on first load, so it never starts without a model.
- Model files are pickles. Only load files you created yourself.
