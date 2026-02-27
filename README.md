Cat vs Dog Classifier

Quick usage

- CLI prediction (uses `cat_dog_model.h5`):

  ```bash
  python predict_local.py path/to/image.jpg
  ```

  Options:
  - `--positive-label dog|cat` — specify which class the model's single/sigmoid output represents. Default is auto-detected from `prediction_history.json` or `dog`.
  - `--threshold FLOAT` — decision threshold for Dog (default 0.5).

- Streamlit app:

  ```bash
  streamlit run app.py
  ```

  The app automatically detects whether the model's output corresponds to Dog or Cat using saved history, and provides a "Flip output mapping" checkbox in the sidebar if results appear inverted.

Notes

- If your model was trained with `ImageDataGenerator.flow_from_directory(..., class_mode='binary')`, check which folder (`cat` vs `dog`) was assigned class 0/1. If results are inverted, either use `--positive-label cat` (CLI) or toggle "Flip output mapping" in the Streamlit sidebar.
- Predictions and mapping are saved to `prediction_history.json` which includes `meta.output_is_dog` when available.

If you want, I can also:
- add a small example image folder and quick tests, or
- update `app.py` to show the current detected mapping prominently. Please tell me which.