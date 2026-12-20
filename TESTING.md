# Local verification

Tested on Windows with Python 3.12.14, Streamlit 1.55.0, scikit-learn 1.8.0, TensorFlow 2.22.0 and Keras 3.16.0. The original export records Python 3.12.16.

## Automated checks

- `.\.venv\Scripts\python.exe -m pytest -q --tb=short` completed with **30 passed in 86.34 seconds**.
- `.\run_windows.bat --check` reported no broken requirements using the prepared virtual environment.
- All 27 extracted files matched their ZIP entries byte for byte during inspection.

The suite covers all ten page entry points, group selectors, map layers, presets, model comparison, interactive network inference, guided demo controls, history, CSV preparation, missing files and invalid inputs. It checks feature order, values and dtype against the exported predict.py, compares forest scores and sensitivity with that script, and compares network scores and intermediate layer dimensions with the saved Keras model and fitted scaler.

## Holdout verification

Scored all 499,188 August trips with the saved tuned forest. Predictions at the original 0.50 threshold reproduced the confusion matrix exactly.

| Recorded rider | Predicted Casual | Predicted Member |
| --- | ---: | ---: |
| Casual | 82,822 | 126,990 |
| Member | 50,706 | 238,670 |

Accuracy (64.40%), macro F1 (0.6056) and ROC-AUC (0.6753) agreed with august_metrics.csv within the numeric test tolerance. This check uses the frozen model. It does not fit or tune anything on August.

## Browser review

Inspected the overview in Chrome at 100%, 200% and 300% zoom, verified navigation, rendered the neural schematic, checked station markers on a dark Chicago map and ran a live Sunday electric bike prediction. The 35-minute ride at 14:00 returned Casual with a 37.01% Member score. These are uncalibrated model outputs.

Responsive checks used desktop browser zoom. No physical phone was tested. AppTest checks download controls and CSV generation. The browser save dialog, a full 1.5-million-row download and a clean installation on a second computer were not exercised.
