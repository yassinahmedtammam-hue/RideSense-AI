# RideSense AI • experiment summary

- **Data** • 998,424 eligible development trips and 499,188 August test trips.
- **Validation** • Forest (tuned) ranked first with mean macro F1 of 0.5978. The deep network reached 0.5909 macro F1 and 63.45% accuracy in forward validation.
- **August performance** • Accuracy 64.40%, macro F1 0.6056, ROC-AUC 0.6753.
- **Baseline comparison** • The selected model met the goal of beating the majority classifier on both measures. Accuracy changed by +6.43 percentage points and macro F1 by +0.2386.
- **Errors** • Casual had lower recall. The model mislabeled 126,990 casual trips as members and 50,706 member trips as casual.
- **Interpretation** • Shuffling minutes produced the largest average decline in development macro F1. This measures reliance on the input, without proving cause.
- **Limitations** • Summer-only data, overlapping travel patterns and missing rider IDs limit generalization. The model uses completed trips and produces uncalibrated scores.
