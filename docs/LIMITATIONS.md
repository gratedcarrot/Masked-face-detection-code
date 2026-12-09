# Known limitations and follow-up work

Static inspection of the original research snapshot; no new face-image processing or performance benchmark was performed.

- This is pairwise verification research, not a general identity lookup system. Reported evaluation metrics do not establish field performance, fairness or suitability for high-stakes decisions.
- The original script contains placeholder image paths and assumes graphical OpenCV display support; it is not a packaged application.
- In the current implementation, a failure to load the geometric model sets the Mahalanobis value to a sentinel and continues to classification. This makes failure handling unsuitable for a trustworthy application. Invalid input and feature extraction failures require explicit handling before any production consideration.
- The code calls MobileNetV2 preprocessing on OpenCV crops; the precise preprocessing conventions and calibration should be reconciled with the original experimental pipeline.
- The local archive contains logistic regression fitting and ROC/DET scripts with varying thresholds, scaling and evaluation protocols. Some fit and evaluate on the same observations; others scale the full feature matrix before cross-validation. Such practices can make an evaluation optimistic. The published experiment should not be inferred from any one script without provenance checks.
- Subject-level independence between training and test data, full dataset licensing and the correspondence between historical coefficients and the reported experiments have not been independently verified.
- Raw participant data and per-person feature archives are deliberately not released in this package.

Keep the original research commit intact. Document any future methodology changes separately and do not claim improved results without a newly validated evaluation.
