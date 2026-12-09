# Reproducibility notes

## Provenance

The original `masked_eye_id.py` and `mahalanobis_model_full_500.npz` are byte-for-byte identical to the corresponding files in the supplied larger research archive. The original implementation and fitted artifact are unchanged by this documentation update.

The NPZ archive was inspected without enabling pickle loading. It contains arrays `mean` (9,), `std` (9,) and `inv_cov` (9,9). All arrays are finite and the standard deviations are positive. These checks verify the file structure only, not its calibration or accuracy.

## Environment

The original script imports OpenCV, NumPy, MediaPipe, TensorFlow/Keras, SciPy, scikit-image and scikit-learn. The original dependency versions and exact training environment were not supplied. The dependency inventory is intentionally unpinned rather than claiming a verified environment. In particular, the script uses the legacy MediaPipe `solutions.face_mesh` interface and GUI-based OpenCV display functions.

The script contains placeholder paths for local images and assumes the NPZ file is available in the working directory. The research archive includes several other fitted models, analysis scripts and test workbooks; these are not included in this public documentation package.

## Historical evaluation

The supplied final manuscript identifies CelebA and Caltech 10K subsets and reports a large paired evaluation plus a 200-pair experiment. The IEEE abstract reports 98.6% accuracy, 1.000 AUC and 1.45% EER for the fusion model. See the DOI for the authoritative publication. Test imagery, private data and complete experiment provenance are not available for independent reproduction here.

The local archive contains multiple analysis variants: some estimate and evaluate on the same rows, while others use five-fold cross-validation with scaling before the folds. These are distinct protocols and must not be combined into one claimed reproduction. The relationship between the final reported metrics, the particular scripts and the fixed inference coefficients needs to be established from original experiment records.

## Future research release

Before sharing additional materials, confirm dataset permissions, contributor approval and privacy safeguards. Share aggregate non-identifying metrics and a documented evaluation protocol where permitted, rather than raw images, individual feature vectors or participant-linked spreadsheets.
