# Masked Face Verification Using CNN and Geometric-Iris Fusion

[![IEEE ICICML 2025](https://img.shields.io/badge/IEEE-ICICML%202025-00629B?style=flat-square)](https://doi.org/10.1109/ICICML67980.2025.11333472)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square)

Research implementation accompanying an IEEE conference paper on **pairwise masked face verification** using multiple feature modalities and logistic regression fusion. The research examines the effect of partial facial occlusion on verification performance; it is not a general-purpose face identification or surveillance service.

## Research approach

The implementation combines four signals: CNN embedding similarity, geometric eye-region similarity, Mahalanobis distance and local texture similarity. A fixed logistic model combines the signals for a match/no-match prediction.

```mermaid
flowchart TD
    A[Paired research inputs] --> B[Eye-region feature extraction]
    B --> C[CNN embedding similarity]
    B --> D[Geometric similarity]
    B --> E[Mahalanobis distance]
    B --> F[LBP texture similarity]
    C --> G[Logistic regression fusion]
    D --> G
    E --> G
    F --> G
    G --> H[Pairwise verification result]
```

The original code uses MobileNetV2, MediaPipe Face Mesh, OpenCV, SciPy and scikit-image. The included NPZ file contains aggregate geometric statistics used for the distance computation.

## Repository contents

| File | Purpose |
|---|---|
| `masked_eye_id.py` | Original feature extraction and pairwise verification script |
| `mahalanobis_model_full_500.npz` | Original fitted geometric statistics: mean, standard deviation and inverse covariance |
| `requirements.txt` | Inferred direct dependencies, not a tested environment lockfile |
| `docs/REPRODUCIBILITY.md` | Environment and evaluation provenance |
| `docs/LIMITATIONS.md` | Methodological and implementation limitations |
| `CITATION.cff` | Research citation metadata |

## Reported research results

The published paper reports the following figures for its experimental comparison. These are historical research results, not performance measured anew on this repository snapshot.

| Metric | CNN-only | Proposed fusion |
|---|---:|---:|
| Accuracy | 84.8% | 98.6% |
| AUC | 0.98 | 1.000 |
| Equal error rate | 7.5% | 1.45% |

The supplied final manuscript describes a larger evaluation involving 15,000 CelebA pairs and 2,000 Caltech 10K pairs, as well as a separate 200-pair experiment. Full experimental inputs and analysis workbooks are not distributed here. The published numbers should not be interpreted as validation on unrelated populations, unconstrained deployment settings or independently reproduced benchmarks.

## Reproducibility

The original inference script and its original 500-sample NPZ file are retained without modification. The script expects local input paths, a compatible legacy MediaPipe Face Mesh API, a TensorFlow/MobileNetV2 environment and the supplied NPZ artifact. This is a historical research implementation, not a packaged production application. See [reproducibility notes](docs/REPRODUCIBILITY.md) and [limitations](docs/LIMITATIONS.md).

## Publication

**Masked Face Verification Using CNN and Geometric-Iris Fusion Techniques**  
Aryan Paode and Minirani Sreedharan.  
2025 4th International Conference on Image Processing, Computer Vision and Machine Learning (ICICML), IEEE. Added to IEEE Xplore in January 2026.

DOI: [10.1109/ICICML67980.2025.11333472](https://doi.org/10.1109/ICICML67980.2025.11333472)

## Responsible use

For consent-based research with appropriately authorized inputs. Do not use the prototype for unauthorized identification, public monitoring or high-stakes authentication. Do not publish facial images, participant identifiers, per-person feature records or private test workbooks. Obtain contributor approval and check dataset and model terms before distributing additional artifacts.

This documentation update does not grant a new software license.
