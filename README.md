# Neonatal pose estimation reliability

Analysis code accompanying a secondary study investigating
visual evidence dependence, confidence miscalibration,
annotation disagreement, and selective prediction in
neonatal pose estimation.

## Dataset

NatalNICU v1.0.0

DOI: https://doi.org/10.13026/2wx5-1557

Dataset access:
https://physionet.org/content/face-blurred-neonatal-image/1.0.0/

Researchers must obtain their own authorized access and comply
with the applicable PhysioNet Data Use Agreement.

Restricted images, annotations, participant identifiers,
patient-level predictions, split membership files, and trained
checkpoints are not distributed in this repository.

## Repository structure

- Scripts/: data, model training, inference and execution modules
- Notebooks/NatalNICU_Analysis.ipynb: research analysis workflow
- requirements.txt: recorded software versions
- environment.json: original computing environment
- EXECUTION_GUIDE.md: execution sequence and prerequisites

## Computing environment

The original analysis was conducted using Python 3.11.18,
PyTorch and the Apple Metal Performance Shaders (MPS) backend.

Recorded package versions describe the original environment.
Several notebook cells explicitly require an available MPS backend.
The workflow as supplied is intended for an Apple Silicon Mac with
working PyTorch MPS support; CPU-only and CUDA execution are not supported
by the unchanged notebook. Compatibility with other operating systems,
hardware and dependency versions has not been established. A fresh
environment installation has not yet been verified.

## Reproducibility

The notebook is provided without stored execution outputs.

The workflow uses patient-disjoint outer validation and
development-only cross-fitting. It includes backbone training,
controlled masking, calibration, independent annotation
evaluation, selective prediction and publication outputs.

The primary H5 superiority criterion was not met.
Secondary multiplicity families are exploratory.

The original workflow required substantial model training.
The notebook includes historical result checks with fixed numerical
reference values and integrity fingerprints. A fresh training run may
stop at these checks if its outputs differ from the original analysis.
Do not disable the checks or overwrite expected values simply to obtain a
passing result. Exact numerical reproducibility across hardware or
training runs is not guaranteed.

Run cells interactively, not using Run All. STEP 02-B must be executed
twice: first in synthetic mode before STEP 02-C and STEP 02-D, and again
in LOCAL mode before the two STEP 02-E cells, only after confirming the
applicable data-use and institutional requirements. Follow the execution
guide for the exact settings and order.

## Reproduction status

This source-only package preserves the analysis workflow
used to generate the reported research results.

The notebook has undergone source-level syntax and selected dependency
checks. The local training module was also reconstructed statically
from the recorded STEP 02-F source and compared byte-for-byte with the
included module. These are source-level checks only; a clean environment
installation and a complete clean-environment rerun have not been
independently verified.

See EXECUTION_GUIDE.md for setup instructions, execution
order and known reproducibility limitations.

## Data access and restrictions

Data Use Agreement:

https://physionet.org/content/face-blurred-neonatal-image/view-dua/1.0.0/

Access to this source code does not provide access to
the underlying credentialed dataset.

Dataset access and use remain subject to the applicable
PhysioNet terms and institutional requirements.

## Code license

The original code and accompanying documentation in this repository are
provided under the MIT License (see [LICENSE](LICENSE)). Third-party
software and pretrained weights remain subject to their respective license
terms. The MIT License does not grant access to, or any rights to redistribute,
the credentialed NatalNICU dataset or restricted artifacts derived from it.
Users must obtain their own authorized dataset access and comply with the
applicable PhysioNet terms and institutional requirements.
