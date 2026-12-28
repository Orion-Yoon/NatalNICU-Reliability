# Execution guide

## Prerequisites

1. Obtain authorized access to NatalNICU v1.0.0.
2. Review the applicable data use and institutional requirements.
3. Create an isolated Python environment.
4. Install the dependencies recorded in requirements.txt.
5. Review the notebook's ROOT and raw dataset path definitions.
6. Prepare the local directory structure required by the notebook.

The original local project directory was:

    ~/Projects/NatalNICU/

The workflow expects locally generated protocol, data, model,
results and publication directories. These generated artifacts
must not be added to a public repository.

## Important configuration review

Inspect research-specific confirmations, local paths,
pretrained weight requirements and installation commands
before execution.

A previous investigator's affirmative configuration settings
do not establish authorization or approval for another user.

Do not bypass fingerprint or data integrity checks merely to
force execution to succeed.

## Execution sequence

Execute the cells interactively in the listed order, with the mandatory
STEP 02-B rerun described below. Do not use Run All. The table enumerates
the 43 code cells, not the initial Markdown cell. Start from a separate,
clean project workspace rather than overwriting an existing research run.

Complete the initial local directory and authorized data
setup before STEP 00-B. The original STEP 00-A interactive
environment setup is not contained in this notebook.

| Order | Step | Purpose |
|---:|---|---|
| 1 | 00-B | Retained Unchanged |
| 2 | 00-C | Retained Unchanged |
| 3 | 00-D | Retained Unchanged |
| 4 | 00-E | Retained Unchanged |
| 5 | 00-F | Retained Unchanged |
| 6 | 00-G | Retained Unchanged |
| 7 | 00-H | Retained Unchanged |
| 8 | 00-I | Retained Unchanged |
| 9 | 01-A | Retained Unchanged |
| 10 | 01-B | Retained Unchanged |
| 11 | 01-C | Retained Unchanged |
| 12 | 01-D | Retained Unchanged |
| 13 | 01-E | Retained Unchanged |
| 14 | 01-F1 | Retained Unchanged |
| 15 | 01-F2 | Retained Unchanged |
| 16 | 02-A | Retained Unchanged |
| 17 | 02-B | Synthetic manifest (first run; both flags False) |
| 18 | 02-C | Retained Unchanged |
| 19 | 02-D | Synthetic inference validation |
| 17 (rerun) | 02-B | LOCAL manifest after independent authorization and institutional/security confirmation |
| 20 | 02-E | Restored Pre Failure Prefix |
| 21 | 02-E | Retained Unchanged |
| 22 | 02-F | Retained Unchanged |
| 23 | 03-A | Explicit User Confirmation Required |
| 24 | 03-B | Retained Unchanged |
| 25 | 03-C1 | Retained Unchanged |
| 26 | 03-C2 | Retained Unchanged |
| 27 | 04-A | Retained Unchanged |
| 28 | 04-B | Retained Unchanged |
| 29 | 05-A | Retained Unchanged |
| 30 | 06-A | Retained Unchanged |
| 31 | 06-B | Retained Unchanged |
| 32 | 07-A | Retained Unchanged |
| 33 | 07-B | Retained Unchanged |
| 34 | 07-C | Retained Unchanged |
| 35 | 08-A | Retained Unchanged |
| 36 | 08-B | Retained Unchanged |
| 37 | 09-A | Retained Unchanged |
| 38 | 09-A2 | Retained Unchanged |
| 39 | 09-A3 | Retained Unchanged |
| 40 | 09-B1 | Figure 1 And 2 Prefix Only |
| 41 | 09-B1 | Final Figure 3 Implementation |
| 42 | 09-B2 | Table Generation |
| 43 | 09-B2 | Final Word Export |

## Mandatory STEP 02-B rerun

1. Run STEP 02-B with its distributed defaults:

   ```python
   USE_RESTRICTED_METADATA = False
   LOCAL_ETHICS_AND_SECURITY_CONFIRMED = False
   ```

   This creates the synthetic manifest in
   `Results/Audit/STEP_02B_Synthetic/`.
2. Run STEP 02-C and STEP 02-D in order to complete the synthetic
   training and inference checks.
3. Return to the same STEP 02-B cell. Only if you have obtained your own
   authorized access and confirmed the applicable ethics, institutional
   and security requirements, set these two flags in your local working
   notebook:

   ```python
   USE_RESTRICTED_METADATA = True
   LOCAL_ETHICS_AND_SECURITY_CONFIRMED = True
   ```

   Rerun STEP 02-B and verify that
   `Data/Processed/Training_Manifest_Local/Manifest_Summary.json`
   reports LOCAL mode, PASS and actual_manifest_ready=true.
   If the requirements have not been met, stop before local processing.
4. Continue with both STEP 02-E cells, followed by STEP 02-F. Do not
   rerun STEP 02-C or STEP 02-D in place of the local manifest step.
5. In STEP 03-A, enter `CONFIRM` only if the applicable requirements
   have actually been satisfied. Preserve the distributed defaults in
   the public source; never publish the local working notebook or its
   execution outputs.

## Implementation revisions

STEP 02-E retains the complete top-level statements before
the recorded historical failure, followed immediately by
the corrected implementation.

Static inspection confirms that the prefix defines all five
identified prerequisite variables. Runtime independence
and complete clean execution remain unverified.

The STEP 03-A confirmation must be supplied by each
investigator after reviewing their own requirements.

Figure 1 and Figure 2 use the retained successful prefix
of STEP 09-B1. Figure 3 uses its final corrected implementation.

Table generation must precede final Word export.

## Statistical interpretation


The primary contrast uses fixed held-out predictions and
infant-level paired bootstrap intervals.

The additional Holm-adjusted comparison families are
exploratory. Their exact prespecification was not established.

## Known reproducibility limitations

- Fresh end-to-end execution has not been independently tested.
- Static import inspection does not verify every dynamic dependency.
- Earlier local setup actions may require manual reconstruction.
- Exact pretrained weight availability and terms require review.
- Hardware-dependent numerical variation is possible.

## Initial local setup

The original analysis used the following project directory:

    ~/Projects/NatalNICU/

Create an isolated Python 3.11 environment and install
the recorded dependencies:

    conda create -n NatalNICU python=3.11.18 -y
    conda activate NatalNICU
    python -m pip install -r requirements.txt
    python -m ipykernel install --user --name NatalNICU

Copy the Scripts and Notebooks directories into the local
research project directory.

Create the local directories required by the analysis:

    Data/Raw/
    Data/Processed/
    Protocol/
    References/
    Models/
    Results/Audit/
    Results/Final_Audit/
    Figures/
    Tables/
    Logs/

Obtain NatalNICU v1.0.0 directly from PhysioNet using your
own authorized account:

https://physionet.org/content/face-blurred-neonatal-image/1.0.0/

Preserve the original dataset structure. Inspect the raw-data
path definitions in STEP 00-B before running the analysis.

STEP 00-B expects this exact dataset path relative to the original root:

    Data/Raw/face-blurred-neonatal-image-dataset-with-17-keypoint-annotations-for-pose-estimation-in-intensive-care-1.0.0/

The extracted dataset must contain `frames/`, `annotations/`, and the
original checksum manifest(s) and metadata files. The notebook sets
`ROOT = Path.home() / "Projects" / "NatalNICU"` in multiple cells. If you
use a different workspace, update these root definitions consistently
in your local copy and keep the distributed source unchanged. Never
point a fresh run at the original study's populated output directories.

The original interactive STEP 00-A setup is not included.
The instructions above summarize its required local setup;
they have not been verified in a fresh environment.

Pretrained model weights should be acquired through their
original distribution channels under the applicable terms.

Do not copy restricted data, generated predictions, model
checkpoints, split memberships or local fingerprints into
the public repository.

Review all research-specific confirmation settings before
execution. Historical settings are not evidence that another
investigator has obtained the required authorizations.

## Computational requirements

The original backbone training involved 90 model-training
jobs and approximately 30 hours of training on the original
Apple MPS environment.

The unchanged notebook contains explicit MPS availability assertions
and uses a Unix-specific file-locking module. An Apple Silicon Mac with
functional PyTorch MPS is the intended execution environment; no CPU-only,
CUDA or Windows execution is claimed. Verify MPS in the isolated
environment before starting training:

    python -c "import torch; assert torch.backends.mps.is_available(); print(torch.__version__)"

Exact execution time and numerical reproducibility may vary with hardware
and software versions. STEP 07-A includes the historical check
`np.isclose(full_risks[0], 5.7836, atol=0.0001)`. Later audit cells also
check frozen artifacts and results. These checks may reject a newly
trained run even when the pipeline is otherwise functional. Investigate
and document differences; do not bypass the checks to force a PASS.
This is an archived study workflow, not a general-purpose portable
training pipeline.

## Validation status

The source files were checked for Python syntax, direct
imports, notebook-output removal, selected execution
dependencies and source integrity. The STEP 02-F local training module
was reconstructed statically from `pose_train.py` and the literal
transformations and appended source in the notebook; it matched the
included `pose_train_local.py` byte-for-byte. No model was retrained as
part of that comparison.

The complete workflow has not been independently rerun
from an empty environment. Static validation should not
be interpreted as verified end-to-end reproducibility.
