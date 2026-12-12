# DNN vs ChurnNet-inspired comparison — next academic experiment

Place `compare_models.py` beside `app.py` and `train_model.py` in your existing `ml_backend`. It reuses `data/exl.csv` and the existing Python virtual environment. It does NOT overwrite `model/`, your earlier metrics, or dashboard files.

## What this compares
1. Dense DNN (128/64/32, dropout, sigmoid).
2. ChurnNet-inspired CNN (two Conv1D/residual/SE/spatial-attention stages, Flatten, dropout, Dense, sigmoid).

Both use identical customer partitions, training-only preprocessing, training-only imbalance handling, Adam 0.001, a 0.5 decision threshold, and an inner early-stopping validation partition. Default imbalance handling is **class weighting for BOTH models**. This isolates architecture more closely than giving each model a different balancing method.

This is NOT an exact reproduction of the authors' code or their 95.59% result. The paper is Saha et al., IEEE Access 2024, DOI 10.1109/ACCESS.2024.3349950. Implementation choices (SE reduction ratio, spatial kernel, activation placement, encoding dimensions and split design) are explicit approximations. A new architecture is not automatically a scientific improvement.

## 1. Run a construction check first
Open a NEW terminal (do not type into the running Flask terminal):

```powershell
cd C:\churn\ai\ChurnXAI-project\ml_backend
.\.venv\Scripts\python.exe compare_models.py --smoke-test
```
This checks both architectures, output shapes and model save/load. It does not train or claim accuracy. Existing requirements are sufficient for default class weighting; this script does NOT import SHAP.

## 2. Short trial (preliminary only)

```powershell
.\.venv\Scripts\python.exe compare_models.py --folds 3 --epochs 10
```
Use this to check your machine and pipeline. It is NOT 10-fold evaluation and NOT an exact comparison to the base paper. Stop the inference server temporarily if memory is limited. Training time varies, especially on CPU.

## 3. Predeclared full experiment

```powershell
.\.venv\Scripts\python.exe compare_models.py --folds 10 --epochs 30
```
This performs 20 CV trainings (2 architectures × 10 folds) plus 2 final trainings. It can take a long time. Settings are fixed before test evaluation. CV is performed within the 80% development partition; the separate 20% test set is not used for early stopping, balancing or configuration selection. Preprocessing is fitted only on each training partition. No accuracy target is encoded.

The final test split is the same one already inspected in your project. Therefore these results remain a development comparison, not fresh independent confirmation. For a strong final generalization claim use external data or a properly predeclared evaluation without repeated test-driven revisions.

## 4. Optional separate resampling experiment
The paper uses SMOTEENN. To assess it, use the same balancing method for BOTH models:

```powershell
.\.venv\Scripts\python.exe -m pip install "imbalanced-learn==0.13.0"
.\.venv\Scripts\python.exe compare_models.py --folds 10 --epochs 30 --balance smoteenn
```
It resamples **only the training partition within each fold**. Neither validation nor test rows are resampled/cleaned. SMOTEENN on one-hot encoded vectors creates fractional categorical indicators; disclose this limitation. Do not balance the entire dataset before splitting, or remove difficult test rows just to inflate performance.

Default class weighting is aligned with the current project scope. SMOTEENN is a separate methodology change; do not claim both techniques were used when only one was.

## Output
`comparison_runs/<timestamp>/` contains:
- experiment_settings.json
- cv_results.json, cv_summary.json
- test_comparison.json
- dnn/ (model, preprocessing, training background, metadata, metrics, predictions)
- churnnet_inspired/ (same artifact set)

Final console output prints accuracy, precision, recall, F1, ROC-AUC and MCC for each model. Report both, including losses in recall or precision. The script does NOT choose a model by test accuracy or automatically deploy it.

Each model accepts a flat preprocessed vector; the CNN reshapes internally. Exported artifacts follow the existing backend format, but actual SHAP compatibility/loading must still be tested separately. Your Windows SHAP DLL policy block is NOT resolved by this script. Seek an administrator-approved environment; do not bypass the policy.

## Accuracy and reporting
- 96% is a goal, not a promise; do not hard-code or fabricate it.
- SHAP explains predictions and does not inherently improve accuracy.
- If the CNN does not outperform DNN, report that result honestly.
- For a paper-superiority claim, verify/reproduce the authors' protocol; do not compare this holdout directly to their reported cross-validation percentage.
- Update the PPT methodology if adopting a CNN rather than the original DNN-only plan.
- Existing source slides' unsupported latency claims must be measured on the real final model.

## Verification status
The script passed Python syntax checks and static checks of partition/selection ordering here. TensorFlow was not available in this build environment: actual model construction/training/serialization must be verified via --smoke-test on your computer. No new trained model, accuracy or SHAP output is claimed in this delivery.
