# Linear versus RBF support vector machines

## Research question
Does an RBF kernel improve held-out classification performance relative to a linear SVM on the uploaded Wisconsin Diagnostic Breast Cancer dataset?

## Files
Download the accompanying artifacts `breast_cancer_svm.py` and `breast_cancer_svm_paper.tex`. Extract `svm_results.zip` into the same project directory so that `svm_results/` contains the figures and numerical results. Put the uploaded `breast-cancer.csv` in the project directory.

## Data and attribution
Use the provided CSV, not a different breast cancer dataset. It contains 569 observations and 30 predictors after removing the ID, diagnosis, and empty column. Dataset reference: Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1993), Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, DOI 10.24432/C5DW2B. The uploaded file's download history is unknown; its structure agrees with the diagnostic dataset. Cite the source and retain its CC BY 4.0 attribution when sharing data.

## Reproduce
The executed environment used Python 3.11.15, NumPy 1.24.0, pandas 1.5.3, scikit-learn 1.1.3, and Matplotlib 3.6.3.

```bash
python -m pip install numpy==1.24.0 pandas==1.5.3 scikit-learn==1.1.3 matplotlib==3.6.3
python breast_cancer_svm.py --data "$(pwd)/breast-cancer.csv" --out "$(pwd)/svm_results"
```

The command uses an 80:20 stratified split and five-fold training-only cross-validation, both with seed 42. The scaler is fitted inside the pipeline. Hyperparameters are selected using mean validation ROC AUC, with malignant observations encoded as positive. The test set contains 114 observations and is not used for tuning.

Expected test accuracy is 0.982456 for linear SVM and 0.973684 for RBF SVM. Confusion matrices, with benign first, are `[[72, 0], [2, 40]]` and `[[72, 0], [3, 39]]`, respectively. The difference is one test observation; do not claim established superiority or clinical validation.

## Compile the paper
Upload the LaTeX file and the `svm_results/` folder to Overleaf and select the paper as the main document. Alternatively, use a local LaTeX installation:

```bash
pdflatex breast_cancer_svm_paper.tex
pdflatex breast_cancer_svm_paper.tex
```

The source uses 11-point, single-column article format with 1-inch margins. The source has section page breaks intended to organize five main-text pages followed by references, but a compiled page count has not been verified. Check the compiled PDF and ensure the main report is fewer than six pages excluding references; remove unnecessary manual page breaks if required rather than shrinking the required font or margins.

## Before submission
- Replace the affiliation placeholder.
- Read the mathematics and rerun the experiment; inspect the saved predictions and metrics.
- Create an accessible GitHub repository and maintain an honest commit history as you review or revise the work.
- Commit the code used for the reported results. Obtain its ID with `git rev-parse HEAD`, and place that ID and the repository URL in the paper.
- Review and finalize the AI assistance disclosure to match the work actually performed.
- Compile and inspect the PDF, including all citations, figure placement, and the page limit.
- Submit the PDF and repository link. A GitHub repository has not been created by the assistant.

## Sources
- Dataset: DOI 10.24432/C5DW2B.
- Feature extraction: Street, Wolberg, and Mangasarian (1993), Nuclear feature extraction for breast tumor diagnosis, Proceedings of SPIE 1905, 861–870, DOI 10.1117/12.148698.
- SVMs: Cortes and Vapnik (1995), Support-vector networks, Machine Learning 20, 273–297, DOI 10.1007/BF00994018.
- Software: Pedregosa et al. (2011), Scikit-learn: Machine Learning in Python, Journal of Machine Learning Research 12, 2825–2830.
