# Cancer Detection Using Machine Learning

A hybrid diagnostic-support web application for **breast and lung cancer**. It accepts either a **medical image** (mammogram or CT scan) or a **PDF clinical report** and returns a benign / malignant prediction through a Django web interface.

Final-year B.E. project (Computer Science & Engineering), Nitte Meenakshi Institute of Technology, Bengaluru (VTU), 2024–25.

> **Disclaimer:** this is an academic project. It is not a medical device and must not be used for real diagnosis.

## Results

All figures below are the ones reported in the project report (*Cancer Detection Using Machine Learning*, Chapters 4–6).

| Input | Model | Task | Reported accuracy |
|---|---|---|---|
| Mammogram image | CNN (TensorFlow/Keras) | Breast cancer detection | **93.5%** |
| Lung CT image | CNN (TensorFlow/Keras) | Lung cancer detection | **91.2%** |
| PDF report (30 clinical features) | Logistic Regression (scikit-learn) | Breast cancer classification | **up to 95.6%** (85.7%–95.6% across runs) |

Other results from the report:

- The report records accuracy only. It does not give precision, recall or a confusion matrix.
- Typical response time was 3–5 seconds. In the concurrency test, 10 simultaneous image requests all completed in under 5 seconds.
- Missing report features are handled by mean imputation, and the 7 functional test cases below all passed.

## How it works

**Image path**

1. The user uploads a mammogram or CT image.
2. The image is resized, denoised with a Gaussian blur and normalised to [0, 1].
3. A CNN built with TensorFlow/Keras (`.h5` model) predicts benign or malignant and returns a confidence score.

**PDF report path**

1. The user uploads a clinical report as a PDF.
2. `pdfplumber` reads the pages, and regular expressions extract the 30 diagnostic features (`radius_mean`, `texture_mean`, `concavity_mean`, `area_worst`, and so on).
3. Missing values are filled by mean imputation, and the features are standardised with a z-score.
4. A Logistic Regression model predicts 0 (benign) or 1 (malignant).

Uploaded files are not stored after processing.

## Model details

**CNN training setup (report, Table 4.1)**

| Parameter | Value |
|---|---|
| Convolutional layers | 3 (32, 64, 128 filters), 3×3 kernels, ReLU |
| Pooling | MaxPooling2D (2×2) |
| Dropout | 0.25 |
| Dense layers | 2 (128 units, then 1 sigmoid output) |
| Optimizer / loss | Adam / binary cross-entropy |
| Epochs | 20 |

**Logistic Regression (report, Tables 4.2–4.3)**

| Parameter | Value |
|---|---|
| Solver / penalty | liblinear / L2 |
| Regularisation C | 1.0 |
| Features | 30 standardised numeric features |
| Output | 0 = benign, 1 = malignant |

The largest positive coefficients are `concave_points_worst` (0.689), `concave_points_mean` (0.563) and `concavity_worst` (0.442). The largest negative one is `radius_mean` (−1.878).

## Testing

| ID | Input | Expected | Result |
|---|---|---|---|
| TC001 | Benign mammogram (PNG, 128×128) | Benign | Pass |
| TC002 | Malignant CT scan (JPG, noisy) | Malignant | Pass |
| TC003 | Corrupt / empty image | Error handled | Pass |
| TC004 | PDF report with all 30 features | Malignant | Pass |
| TC005 | PDF report missing 5 features | Benign (approximated) | Pass |
| TC006 | Unstructured-text PDF | Parsing error handled | Pass |
| TC007 | 10 simultaneous image requests | All predictions in under 5 s | Pass |

## Repository contents

| File | Contents |
|---|---|
| `Breast-Cancer-Detection-by-Machine-Learning--main-…zip` | Django project layout (`cancer_detection`, `home_page`, `breast_cancer`, `lung_cancer`, `advance` apps) and the two trained models, `model/breast_cancer_model.h5` and `model/lung_cancer.h5` |
| `Lung Cancer Examples-…zip` | Sample lung CT images, in benign (`B`) and malignant (`M`) folders |
| `Breast cancer Examples-…zip` | Folder structure for sample mammograms (`benign`, `malignant`); the folders are empty in this archive |

### Notes on the shipped models

- The training notebooks, datasets and the Logistic Regression `.pkl` are not part of this repository.
- The shipped breast model (`breast_cancer_model.h5`) has three conv layers (32/64/128 filters), a 128-unit dense layer, **0.5** dropout and a single sigmoid output. It was compiled with binary cross-entropy and Adam.
- The shipped lung model (`lung_cancer.h5`) is a different network: five conv blocks with batch normalisation, one residual connection, a 256-unit dense layer and a **3-class softmax** output. It was compiled with categorical cross-entropy and Adam.
- The test-case table in the report uses 128×128 input, while Table 4.1 lists 224×224. The accuracy figures above are quoted from the report and have not been re-measured against these `.h5` files.

## Tech stack

Python · TensorFlow / Keras · scikit-learn · OpenCV · pdfplumber · Django · Tailwind CSS · HTML / CSS / JavaScript · Jupyter Notebook · VS Code

## Limitations

- Performance depends on the quality and balance of the training data.
- PDF parsing can fail on inconsistently formatted or unstructured reports.
- The system runs as a standalone tool and is not integrated with hospital EHR systems.
- CNN predictions are not explainable.

## Future work

- Integration with hospital databases (EHR).
- A better PDF parser using NLP and layout-aware models such as LayoutLM.
- Explainability with Grad-CAM or SHAP.
- A mobile app.
- OCR and translation for regional-language reports.

## Team

- Abinash Yadav
- **Aman Malik**
- Vrishab Magotra

Project guide: Dr. Sujata Joshi, Professor, Department of CSE, Nitte Meenakshi Institute of Technology.
