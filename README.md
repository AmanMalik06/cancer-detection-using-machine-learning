<h1 align="center">OncoScan · Cancer Detection using Machine Learning</h1>

<p align="center">
  A Django web app that detects <b>breast</b> and <b>lung</b> cancer from medical images and reports,
  using two CNNs and a logistic regression model.<br>
  <i>College final year project, B.E. Computer Science &amp; Engineering, Nitte Meenakshi Institute of Technology (NMIT), 2024–25.</i>
</p>

<p align="center">
  <a href="#live-demo"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-brightgreen"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10-blue">
  <img alt="Django" src="https://img.shields.io/badge/django-5.1-0C4B33">
  <img alt="TensorFlow" src="https://img.shields.io/badge/tensorflow-2.18-FF6F00">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.5-F7931E">
</p>

<p align="center">
  <img src="docs/home.png" alt="OncoScan home page" width="85%">
</p>

## Try it in 30 seconds

1. Open the **[live demo](https://oncoscan-wg5d.onrender.com)** (no sign-up needed).
2. Go to **Breast** or **Lung** in the top bar.
3. Click any of the sample scans under the upload box. The prediction and confidence show up on the right.

If you'd rather upload files yourself, grab the **[sample pack (.zip)](static/samples/oncoscan-samples.zip?raw=true)**
or pick individual files from [`static/samples/`](static/samples). It has:

| Folder | What's inside | Source |
|---|---|---|
| `breast/` | 3 benign + 3 malignant breast tissue images | BreakHis |
| `breast/` | 1 benign + 1 malignant biopsy report PDF | Wisconsin Diagnostic (WDBC) |
| `lung/` | 2 benign + 3 malignant lung CT slices | IQ-OTH/NCCD |

Sources and licences are listed in [`static/samples/CREDITS.md`](static/samples/CREDITS.md).

Want to run it locally instead? Clone the repo and double-click **`run.bat`** (Windows) or run **`./run.sh`** (macOS/Linux).
It sets everything up on the first run and opens the app in your browser.

## What it does

You upload a file, the matching model looks at it, and you get a prediction with a confidence score
and a short note on what it means. There are three detectors:

| Detector | Input | Model | Output |
|---|---|---|---|
| **Breast image** | Breast tissue image (JPG/PNG) | CNN, TensorFlow/Keras | Benign / Malignant |
| **Breast report** | PDF report with the 30 Wisconsin cell measurements | Logistic Regression, scikit-learn | Benign / Malignant |
| **Lung CT** | Single CT slice (JPG/PNG) | CNN, TensorFlow/Keras | Normal / Benign / Malignant |

Every page has a row of **sample scans you can click** to try it instantly, so you don't need your own medical images.

<p align="center">
  <img src="docs/breast.png" alt="Breast cancer page" width="49%">
  <img src="docs/lung.png" alt="Lung cancer page" width="49%">
</p>

## Live demo

**👉 [Open OncoScan](https://oncoscan-wg5d.onrender.com)**

It runs on a free Render instance, so if nobody has used it for a while the first load can take
a minute while it wakes up.

## Results

These are the accuracies we reported in our final-year project report:

| Model | Accuracy |
|---|---|
| Breast image CNN | **93.5%** |
| Lung CT CNN | **91.2%** |
| Breast report Logistic Regression | **up to 95.6%** (85.7% to 95.6% across runs) |

Response time is about 3 to 5 seconds per prediction on a normal laptop CPU.

## How it works

**Images (breast and lung)**
1. The uploaded image is saved to a temp file, resized to 128×128 and normalised to 0–1.
2. It goes through the matching CNN (`model/breast_cancer_model.h5` or `model/lung_cancer.h5`).
3. The breast CNN has a single sigmoid output (benign vs malignant). The lung CNN has a 3-class softmax (benign, malignant, normal).
4. The temp file is deleted straight away. Nothing you upload is stored.

**PDF reports (breast)**
1. `pdfplumber` pulls the text out of the PDF.
2. Regex finds the 30 features from the Wisconsin Diagnostic Breast Cancer dataset
   (`radius_mean`, `texture_mean`, `concave_points_worst`, …).
3. They're fed to a logistic regression model (`model/breast_cancer_model.pkl`).

**Model architectures**
- *Breast CNN:* 3 conv layers (32/64/128 filters, 3×3, ReLU) with max pooling, a 128-unit dense layer, dropout and a sigmoid output. Adam + binary cross-entropy.
- *Lung CNN:* 5 conv blocks with batch norm and a residual connection, a 256-unit dense layer and a 3-class softmax. Adam + categorical cross-entropy.
- *Logistic Regression:* liblinear solver, L2 penalty, C = 1.0, on 30 standardised features.

## Run it on your own machine

You need **Python 3.10** (TensorFlow 2.18 doesn't support 3.13 yet).

**The easy way:** run `run.bat` on Windows or `./run.sh` on macOS/Linux. It creates a virtual environment,
installs the requirements the first time, and starts the server.

**The manual way** (Windows):

```powershell
git clone https://github.com/AmanMalik06/cancer-detection-using-machine-learning.git
cd cancer-detection-using-machine-learning

python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python manage.py runserver
```

On macOS / Linux it's the same, except you activate with `source .venv/bin/activate`.

Then open **http://127.0.0.1:8000** in your browser. The first start takes 10–20 seconds because
TensorFlow loads both models into memory.

> The install pulls in TensorFlow, which is a big download (about 500 MB), so give it a few minutes.

### Running with Docker

```bash
docker build -t oncoscan .
docker run -p 7860:7860 oncoscan
```

Then open http://localhost:7860.

## Project structure

```
├── cancer_detection/     Django settings and root URLs
├── home_page/            Landing page
├── breast_cancer/        Breast image + PDF report detection (views, model loading, PDF parsing)
├── lung_cancer/          Lung CT detection
├── model/                Trained models (.h5 CNNs and the .pkl logistic regression)
├── templates/            Pages (Tailwind CSS, shared base layout)
├── static/samples/       Sample scans and reports used by the "try a sample" buttons
├── docs/                 Screenshots for this README
├── run.bat / run.sh      One-step setup and start scripts
├── Dockerfile            Container used for the live demo
└── requirements.txt
```

## Datasets

The datasets themselves aren't in this repo because of their size. If you want to retrain the models, these are the public datasets we used:

- **Breast tissue images:** [BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) (benign and malignant breast tumour histopathology images)
- **Breast reports:** [Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository
- **Lung CT scans:** [IQ-OTH/NCCD Lung Cancer Dataset](https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset)

The sample images in `static/samples/` are a handful of examples taken from BreakHis and IQ-OTH/NCCD. The two sample PDF
reports were made from real rows of the WDBC dataset so the report reader has something to parse.
Full citations and licences are in [`static/samples/CREDITS.md`](static/samples/CREDITS.md).

## Important

This is a student research project built to learn how deep learning can be applied to medical images.
The models were trained on public datasets and haven't been tested on real hospital data, so the predictions
can be wrong. **It is not a diagnostic tool and shouldn't be used to make any health decision.** If you're
worried about your health, please see a doctor.

## Limitations and next steps

- Accuracy depends heavily on the training data. Scans from a different machine or hospital might not work as well.
- The breast CNN is noticeably less sure of itself on benign images than on malignant ones.
- The PDF reader expects a `feature_name: value` layout and will fail on scanned or free-form reports.
- The CNNs don't explain their decisions. Adding Grad-CAM heatmaps would show which part of the scan drove the prediction.
- Better PDF parsing with OCR / layout-aware models, and a proper train/validation/test report with precision and recall.

## Team

Final-year B.E. project (Computer Science & Engineering), Nitte Meenakshi Institute of Technology, Bengaluru, 2024–25.

- **Aman Malik**
- Abinash Yadav
- Vrishab Magotra

Guided by Dr. Sujata Joshi, Professor, Department of CSE, NMIT.
