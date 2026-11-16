# SAR-Based Marine Oil Spill Detection Using DSP and Deep Learning

An AI-assisted marine oil spill detection system using **Synthetic Aperture Radar (SAR)** imagery, Digital Signal Processing (DSP), and a custom U-Net deep learning model.

## 1. Project Overview

Oil spills pose a serious threat to marine ecosystems. This project explores the use of SAR imagery and image-processing techniques to identify potential oil spill regions.

The system combines:
- DSP-based SAR image enhancement and analysis.
- Deep learning-based oil spill segmentation.
- Interactive visualisation through a Streamlit dashboard.
- Model evaluation using segmentation metrics.

## 2. Objectives

- Analyse SAR images for potential oil spill signatures.
- Reduce speckle noise using adaptive filtering.
- Study image characteristics using frequency-domain analysis.
- Segment potential oil spill regions using a trained U-Net model.
- Visualise processing stages and prediction results interactively.

## 3. Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, NumPy |
| Signal Processing | SciPy, FFT |
| Visualisation | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Development | VS Code |

## 4. Methodology

### Digital Signal Processing

The DSP module includes:
- SAR image preprocessing.
- Lee adaptive speckle filtering.
- Frequency-domain analysis using FFT.
- Power Spectral Density (PSD) analysis.
- Intensity histogram analysis.
- Image transect and statistical analysis.

### Deep Learning

A custom U-Net architecture is trained for pixel-level segmentation of potential oil spill regions.

The model processes grayscale SAR images and produces a probability map, which is converted into a binary segmentation mask.

### Interactive Dashboard

The Streamlit dashboard provides:
- SAR image upload.
- DSP processing walkthrough.
- Animated calculation stages.
- U-Net forward-pass visualisation.
- Segmentation overlays.
- Training and evaluation visualisations.

## 5. Model Performance

The trained U-Net model was evaluated on a held-out test dataset containing 839 images.

| Evaluation Metric | Test Result |
|---|---:|
| Precision | 80.26% |
| Recall | 87.93% |
| Dice Score | 83.92% |
| IoU | 72.29% |

These values represent test-set performance, not guaranteed accuracy for every individual image.

## 6. Training Results

The repository includes:
- `training_graph.png` – Model training progress.
- `prediction_comparison.png` – Prediction visualisation.
- `test_metrics.csv` – Evaluation metrics.

## 7. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Siddiq-byte/SAR-Oil-Spill-Detection-using-DSP-and-AI.git
cd SAR-Oil-Spill-Detection-using-DSP-and-AI
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## 8. Dataset

The project uses the Kaggle SAR Oil Spill Segmentation Dataset.

Dataset: [SAR Oil Spill Segmentation Dataset](https://www.kaggle.com/datasets/bitsandlayers/sar-oil-spill-segmentation-dataset-sos)

The dataset is not included in this repository. Download it separately if you want to retrain or independently evaluate the model.

## 9. Repository Contents

- `app.py` – Interactive Streamlit dashboard.
- `train_unet.py` – U-Net training implementation.
- `train_model.py` – Model training utility.
- `check_dataset.py` – Dataset verification.
- `models/best_unet.pth – Trained U-Net checkpoint.
- `trained_sar_model.pkl` – Additional model file.
- `training_graph.png` – Training graph.
- `prediction_comparison.png` – Prediction comparison.
- `test_metrics.csv` – Test evaluation metrics.
- `requirements.txt` – Python dependencies.

## 10. Limitations and Future Scope

- Improve segmentation of small and thin oil spill regions.
- Evaluate performance across additional SAR datasets.
- Integrate verified real-world AIS data.
- Improve geospatial localisation and validation.
- Explore more advanced segmentation architectures.

**Note:** Any simulated AIS vessel information, illustrative locations, or response estimates shown in the dashboard are demonstrative and should not be interpreted as verified real-world observations.

## 11. Authors

Developed as an academic project exploring the integration of Digital Signal Processing and Artificial Intelligence for SAR-based marine oil spill detection.

---

**Project Focus:** Digital Signal Processing | Deep Learning | SAR Image Analysis | U-Net Segmentation
