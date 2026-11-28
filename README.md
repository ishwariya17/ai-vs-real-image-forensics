# AI vs. Real Image Forensics Platform

An end-to-end deep learning and digital forensics application for distinguishing **authentic camera photographs** from **AI-generated synthetic images** and **digital screenshots**. Built with TensorFlow/Keras (**MobileNetV2**), **Grad-CAM** visual explainability, **OpenCV** optical/frequency heuristics, **EXIF** metadata inspection, automated **`.docx`** forensic reporting, and an interactive **Gradio** web dashboard.

---

## Features

- **MobileNetV2 Transfer Learning Classifier (`model.h5`)** — Pre-trained on ImageNet and fine-tuned on `128 × 128 × 3` RGB inputs (`mobilenet_v2.preprocess_input` scaling) with compiled `@tf.function` graph execution.
- **Visual Explainability (Grad-CAM)** — Extracts gradients from the `Conv_1` layer of the `mobilenetv2_1.00_128` backbone and overlays a `COLORMAP_JET` saliency heatmap highlighting regions driving the prediction.
- **Optical & Sensor Forensics (`analyze_image_forensics`)** — Analyzes Laplacian sharpness variance, Sobel high-frequency edge magnitude, HSV chroma saturation, synthetic glow indicators, median-blur sensor noise residuals, and flat-pixel ratios to detect digital screenshots / UI graphics.
- **EXIF Camera Metadata Extraction (`extract_exif_metadata`)** — Inspects embedded camera hardware tags (`Make`, `Model`, `DateTime`, `Software`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`, etc.).
- **Automated Word Report Export** — Generates individualized `Authenticity_Report_<timestamp>.docx` forensic reports inside `reports/` with verdict summaries, class probabilities, EXIF metadata, optical diagnostics, and the Grad-CAM visualization.
- **Interactive Gradio Web Dashboard (`app.py`)** — Supports image upload or clipboard paste, displays inference latency, calibrated multi-signal verdicts, and logs optional user feedback.

---

## Model Architecture & Training

The production checkpoint (`model.h5`) follows the architecture in `train.py`:

```text
Input (128 × 128 × 3 RGB, scaled to [-1, 1])
  └─ Data Augmentation (RandomFlip, RandomRotation 6%, RandomZoom 6%)
  └─ MobileNetV2 Backbone (ImageNet weights; block_16* & Conv_1 trainable, BatchNorm frozen)
  └─ GlobalAveragePooling2D
  └─ Dense(128, activation="relu")
  └─ Dropout(0.30)
  └─ Dense(1, activation="sigmoid")  ──▶  P(AI-Generated)
```

- **Loss / Optimizer:** `BinaryCrossentropy` with `Adam(lr=3e-4)`
- **Callbacks:** `ModelCheckpoint` (monitoring `val_accuracy`) and `ReduceLROnPlateau`
- **Training Split (`train.py`):** `6,000` balanced training images (`3,000` Real + `3,000` Fake) and `1,600` balanced validation images (`800` Real + `800` Fake) over `4` epochs (`batch_size=64`).

### Training Curves & Evaluation Results

Evaluated via `evaluate.py` on **`3,000` balanced held-out test images** (`1,500` Real, `1,500` AI-Generated) at decision threshold `0.50`:

| Metric (Test Set) | Score |
| :--- | :--- |
| **Overall Accuracy** | **78.17%** (`2,345 / 3,000`) |
| **Real Recall (Specificity)** | **71.13%** (`1,067 / 1,500`) |
| **AI-Generated Recall** | **85.20%** (`1,278 / 1,500`) |
| **AI-Generated Precision** | **74.69%** (`1,278 / 1,711`) |
| **AI-Generated F1-Score** | **79.60%** |

| Training & Validation History | Confusion Matrix |
| :---: | :---: |
| ![Training History](training_history.png) | ![Confusion Matrix](confusion_matrix.png) |

---

## Project Structure

```text
.
├── app.py                     # Gradio web dashboard + Grad-CAM + EXIF + optical forensics + .docx reports
├── train.py                   # Primary 128×128 MobileNetV2 targeted fine-tuning script (produces model.h5)
├── evaluate.py                # 128×128 test evaluation, confusion matrix & Model_Validation_Report.docx
├── generate_docs.py           # Generates Project_Mechanism_Guide.docx
├── model.h5                   # Trained Keras model checkpoint (18.4 MB)
├── training_history.png       # Accuracy & loss curves from training
├── confusion_matrix.png       # Test-set confusion matrix heatmap
├── train_enhanced.py          # 128×128 frozen-backbone experiment with dual dense head (256 → 128)
├── run_pipeline.py            # End-to-end 96×96 TensorFlow two-phase training, evaluation & docs script
├── train_master.py            # 96×96 TensorFlow fine-tuning experiment (8 epochs)
├── train_master_final.py      # 96×96 TensorFlow fine-tuning experiment (5 epochs)
├── retrain.py                 # 96×96 Phase-A frozen-backbone retraining script
├── final_eval.py              # Full test-set evaluation script for 96×96 models
├── pipeline_pytorch.py        # Alternative PyTorch MobileNetV2 training & evaluation pipeline
├── .gitignore                 # Excludes datasets, archives, generated reports, caches, and test screenshots
└── README.md
```

> **Excluded via `.gitignore`:** `real-vs-fake/`, `archive/`, `reports/`, `__pycache__/`, generated `.docx` files, `user_feedback.log`, and local test screenshots.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/ishwariya17/ai-vs-real-image-forensics.git
cd ai-vs-real-image-forensics
```

### 2. Install Dependencies

Using a Python virtual environment is recommended:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install tensorflow numpy pillow opencv-python gradio python-docx matplotlib seaborn scikit-learn
```

*(Optional: install `torch` and `torchvision` if you want to run `pipeline_pytorch.py`.)*

### 3. Launch the Web Forensics Dashboard

Because `model.h5` is included in the repository, you can launch the Gradio interface immediately without retraining:

```bash
python app.py
```

Open your browser at **`http://127.0.0.1:7860`**, upload or paste an image, and click **Analyze Image** to inspect the verdict, probability breakdown, Grad-CAM heatmap, EXIF metadata, optical diagnostics, and downloadable `.docx` report.

---

## Retraining & Evaluation (Optional)

To run training or evaluation locally, place the `real-vs-fake` dataset in the repository root with the following directory structure:

```text
real-vs-fake/
├── train/
│   ├── real/
│   └── fake/
├── valid/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

Then run:

```bash
# Train the 128×128 MobileNetV2 model (updates model.h5 and training_history.png)
python train.py

# Evaluate on the held-out test split (updates confusion_matrix.png and Model_Validation_Report.docx)
python evaluate.py

# Generate the technical reference guide (Project_Mechanism_Guide.docx)
python generate_docs.py
```

> **Note:** Experimental scripts (`run_pipeline.py`, `train_enhanced.py`, `train_master.py`, `train_master_final.py`, `retrain.py`, `final_eval.py`, and `pipeline_pytorch.py`) reference a hardcoded local `BASE` / `BASE_DIR` path; update that constant to `pathlib.Path(__file__).parent` before running them.
