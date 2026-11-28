"""
=============================================================================
generate_docs.py  -  Phase 4: Project Mechanism Guide Generator
=============================================================================
Purpose:
    Programmatically generate a detailed Word document explaining the
    end-to-end technical mechanism of this ML project.

Usage:
    python generate_docs.py

Output:
    Project_Mechanism_Guide.docx
=============================================================================
"""

# -- Standard library ---------------------------------------------------------
import pathlib
import datetime

# -- Third-party --------------------------------------------------------------
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

BASE_DIR    = pathlib.Path(__file__).parent
OUTPUT_PATH = BASE_DIR / "Project_Mechanism_Guide.docx"

# =============================================================================
# 2. HELPER UTILITIES
# =============================================================================

def set_cell_bg(cell, hex_color: str) -> None:
    """Fill a table cell with a hex background colour (e.g., '1F497D')."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def bold_cell(cell, text: str, size_pt: int = 10, color_rgb=None) -> None:
    """Write bold text into a table cell."""
    para = cell.paragraphs[0]
    run  = para.add_run(text)
    run.bold           = True
    run.font.size      = Pt(size_pt)
    if color_rgb:
        run.font.color.rgb = RGBColor(*color_rgb)


def add_section(doc, number: str, title: str) -> None:
    """Add a numbered section heading with blue colour."""
    h = doc.add_heading(f"{number}. {title}", level=1)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)


def add_subsection(doc, title: str) -> None:
    """Add a subsection heading."""
    doc.add_heading(title, level=2)


def add_body(doc, text: str) -> None:
    """Add a body paragraph."""
    doc.add_paragraph(text)


def add_bullet(doc, text: str) -> None:
    """Add a bullet-point paragraph."""
    doc.add_paragraph(text, style="List Bullet")


def add_code_block(doc, code: str) -> None:
    """Simulate a code block with a grey-shaded, monospaced paragraph."""
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    # Light grey shading for the paragraph
    pPr  = p._p.get_or_add_pPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  "F2F2F2")
    pPr.append(shd)


# =============================================================================
# 3. DOCUMENT BUILDER
# =============================================================================

def build_document() -> None:
    doc = Document()

    # ------------------------------------------------------------------ cover
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cover.add_run("Project Mechanism Guide")
    r.bold           = True
    r.font.size      = Pt(26)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("Real vs AI-Generated Image Classifier")
    sr.font.size = Pt(15)
    sr.italic    = True

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(
        f"Document generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ).font.color.rgb = RGBColor(0x88, 0x88, 0x88)

    doc.add_page_break()

    # ================================================================== TOC (text)
    doc.add_heading("Table of Contents", level=1)
    toc_items = [
        ("1", "Project Overview"),
        ("2", "Data Ingestion and Preprocessing Strategy"),
        ("3", "Neural Network Architecture"),
        ("4", "Training Phase: Two-Phase Transfer Learning"),
        ("5", "Evaluation Phase"),
        ("6", "Web Dashboard: Inference Pipeline"),
        ("7", "File & Module Structure"),
        ("8", "End-to-End Data Flow Diagram"),
        ("9", "How to Run the Project"),
        ("10", "Dependencies & Environment"),
    ]
    for num, title in toc_items:
        doc.add_paragraph(f"{num}. {title}", style="List Number")

    doc.add_page_break()

    # ==================================================================
    # SECTION 1 - PROJECT OVERVIEW
    # ==================================================================
    add_section(doc, "1", "Project Overview")
    add_body(doc,
        "This project implements an end-to-end deep learning pipeline to "
        "automatically classify images as either 'Real' (authentic photographs) "
        "or 'AI-Generated' (synthetic images created by generative models such as "
        "GANs, Stable Diffusion, DALL-E, or Midjourney)."
    )
    add_body(doc,
        "The system is composed of four interconnected phases:"
    )
    add_bullet(doc, "Phase 1 (train.py)           : Data loading, augmentation, and model training.")
    add_bullet(doc, "Phase 2 (evaluate.py)        : Model evaluation and automated report generation.")
    add_bullet(doc, "Phase 3 (app.py)             : Interactive Gradio web dashboard for live inference.")
    add_bullet(doc, "Phase 4 (generate_docs.py)   : This document - technical mechanism guide.")

    # ==================================================================
    # SECTION 2 - DATA INGESTION & PREPROCESSING
    # ==================================================================
    add_section(doc, "2", "Data Ingestion and Preprocessing Strategy")

    add_subsection(doc, "2.1 Dataset Structure")
    add_body(doc,
        "The dataset follows the standard Keras ImageDataGenerator directory "
        "convention, with one subfolder per class:"
    )
    add_code_block(doc,
        "real-vs-fake/\n"
        "    train/\n"
        "        real/     <- authentic photographs\n"
        "        fake/     <- AI-generated images\n"
        "    valid/\n"
        "        real/\n"
        "        fake/\n"
        "    test/\n"
        "        real/\n"
        "        fake/"
    )
    add_body(doc,
        "Label encoding: real=0, fake=1.  This is enforced via the "
        "'class_names' argument in keras.utils.image_dataset_from_directory()."
    )

    add_subsection(doc, "2.2 Data Loading with tf.data API")
    add_body(doc,
        "The tf.data pipeline is used instead of legacy ImageDataGenerator "
        "because it provides:"
    )
    add_bullet(doc, "Parallel multi-threaded image loading (num_parallel_calls=AUTOTUNE).")
    add_bullet(doc, "On-the-fly prefetching to keep the GPU fed without CPU bottlenecks.")
    add_bullet(doc, "Seamless integration with Keras augmentation layers.")
    add_bullet(doc, "Dataset caching in memory after the first epoch for speed.")

    add_subsection(doc, "2.3 Image Preprocessing")
    add_body(doc, "Every image undergoes the following preprocessing pipeline:")

    # Preprocessing table
    prep_table = doc.add_table(rows=1, cols=3)
    prep_table.style = "Light Shading Accent 1"
    h = prep_table.rows[0].cells
    h[0].text = "Step"
    h[1].text = "Operation"
    h[2].text = "Reason"
    prep_rows = [
        ("1", "Resize to 224 x 224 px", "Matches MobileNetV2 expected input resolution."),
        ("2", "Convert to RGB",          "Ensures 3-channel input; handles RGBA & greyscale."),
        ("3", "Rescale to [0.0, 1.0]",   "Pixel normalisation prevents large gradient magnitudes."),
    ]
    for step, op, reason in prep_rows:
        r = prep_table.add_row().cells
        r[0].text = step
        r[1].text = op
        r[2].text = reason

    doc.add_paragraph()

    add_subsection(doc, "2.4 Data Augmentation (Training Set Only)")
    add_body(doc,
        "Augmentation is applied only to the training set to artificially "
        "expand dataset diversity and reduce overfitting.  Validation and test "
        "sets use only normalisation so that evaluation reflects real-world "
        "conditions without randomness."
    )

    aug_table = doc.add_table(rows=1, cols=3)
    aug_table.style = "Light Shading Accent 2"
    h = aug_table.rows[0].cells
    h[0].text = "Transform"
    h[1].text = "Parameter"
    h[2].text = "Effect"
    aug_rows = [
        ("RandomFlip",       "horizontal",    "Mirrors image left-to-right (50% chance)."),
        ("RandomRotation",   "+/- 10%",       "Tilts image slightly; adds rotation invariance."),
        ("RandomZoom",       "+/- 10%",       "Simulates camera distance variation."),
        ("RandomContrast",   "+/- 10%",       "Varies pixel contrast to simulate lighting changes."),
        ("RandomBrightness", "+/- 10%",       "Simulates different illumination conditions."),
    ]
    for t, p, e in aug_rows:
        r = aug_table.add_row().cells
        r[0].text = t
        r[1].text = p
        r[2].text = e

    doc.add_paragraph()

    # ==================================================================
    # SECTION 3 - NEURAL NETWORK ARCHITECTURE
    # ==================================================================
    add_section(doc, "3", "Neural Network Architecture")

    add_subsection(doc, "3.1 Why Transfer Learning?")
    add_body(doc,
        "Training a deep CNN from scratch requires millions of labelled samples "
        "and days of compute.  Transfer Learning reuses a model already trained "
        "on ImageNet (1.2 M images, 1000 classes), which has already learned "
        "universal visual features: edges, textures, shapes, and objects.  "
        "We then specialise those features for our two-class real-vs-fake task."
    )

    add_subsection(doc, "3.2 Backbone: MobileNetV2")
    add_body(doc,
        "MobileNetV2 was chosen as the backbone for the following reasons:"
    )
    add_bullet(doc, "Lightweight architecture (3.4M parameters) - fast inference, ideal for web deployment.")
    add_bullet(doc, "Inverted residual blocks with linear bottlenecks - efficient feature extraction.")
    add_bullet(doc, "Strong ImageNet accuracy (71.8% top-1) relative to its size.")
    add_bullet(doc, "Widely supported in TensorFlow/Keras with pre-downloaded ImageNet weights.")

    add_subsection(doc, "3.3 Full Model Architecture")
    add_body(doc, "The model is built with the Keras Functional API:")
    add_code_block(doc,
        "Input (224 x 224 x 3)                  <- RGB image batch\n"
        "    |\n"
        "MobileNetV2 Backbone                    <- 154 layers, ImageNet weights\n"
        "    |  (initially all frozen)\n"
        "GlobalAveragePooling2D                  <- (batch, H, W, C) -> (batch, C)\n"
        "    |                                      collapses spatial dimensions\n"
        "Dense(256, activation='relu')           <- learns task-specific features\n"
        "    |\n"
        "Dropout(rate=0.50)                      <- drops 50% neurons during training\n"
        "    |                                      to prevent co-adaptation\n"
        "Dense(1, activation='sigmoid')          <- outputs P(image is AI-Generated)\n"
        "    |\n"
        "Output: probability in [0, 1]           <- threshold at 0.5 for class decision"
    )

    add_subsection(doc, "3.4 Loss Function & Optimiser")
    loss_table = doc.add_table(rows=1, cols=2)
    loss_table.style = "Light Grid Accent 1"
    h = loss_table.rows[0].cells
    h[0].text = "Component"
    h[1].text = "Choice & Rationale"
    lt_rows = [
        ("Loss Function",  "Binary Cross-Entropy - natural choice for sigmoid output; "
                           "penalises confident wrong predictions strongly."),
        ("Optimiser",      "Adam - adaptive learning rates per parameter; "
                           "robust default with fast convergence."),
        ("Phase A LR",     "1e-3 - standard Adam default for head training."),
        ("Phase B LR",     "1e-5 - 100x smaller to avoid destroying pre-trained weights."),
        ("Metrics",        "Accuracy tracked during training; Precision/Recall/F1 at evaluation."),
    ]
    for comp, rationale in lt_rows:
        r = loss_table.add_row().cells
        r[0].text = comp
        r[1].text = rationale

    doc.add_paragraph()

    # ==================================================================
    # SECTION 4 - TRAINING PHASE
    # ==================================================================
    add_section(doc, "4", "Training Phase: Two-Phase Transfer Learning")

    add_body(doc,
        "Training is split into two phases to maximise accuracy while preventing "
        "catastrophic forgetting of ImageNet knowledge."
    )

    add_subsection(doc, "4.1 Phase A - Frozen Backbone (Feature Extraction)")
    add_body(doc,
        "All 154 MobileNetV2 layers are frozen (trainable=False).  Only the "
        "Dense head's weights are updated.  This is equivalent to using "
        "MobileNetV2 as a fixed feature extractor.  Phase A runs for up to "
        "10 epochs (stopped earlier by EarlyStopping if val_loss plateaus)."
    )
    add_bullet(doc, "Benefit: Very fast per-epoch time because backbone gradients are not computed.")
    add_bullet(doc, "Benefit: Classification head quickly learns the real-vs-fake decision boundary.")

    add_subsection(doc, "4.2 Phase B - Fine-Tuning")
    add_body(doc,
        "After Phase A, the top ~54 backbone layers (from index 100 onward) "
        "are unfrozen.  The model is recompiled with a learning rate of 1e-5 "
        "and trained for up to 20 more epochs."
    )
    add_bullet(doc, "Benefit: High-level feature detectors adapt to real-vs-fake visual cues.")
    add_bullet(doc, "Benefit: Lower layers remain frozen, preserving basic edge/texture detectors.")
    add_bullet(doc, "Risk mitigation: Very small LR prevents large weight updates.")

    add_subsection(doc, "4.3 Training Callbacks")
    cb_table = doc.add_table(rows=1, cols=3)
    cb_table.style = "Light Shading Accent 1"
    h = cb_table.rows[0].cells
    h[0].text = "Callback"
    h[1].text = "Configuration"
    h[2].text = "Purpose"
    cb_rows = [
        ("EarlyStopping",     "monitor=val_loss, patience=5",   "Halt training when generalisation stops improving."),
        ("ModelCheckpoint",   "monitor=val_accuracy, best_only", "Persist the epoch with the best validation accuracy."),
        ("ReduceLROnPlateau", "factor=0.5, patience=3",         "Halve LR when val_loss stagnates for 3 epochs."),
    ]
    for name, config, purpose in cb_rows:
        r = cb_table.add_row().cells
        r[0].text = name
        r[1].text = config
        r[2].text = purpose

    doc.add_paragraph()

    # ==================================================================
    # SECTION 5 - EVALUATION PHASE
    # ==================================================================
    add_section(doc, "5", "Evaluation Phase")

    add_subsection(doc, "5.1 Test Set Evaluation")
    add_body(doc,
        "The test set (real-vs-fake/test/) is held out entirely during "
        "training and validation.  After training is complete, evaluate.py "
        "loads the best saved checkpoint (model.h5) and runs a forward pass "
        "over all test images."
    )

    add_subsection(doc, "5.2 Metrics Explained")
    metrics_table = doc.add_table(rows=1, cols=3)
    metrics_table.style = "Light Grid Accent 2"
    h = metrics_table.rows[0].cells
    h[0].text = "Metric"
    h[1].text = "Formula"
    h[2].text = "What It Measures"
    m_rows = [
        ("Accuracy",  "(TP + TN) / Total",             "Overall fraction of correct predictions."),
        ("Precision", "TP / (TP + FP)",                "Of all predicted 'AI-Generated', how many truly are?"),
        ("Recall",    "TP / (TP + FN)",                "Of all truly AI-Generated images, how many did we catch?"),
        ("F1-Score",  "2 * (P * R) / (P + R)",         "Harmonic mean; balances precision and recall."),
    ]
    for m, f, w in m_rows:
        r = metrics_table.add_row().cells
        r[0].text = m
        r[1].text = f
        r[2].text = w

    doc.add_paragraph()

    add_subsection(doc, "5.3 Confusion Matrix")
    add_body(doc,
        "The confusion matrix is a 2x2 table showing:"
    )
    add_bullet(doc, "True Positives (TP)  : AI-Generated images correctly classified as AI-Generated.")
    add_bullet(doc, "True Negatives (TN)  : Real images correctly classified as Real.")
    add_bullet(doc, "False Positives (FP) : Real images incorrectly classified as AI-Generated (Type I error).")
    add_bullet(doc, "False Negatives (FN) : AI-Generated images incorrectly classified as Real (Type II error).")
    add_body(doc,
        "The matrix is saved as confusion_matrix.png and embedded in the "
        "Model_Validation_Report.docx for stakeholder review."
    )

    # ==================================================================
    # SECTION 6 - WEB DASHBOARD INFERENCE PIPELINE
    # ==================================================================
    add_section(doc, "6", "Web Dashboard: Inference Pipeline")

    add_subsection(doc, "6.1 Technology Choice: Gradio")
    add_body(doc,
        "Gradio was chosen for the web interface because:"
    )
    add_bullet(doc, "Zero HTML/CSS/JS knowledge required - UI defined entirely in Python.")
    add_bullet(doc, "Built-in Image, Textbox, and Label components perfectly fit this use case.")
    add_bullet(doc, "Optional public URL sharing via Gradio.live for demo deployment.")
    add_bullet(doc, "Seamless integration with TensorFlow/Keras model objects.")

    add_subsection(doc, "6.2 Step-by-Step Inference Flow")
    add_body(doc, "When a user uploads an image, the following chain executes:")

    flow_steps = [
        ("Step 1 - Upload",       "User selects or drags an image (JPG/PNG/WEBP/etc.) into the Gradio Image component.  Gradio reads the file and provides a PIL Image object to the Python backend."),
        ("Step 2 - Preprocess",   "preprocess_image() converts the PIL Image to RGB, resizes it to 224x224 using LANCZOS resampling, normalises pixel values to [0,1], and adds a batch dimension to produce shape (1, 224, 224, 3)."),
        ("Step 3 - Inference",    "model.predict() runs a forward pass through MobileNetV2 backbone followed by the Dense head.  The sigmoid output gives a scalar probability P(fake) in [0, 1]."),
        ("Step 4 - Decode",       "P(real) = 1 - P(fake).  The class with higher probability wins.  Confidence = max(P(real), P(fake)) x 100%."),
        ("Step 5 - Display",      "The verdict string ('Real' or 'AI-Generated') and confidence percentage are displayed in the Textbox.  The Label component renders a probability bar chart."),
    ]

    for step, description in flow_steps:
        add_subsection(doc, step)
        add_body(doc, description)

    add_subsection(doc, "6.3 Model Loading Strategy")
    add_body(doc,
        "The model is loaded ONCE at application startup (module level) using "
        "keras.models.load_model().  This is critical: loading the model inside "
        "the prediction function would re-read the H5 file on every request, "
        "adding ~1-2 seconds of latency per inference.  The global model object "
        "is thread-safe for concurrent read-only predict() calls."
    )

    # ==================================================================
    # SECTION 7 - FILE & MODULE STRUCTURE
    # ==================================================================
    add_section(doc, "7", "File & Module Structure")

    add_code_block(doc,
        "nndl prjt/\n"
        "    real-vs-fake/                  <- Dataset root\n"
        "        train/real/, train/fake/\n"
        "        valid/real/, valid/fake/\n"
        "        test/real/,  test/fake/\n"
        "    train.py                       <- Phase 1: Model training\n"
        "    evaluate.py                    <- Phase 2: Evaluation + report\n"
        "    app.py                         <- Phase 3: Gradio dashboard\n"
        "    generate_docs.py               <- Phase 4: This document generator\n"
        "    requirements.txt               <- pip dependencies\n"
        "    model.h5                       <- Saved model (created by train.py)\n"
        "    training_history.png           <- Loss/accuracy curves (created by train.py)\n"
        "    confusion_matrix.png           <- CM heatmap (created by evaluate.py)\n"
        "    Model_Validation_Report.docx   <- Evaluation report (created by evaluate.py)\n"
        "    Project_Mechanism_Guide.docx   <- This document (created by generate_docs.py)"
    )

    # ==================================================================
    # SECTION 8 - DATA FLOW DIAGRAM
    # ==================================================================
    add_section(doc, "8", "End-to-End Data Flow Diagram")
    add_body(doc, "The complete data flow through all four phases:")
    add_code_block(doc,
        "TRAINING PIPELINE\n"
        "=================\n"
        "raw images (JPEG/PNG)\n"
        "    -> tf.data.Dataset (image_dataset_from_directory)\n"
        "    -> Rescaling [0,255] -> [0.0, 1.0]\n"
        "    -> Augmentation (train only)\n"
        "    -> MobileNetV2 backbone (feature extraction)\n"
        "    -> GlobalAveragePooling2D\n"
        "    -> Dense(256, relu) + Dropout(0.5)\n"
        "    -> Dense(1, sigmoid)  [P(fake)]\n"
        "    -> Binary Cross-Entropy loss\n"
        "    -> Adam optimiser (Phase A: lr=1e-3, Phase B: lr=1e-5)\n"
        "    -> model.h5  [best checkpoint]\n"
        "\n"
        "EVALUATION PIPELINE\n"
        "===================\n"
        "model.h5\n"
        "    -> test set images (no augmentation)\n"
        "    -> forward pass -> sigmoid probabilities\n"
        "    -> threshold @ 0.5 -> {0: real, 1: fake}\n"
        "    -> sklearn.metrics -> Accuracy / Precision / Recall / F1\n"
        "    -> confusion_matrix.png\n"
        "    -> Model_Validation_Report.docx\n"
        "\n"
        "INFERENCE PIPELINE (Web Dashboard)\n"
        "===================================\n"
        "user image upload (PIL)\n"
        "    -> preprocess_image()  [resize + normalise + batch dim]\n"
        "    -> model.predict()     [P(fake)]\n"
        "    -> P(real) = 1 - P(fake)\n"
        "    -> classify_image()    [verdict string + confidence %]\n"
        "    -> Gradio Textbox + Label display"
    )

    # ==================================================================
    # SECTION 9 - HOW TO RUN
    # ==================================================================
    add_section(doc, "9", "How to Run the Project")

    steps = [
        ("Step 1: Install dependencies",
         "pip install -r requirements.txt"),
        ("Step 2: Verify dataset structure",
         "Ensure real-vs-fake/train/real/, real-vs-fake/train/fake/ etc. are populated."),
        ("Step 3: Train the model",
         "python train.py\n(Creates model.h5 and training_history.png)"),
        ("Step 4: Evaluate the model",
         "python evaluate.py\n(Creates confusion_matrix.png and Model_Validation_Report.docx)"),
        ("Step 5: Launch the dashboard",
         "python app.py\n(Opens browser at http://127.0.0.1:7860)"),
        ("Step 6: Generate this document",
         "python generate_docs.py\n(Creates Project_Mechanism_Guide.docx)"),
    ]

    for step_name, step_cmd in steps:
        add_subsection(doc, step_name)
        add_code_block(doc, step_cmd)

    # ==================================================================
    # SECTION 10 - DEPENDENCIES
    # ==================================================================
    add_section(doc, "10", "Dependencies & Environment")

    deps_table = doc.add_table(rows=1, cols=3)
    deps_table.style = "Light Shading Accent 1"
    h = deps_table.rows[0].cells
    h[0].text = "Package"
    h[1].text = "Min Version"
    h[2].text = "Purpose"
    deps = [
        ("tensorflow",      "2.12.0",  "ML framework; MobileNetV2, Keras API, tf.data."),
        ("numpy",           "1.23.0",  "Array operations, label manipulation."),
        ("pandas",          "1.5.0",   "Data tabulation utilities."),
        ("scikit-learn",    "1.2.0",   "Precision, recall, F1, confusion matrix."),
        ("Pillow",          "9.4.0",   "Image loading and preprocessing in app.py."),
        ("opencv-python",   "4.7.0",   "Optional image I/O utilities."),
        ("matplotlib",      "3.7.0",   "Training history and confusion matrix plots."),
        ("seaborn",         "0.12.0",  "Enhanced heatmap for confusion matrix."),
        ("gradio",          "4.0.0",   "Web UI for the interactive dashboard."),
        ("python-docx",     "0.8.11",  "Programmatic .docx report generation."),
        ("tqdm",            "4.65.0",  "Progress bars during data processing."),
    ]
    for pkg, ver, purpose in deps:
        r = deps_table.add_row().cells
        r[0].text = pkg
        r[1].text = ver
        r[2].text = purpose

    # ------------------------------------------------------------------ save
    doc.save(str(OUTPUT_PATH))
    print(f"[INFO] Project Mechanism Guide saved -> {OUTPUT_PATH}")


# =============================================================================
# 4. ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Generating Project_Mechanism_Guide.docx ...")
    print("=" * 60)
    build_document()
    print("  Done!")
