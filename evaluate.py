"""
=============================================================================
evaluate.py  -  Phase 2: Model Evaluation & Report Generation
=============================================================================
Purpose:
    Load the saved model.h5, evaluate performance on the held-out test set,
    calculate metrics (Accuracy, Precision, Recall, F1), generate the confusion
    matrix heatmap, and write Model_Validation_Report.docx.

Usage:
    python evaluate.py

Outputs:
    confusion_matrix.png         - Confusion matrix heatmap image
    Model_Validation_Report.docx - Auto-generated Word validation report
=============================================================================
"""

import tensorflow as tf
import os, pathlib, random, datetime
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics as skm

from tensorflow import keras
from tensorflow.keras.applications import mobilenet_v2
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

BASE_DIR    = pathlib.Path(__file__).parent
DATA_DIR    = BASE_DIR / "real-vs-fake"
MODEL_PATH  = BASE_DIR / "model.h5"
REPORT_PATH = BASE_DIR / "Model_Validation_Report.docx"
CM_PATH     = BASE_DIR / "confusion_matrix.png"

IMG_SIZE    = (128, 128)
BATCH_SIZE  = 64
AUTOTUNE    = tf.data.AUTOTUNE
CLASS_NAMES = ["Real", "AI-Generated"]

# =============================================================================
# 2. LOAD TEST DATASET
# =============================================================================

def load_test_dataset(n_per_class: int = 1500):
    """
    Loads a balanced slice of the held-out test dataset with MobileNetV2 preprocessing.
    """
    real_paths = [(str(p), 0.0) for p in (DATA_DIR / "test" / "real").glob("*.jpg")]
    fake_paths = [(str(p), 1.0) for p in (DATA_DIR / "test" / "fake").glob("*.jpg")]
    
    random.seed(42)
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    
    combined = real_paths[:n_per_class] + fake_paths[:n_per_class]
    random.shuffle(combined)
    
    paths = [x[0] for x in combined]
    labels = [x[1] for x in combined]
    
    def parse_img(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = mobilenet_v2.preprocess_input(img)
        return img, label
    
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(parse_img, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds, np.array(labels, dtype=int)

# =============================================================================
# 3. EVALUATION & REPORT GENERATION
# =============================================================================

def main():
    print("=" * 60)
    print("  Real vs AI-Generated Classifier - Evaluation Script")
    print("=" * 60)
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}. Run train.py first.")
        
    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = keras.models.load_model(str(MODEL_PATH))
    
    test_ds, y_true = load_test_dataset(1500)
    print(f"[INFO] Evaluating {len(y_true):,} test samples...")
    
    y_prob_list = []
    for batch_x, _ in test_ds:
        probs = model.predict(batch_x, verbose=0)
        p_flat = probs.squeeze()
        if p_flat.ndim == 0:
            p_flat = np.array([float(p_flat)])
        y_prob_list.append(p_flat)
        
    y_prob = np.concatenate(y_prob_list)
    y_pred = (y_prob >= 0.5).astype(int)
    
    acc  = skm.accuracy_score(y_true, y_pred)
    prec = skm.precision_score(y_true, y_pred, zero_division=0)
    rec  = skm.recall_score(y_true, y_pred, zero_division=0)
    f1   = skm.f1_score(y_true, y_pred, zero_division=0)
    
    print("\n" + "=" * 50)
    print("  CLASSIFICATION METRICS")
    print("=" * 50)
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f} ({prec*100:.2f}%)")
    print(f"  Recall    : {rec:.4f} ({rec*100:.2f}%)")
    print(f"  F1-Score  : {f1:.4f} ({f1*100:.2f}%)")
    print("=" * 50)
    print("\nDetailed Report:\n")
    print(skm.classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    # Save Confusion Matrix Heatmap
    cm = skm.confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
            
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=annot, fmt="", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        linewidths=0.8, ax=ax
    )
    ax.set_title("Confusion Matrix - Test Evaluation", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("Actual Class", fontsize=10)
    plt.tight_layout()
    plt.savefig(str(CM_PATH), dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved -> {CM_PATH}")
    
    # Generate Word Document Report
    doc = Document()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Model Validation Report")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    
    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_r = sub_p.add_run("Real vs AI-Generated Image Classifier")
    sub_r.font.size = Pt(13)
    sub_r.italic = True
    
    doc.add_paragraph(f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph()
    
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report provides the formal evaluation of the binary image classification "
        "model trained to detect whether an input image is an authentic photograph or AI-generated. "
        "The model was built using Transfer Learning on MobileNetV2 with scaled preprocessing."
    )
    
    doc.add_heading("2. Model & Dataset Specifications", level=1)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.style = "Light Shading Accent 1"
    tbl.rows[0].cells[0].text = "Parameter"
    tbl.rows[0].cells[1].text = "Value"
    for k, v in [
        ("Architecture", "MobileNetV2 Feature Extractor + Dual Dense Head"),
        ("Input Dimensions", f"{IMG_SIZE[0]} x {IMG_SIZE[1]} x 3 (RGB Scaled [-1, 1])"),
        ("Test Set Size", f"{len(y_true):,} balanced samples"),
        ("Threshold", "0.50 (Sigmoid output >= 0.50 -> AI-Generated)"),
    ]:
        row = tbl.add_row().cells
        row[0].text = k
        row[1].text = v
    doc.add_paragraph()
    
    doc.add_heading("3. Performance Metrics", level=1)
    tbl2 = doc.add_table(rows=1, cols=3)
    tbl2.style = "Medium Shading 1 Accent 1"
    tbl2.rows[0].cells[0].text = "Metric"
    tbl2.rows[0].cells[1].text = "Score"
    tbl2.rows[0].cells[2].text = "Percentage"
    for name, val in [("Accuracy", acc), ("Precision", prec), ("Recall", rec), ("F1-Score", f1)]:
        row = tbl2.add_row().cells
        row[0].text = name
        row[1].text = f"{val:.4f}"
        row[2].text = f"{val * 100:.2f}%"
    doc.add_paragraph()
    
    doc.add_heading("4. Confusion Matrix", level=1)
    if CM_PATH.exists():
        doc.add_picture(str(CM_PATH), width=Inches(4.8))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()
    
    doc.add_heading("5. Conclusion & Image Forensic Observations", level=1)
    doc.add_paragraph(
        f"The model achieved an overall accuracy of {acc*100:.2f}% and an F1-Score of {f1*100:.2f}% "
        "on the held-out test dataset."
    )
    doc.add_paragraph(
        "Screenshots vs Physical Photographs: Digital screenshots lack physical camera sensor noise "
        "(ISO grain, lens blur) and contain pixel-perfect rasterized text/graphics. The updated dashboard "
        "incorporates forensic signal analysis to explicitly differentiate screen captures from camera photos."
    )
    
    doc.save(str(REPORT_PATH))
    print(f"[INFO] Validation report saved -> {REPORT_PATH}")
    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()
