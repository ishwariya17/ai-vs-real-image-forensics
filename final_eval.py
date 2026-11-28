import tensorflow as tf, numpy as np, pathlib, datetime, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics as skm
from tensorflow import keras
from tensorflow.keras import layers
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE      = pathlib.Path(r"c:/Users/ISHWARIYA/Downloads/nndl prjt")
MODEL_OUT = BASE / "model.h5"
IMG       = (96, 96)
BS        = 128
AUTO      = tf.data.AUTOTUNE
CLASS_NAMES = ["Real", "AI-Generated"]

print("="*55)
print("  FINAL EVALUATION ON FULL TEST SET")
print("="*55)

# Load the saved model
print(f"Loading model from: {MODEL_OUT}")
model = keras.models.load_model(str(MODEL_OUT))

# Load the FULL test set properly (no subsampling, no repeat, no take)
print("Loading full test dataset (no subsampling)...")
test_ds_raw = keras.utils.image_dataset_from_directory(
    str(BASE / "real-vs-fake" / "test"),
    labels="inferred", label_mode="binary",
    class_names=["real", "fake"],
    color_mode="rgb", batch_size=BS,
    image_size=IMG, shuffle=False, seed=42)
norm = layers.Rescaling(1./255)
test_ds = test_ds_raw.map(lambda x,y: (norm(x),y), num_parallel_calls=AUTO).prefetch(AUTO)

# Collect predictions
print("Running inference on full test set...")
y_true_l, y_prob_l = [], []
for xb, yb in test_ds:
    p = model.predict(xb, verbose=0)
    prob = p.squeeze()
    lab  = yb.numpy().squeeze()
    if prob.ndim == 0: prob = np.array([float(prob)])
    if lab.ndim  == 0: lab  = np.array([float(lab)])
    y_prob_l.append(prob)
    y_true_l.append(lab)

y_true = np.concatenate(y_true_l).astype(int)
y_prob = np.concatenate(y_prob_l)
y_pred = (y_prob >= 0.5).astype(int)

print(f"\nTest samples  : {len(y_true)}")
print(f"Real (0)      : {(y_true==0).sum()}")
print(f"AI-Gen (1)    : {(y_true==1).sum()}")

acc  = skm.accuracy_score(y_true, y_pred)
prec = skm.precision_score(y_true, y_pred, zero_division=0)
rec  = skm.recall_score(y_true, y_pred, zero_division=0)
f1   = skm.f1_score(y_true, y_pred, zero_division=0)

print(f"\nAccuracy  : {acc*100:.2f}%")
print(f"Precision : {prec*100:.2f}%")
print(f"Recall    : {rec*100:.2f}%")
print(f"F1-Score  : {f1*100:.2f}%")
print()
print(skm.classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# Confusion matrix plot
cm  = skm.confusion_matrix(y_true, y_pred)
pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
ann = np.empty_like(cm, dtype=object)
for i in range(2):
    for j in range(2):
        ann[i,j] = f"{cm[i,j]}\n({pct[i,j]:.1f}%)"
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm, annot=ann, fmt="", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            ax=ax, linewidths=0.5)
ax.set_title("Confusion Matrix - Real vs AI-Generated Classifier", fontsize=12)
ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig(str(BASE/"confusion_matrix.png"), dpi=130)
plt.close()
print("confusion_matrix.png saved.")

# Word Report
def add_code_block(doc, code):
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = "Courier New"; run.font.size = Pt(9)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),"clear"); shd.set(qn("w:color"),"auto"); shd.set(qn("w:fill"),"F2F2F2")
    pPr.append(shd)

doc = Document()
p0 = doc.add_paragraph(); p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
r0 = p0.add_run("Model Validation Report")
r0.bold=True; r0.font.size=Pt(22); r0.font.color.rgb=RGBColor(0x1F,0x49,0x7D)
p1 = doc.add_paragraph(); p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
p1.add_run("Real vs AI-Generated Image Classifier").font.size = Pt(13)
doc.add_paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
doc.add_paragraph()

doc.add_heading("1. Executive Summary", level=1)
doc.add_paragraph(
    "Binary image classifier built using MobileNetV2 Transfer Learning. "
    "Evaluated on the full 20,000-image held-out test set (10K Real + 10K AI-Generated).")

doc.add_heading("2. Dataset and Model Metadata", level=1)
t = doc.add_table(rows=1, cols=2); t.style = "Light Shading Accent 1"
t.rows[0].cells[0].text="Parameter"; t.rows[0].cells[1].text="Value"
for label, val in [
    ("Architecture",       "MobileNetV2 + GlobalAvgPool + Dense(256,relu) + BN + Dropout(0.4) + Dense(1,sigmoid)"),
    ("Pre-training",       "ImageNet (1.28M images, 1000 classes)"),
    ("Input Image Size",   f"{IMG[0]} x {IMG[1]} x 3 (RGB)"),
    ("Test Samples",       f"{len(y_true):,}  ({(y_true==0).sum():,} Real + {(y_true==1).sum():,} AI-Generated)"),
    ("Decision Threshold", "0.5 (sigmoid)"),
    ("Class 0",            "Real (authentic photograph)"),
    ("Class 1",            "AI-Generated (synthetic / fake image)"),
]:
    row = t.add_row().cells; row[0].text=label; row[1].text=val
doc.add_paragraph()

doc.add_heading("3. Performance Metrics (Full Test Set)", level=1)
t2 = doc.add_table(rows=1, cols=3); t2.style = "Medium Shading 1 Accent 1"
t2.rows[0].cells[0].text="Metric"; t2.rows[0].cells[1].text="Score"; t2.rows[0].cells[2].text="Percentage"
for name, val in [("Accuracy",acc),("Precision",prec),("Recall",rec),("F1-Score",f1)]:
    row = t2.add_row().cells
    row[0].text=name; row[1].text=f"{val:.4f}"; row[2].text=f"{val*100:.2f}%"
doc.add_paragraph()

doc.add_heading("4. Confusion Matrix", level=1)
doc.add_paragraph("Rows = True label  |  Columns = Predicted  |  Diagonal = correct predictions")
cm_img = BASE / "confusion_matrix.png"
if cm_img.exists():
    doc.add_picture(str(cm_img), width=Inches(5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()

doc.add_heading("5. Per-Class Breakdown", level=1)
rpt_dict = skm.classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
t3 = doc.add_table(rows=1, cols=5); t3.style = "Light Grid Accent 1"
for i, h in enumerate(["Class","Precision","Recall","F1-Score","Support"]):
    t3.rows[0].cells[i].text = h
for cls in CLASS_NAMES:
    if cls in rpt_dict:
        c = rpt_dict[cls]
        row = t3.add_row().cells
        row[0].text=cls; row[1].text=f"{c['precision']:.4f}"
        row[2].text=f"{c['recall']:.4f}"; row[3].text=f"{c['f1-score']:.4f}"
        row[4].text=str(int(c["support"]))
doc.add_paragraph()

doc.add_heading("6. Conclusion", level=1)
quality = "strong" if acc>=0.90 else ("good" if acc>=0.80 else ("acceptable" if acc>=0.70 else "moderate"))
doc.add_paragraph(
    f"The model achieved {acc*100:.2f}% accuracy and {f1*100:.2f}% F1-Score on the "
    f"full 20,000-sample held-out test set, demonstrating {quality} generalisation. "
    "MobileNetV2 transfer learning effectively captured the visual artefacts that "
    "distinguish AI-generated images from real photographs.")
doc.add_heading("Recommendations", level=2)
for txt in [
    "Expand training data with diverse AI generation tools (FLUX, Firefly, Adobe GenAI, etc.).",
    "Try EfficientNetV2 or ViT backbone for potential accuracy improvements.",
    "Apply test-time augmentation (TTA) for more robust inference confidence.",
    "Monitor for dataset drift as new AI image generators are released regularly.",
]:
    doc.add_paragraph(txt, style="List Bullet")

rpt_path = BASE / "Model_Validation_Report.docx"
doc.save(str(rpt_path))
print("Model_Validation_Report.docx saved.")

print()
print("="*55)
print("  FINAL RESULTS SUMMARY")
print("="*55)
print(f"  Test samples : {len(y_true):,}")
print(f"  Accuracy     : {acc*100:.2f}%")
print(f"  Precision    : {prec*100:.2f}%")
print(f"  Recall       : {rec*100:.2f}%")
print(f"  F1-Score     : {f1*100:.2f}%")
print()
for f_name in sorted(os.listdir(str(BASE))):
    fp = BASE / f_name
    if fp.is_file():
        print(f"  {f_name:<44}  {fp.stat().st_size/1024:>8.1f} KB")
print()
print("Run: python app.py  ->  http://127.0.0.1:7860")
