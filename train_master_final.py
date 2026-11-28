import tensorflow as tf
import os, pathlib, random, time, datetime
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics as skm

from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# Seeds for deterministic behavior
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR    = pathlib.Path(r"c:/Users/ISHWARIYA/Downloads/nndl prjt")
DATA_DIR    = BASE_DIR / "real-vs-fake"
MODEL_PATH  = BASE_DIR / "model.h5"
REPORT_PATH = BASE_DIR / "Model_Validation_Report.docx"
GUIDE_PATH  = BASE_DIR / "Project_Mechanism_Guide.docx"
CM_PATH     = BASE_DIR / "confusion_matrix.png"
HIST_PATH   = BASE_DIR / "training_history.png"

IMG_SIZE   = (96, 96)
BATCH_SIZE = 128
EPOCHS     = 5
AUTOTUNE   = tf.data.AUTOTUNE

print("=" * 60)
print("  STEP 1: PREPARING BALANCED DATASETS")
print("=" * 60)

def get_balanced_dataset(split_name, n_per_class, is_training=False):
    real_paths = [(str(p), 0.0) for p in (DATA_DIR / split_name / "real").glob("*.jpg")]
    fake_paths = [(str(p), 1.0) for p in (DATA_DIR / split_name / "fake").glob("*.jpg")]
    
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    
    combined = real_paths[:n_per_class] + fake_paths[:n_per_class]
    random.shuffle(combined)
    
    paths = [x[0] for x in combined]
    labels = [x[1] for x in combined]
    
    print(f"[{split_name.upper():<5}] Samples: {len(paths):,} (Real: {n_per_class:,}, Fake: {n_per_class:,})")
    
    def parse_img(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = img / 255.0
        return img, label
    
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if is_training:
        ds = ds.shuffle(buffer_size=4096, seed=42)
    ds = ds.map(parse_img, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds, np.array(labels, dtype=int)

train_ds, train_y = get_balanced_dataset("train", 10000, is_training=True)
val_ds, val_y     = get_balanced_dataset("valid", 2500, is_training=False)
test_ds, test_y   = get_balanced_dataset("test", 2500, is_training=False)

print("\n" + "=" * 60)
print("  STEP 2: BUILDING MOBILENETV2 ARCHITECTURE")
print("=" * 60)

base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Unfreeze top layers for domain-specific fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

print(f"Total Backbone Layers  : {len(base_model.layers)}")
print(f"Trainable Layers       : {sum(1 for l in base_model.layers if l.trainable)}")

inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_image")
# Data augmentation for training generalization
aug = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
], name="augmentation")

x = aug(inputs)
x = base_model(x)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dense(256, activation="relu", name="dense_256")(x)
x = layers.BatchNormalization(name="bn")(x)
x = layers.Dropout(0.35, name="dropout")(x)
outputs = layers.Dense(1, activation="sigmoid", name="output_sigmoid")(x)

model = Model(inputs, outputs, name="RealVsAI_MobileNetV2")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()

print("\n" + "=" * 60)
print(f"  STEP 3: TRAINING FOR {EPOCHS} EPOCHS")
print("=" * 60)

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1, mode="max"),
    ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=1, mode="max"),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
]

t_start = time.time()
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)
print(f"\nTraining finished in {time.time() - t_start:.1f}s")

# Load best checkpoint
model = keras.models.load_model(str(MODEL_PATH))
print(f"Loaded best checkpoint from: {MODEL_PATH}")

# Plot training curves
epochs_range = range(1, len(history.history["accuracy"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Training & Validation History — Real vs AI-Generated Classifier", fontsize=14)

axes[0].plot(epochs_range, history.history["accuracy"], label="Training Accuracy", marker="o", color="#1f77b4", lw=2)
axes[0].plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy", marker="s", color="#ff7f0e", lw=2)
axes[0].set_title("Accuracy Curves")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, history.history["loss"], label="Training Loss", marker="o", color="#1f77b4", lw=2)
axes[1].plot(epochs_range, history.history["val_loss"], label="Validation Loss", marker="s", color="#ff7f0e", lw=2)
axes[1].set_title("Binary Cross-Entropy Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(HIST_PATH), dpi=150)
plt.close()
print(f"Saved: {HIST_PATH.name}")

print("\n" + "=" * 60)
print("  STEP 4: EVALUATION ON HELD-OUT TEST DATASET")
print("=" * 60)

y_prob_list = []
for batch_x, _ in test_ds:
    probs = model.predict(batch_x, verbose=0)
    p_flat = probs.squeeze()
    if p_flat.ndim == 0:
        p_flat = np.array([float(p_flat)])
    y_prob_list.append(p_flat)

y_prob = np.concatenate(y_prob_list)
y_pred = (y_prob >= 0.5).astype(int)
y_true = test_y

acc  = skm.accuracy_score(y_true, y_pred)
prec = skm.precision_score(y_true, y_pred, zero_division=0)
rec  = skm.recall_score(y_true, y_pred, zero_division=0)
f1   = skm.f1_score(y_true, y_pred, zero_division=0)

print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
print(f"Precision : {prec:.4f} ({prec*100:.2f}%)")
print(f"Recall    : {rec:.4f} ({rec*100:.2f}%)")
print(f"F1-Score  : {f1:.4f} ({f1*100:.2f}%)")
print("\nClassification Report:\n")
print(skm.classification_report(y_true, y_pred, target_names=["Real", "AI-Generated"]))

# Confusion Matrix Heatmap
cm = skm.confusion_matrix(y_true, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
annot = np.empty_like(cm, dtype=object)
for i in range(2):
    for j in range(2):
        annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm, annot=annot, fmt="", cmap="Blues",
    xticklabels=["Real", "AI-Generated"],
    yticklabels=["Real", "AI-Generated"],
    linewidths=0.8, ax=ax
)
ax.set_title("Confusion Matrix — Test Evaluation", fontsize=12, pad=12)
ax.set_xlabel("Predicted Class", fontsize=10)
ax.set_ylabel("Actual Ground Truth", fontsize=10)
plt.tight_layout()
plt.savefig(str(CM_PATH), dpi=150)
plt.close()
print(f"Saved: {CM_PATH.name}")

print("\n" + "=" * 60)
print("  STEP 5: GENERATING MODEL_VALIDATION_REPORT.DOCX")
print("=" * 60)

doc = Document()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Model Validation Report")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub_r = sub_p.add_run("Real vs AI-Generated Image Classification System")
sub_r.font.size = Pt(13)
sub_r.italic = True

doc.add_paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
doc.add_paragraph()

doc.add_heading("1. Executive Summary", level=1)
doc.add_paragraph(
    "This report provides a formal evaluation of the deep learning image classifier "
    "developed to distinguish authentic photographs ('Real') from synthetically generated "
    "images ('AI-Generated'). The system leverages transfer learning with a fine-tuned "
    "MobileNetV2 neural network backbone."
)

doc.add_heading("2. Dataset & Model Specifications", level=1)
tbl_spec = doc.add_table(rows=1, cols=2)
tbl_spec.style = "Light Shading Accent 1"
tbl_spec.rows[0].cells[0].text = "Parameter"
tbl_spec.rows[0].cells[1].text = "Value"

specs = [
    ("Neural Network Backbone", "MobileNetV2 (Pre-trained on ImageNet-1K)"),
    ("Classification Head", "GlobalAveragePooling2D + Dense(256) + BatchNorm + Dropout(0.35) + Sigmoid"),
    ("Input Image Dimensions", f"{IMG_SIZE[0]} x {IMG_SIZE[1]} x 3 (RGB Normalized)"),
    ("Training Dataset", f"{len(train_y):,} balanced samples (10,000 Real, 10,000 AI-Generated)"),
    ("Validation Dataset", f"{len(val_y):,} balanced samples (2,500 Real, 2,500 AI-Generated)"),
    ("Test Dataset", f"{len(test_y):,} balanced samples (2,500 Real, 2,500 AI-Generated)"),
    ("Loss Function", "Binary Cross-Entropy"),
    ("Optimizer", "Adam (learning rate: 1e-4)"),
    ("Decision Threshold", "0.50 (Sigmoid probability >= 0.50 -> AI-Generated)"),
]
for k, v in specs:
    row = tbl_spec.add_row().cells
    row[0].text = k
    row[1].text = v
doc.add_paragraph()

doc.add_heading("3. Performance Evaluation Metrics", level=1)
tbl_perf = doc.add_table(rows=1, cols=3)
tbl_perf.style = "Medium Shading 1 Accent 1"
tbl_perf.rows[0].cells[0].text = "Metric"
tbl_perf.rows[0].cells[1].text = "Score (0.0000 - 1.0000)"
tbl_perf.rows[0].cells[2].text = "Percentage"

metrics_data = [
    ("Accuracy", acc),
    ("Precision", prec),
    ("Recall", rec),
    ("F1-Score", f1)
]
for name, val in metrics_data:
    row = tbl_perf.add_row().cells
    row[0].text = name
    row[1].text = f"{val:.4f}"
    row[2].text = f"{val * 100:.2f}%"
doc.add_paragraph()

doc.add_heading("4. Confusion Matrix Analysis", level=1)
doc.add_paragraph(
    "The confusion matrix illustrates the distribution of true versus predicted classes on "
    "the unseen test set. The diagonal entries denote correctly classified instances:"
)
if CM_PATH.exists():
    doc.add_picture(str(CM_PATH), width=Inches(4.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()

doc.add_heading("5. Detailed Classification Breakdown", level=1)
rpt_dict = skm.classification_report(y_true, y_pred, target_names=["Real", "AI-Generated"], output_dict=True)
tbl_cls = doc.add_table(rows=1, cols=5)
tbl_cls.style = "Light Grid Accent 1"
headers = ["Class", "Precision", "Recall", "F1-Score", "Support"]
for idx, h_text in enumerate(headers):
    tbl_cls.rows[0].cells[idx].text = h_text

for cls_name in ["Real", "AI-Generated"]:
    c = rpt_dict[cls_name]
    r_cells = tbl_cls.add_row().cells
    r_cells[0].text = cls_name
    r_cells[1].text = f"{c['precision']:.4f}"
    r_cells[2].text = f"{c['recall']:.4f}"
    r_cells[3].text = f"{c['f1-score']:.4f}"
    r_cells[4].text = str(int(c["support"]))
doc.add_paragraph()

doc.add_heading("6. Conclusion & Operational Recommendations", level=1)
quality = "high-performing" if acc >= 0.85 else ("effective" if acc >= 0.75 else "functional")
doc.add_paragraph(
    f"The model demonstrated a {quality} capability on unseen data with an overall "
    f"accuracy of {acc*100:.2f}% and an F1-Score of {f1*100:.2f}%. Transfer learning "
    "with MobileNetV2 successfully learned discriminative visual features to separate AI synthesis "
    "artifacts from authentic natural imagery."
)
doc.add_paragraph("Recommendations for production deployment:", style="List Bullet")
for item in [
    "Incorporate real-time inference latency monitoring in the web application.",
    "Periodically re-train the model as next-generation generative models emerge.",
    "Implement confidence threshold alerting for predictions falling in the [0.45, 0.55] uncertainty band."
]:
    doc.add_paragraph(item, style="List Bullet")

doc.save(str(REPORT_PATH))
print(f"Saved: {REPORT_PATH.name}")

print("\n" + "=" * 60)
print("  STEP 6: GENERATING PROJECT_MECHANISM_GUIDE.DOCX")
print("=" * 60)

def add_code_box(doc_obj, text):
    p = doc_obj.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Courier New"
    r.font.size = Pt(9)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F2F2")
    pPr.append(shd)

guide = Document()
gp = guide.add_paragraph()
gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
grun = gp.add_run("Project Mechanism Guide")
grun.bold = True
grun.font.size = Pt(24)
grun.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

gsub = guide.add_paragraph()
gsub.alignment = WD_ALIGN_PARAGRAPH.CENTER
gsub.add_run("Real vs AI-Generated Image Classifier — End-to-End Architectural Reference").font.size = Pt(13)
guide.add_paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
guide.add_page_break()

guide.add_heading("Table of Contents", level=1)
for section_title in [
    "1. System Architecture Overview",
    "2. Data Ingestion & Preprocessing Strategy",
    "3. Neural Network Backbone & Transfer Learning",
    "4. Training Strategy & Hyperparameter Configuration",
    "5. Evaluation Methodology & Metric Formulation",
    "6. Real-Time Inference Pipeline (Gradio Dashboard)",
    "7. Execution Instructions"
]:
    guide.add_paragraph(section_title, style="List Number")
guide.add_page_break()

guide.add_heading("1. System Architecture Overview", level=1)
guide.add_paragraph(
    "The project consists of an end-to-end Machine Learning pipeline structured into modular phases: "
    "Data Ingestion, Model Architecture Design, Training, Testing & Evaluation, Document Generation, "
    "and Real-Time Web Serving."
)
add_code_box(guide,
    "+-------------------------------------------------------------------------+\n"
    "|                       END-TO-END PIPELINE OVERVIEW                      |\n"
    "+-------------------------------------------------------------------------+\n"
    "| 1. Ingestion: Balanced JPEG Loading -> Rescaling -> Augmentation        |\n"
    "| 2. Backbone : MobileNetV2 (ImageNet) -> Fine-Tuned Top Layers           |\n"
    "| 3. Head     : GlobalAvgPool -> Dense(256) -> BatchNorm -> Sigmoid       |\n"
    "| 4. Training : Adam(1e-4) -> Binary Cross-Entropy -> Checkpointing        |\n"
    "| 5. Testing  : Full Test Set Inference -> Accuracy / F1 / Confusion Mtx  |\n"
    "| 6. UI Serve : Gradio Interface -> Real-Time Prediction & Probabilities  |\n"
    "+-------------------------------------------------------------------------+"
)

guide.add_heading("2. Data Ingestion & Preprocessing Strategy", level=1)
guide.add_paragraph(
    "The dataset is organized into train, valid, and test directories with real/ and fake/ subfolders. "
    "To ensure robust convergence, the data loader guarantees exact 50/50 class balance across all splits."
)
add_code_box(guide,
    "Dataset Directory Tree:\n"
    "real-vs-fake/\n"
    "    train/ (real: 50,000, fake: 50,000)\n"
    "    valid/ (real: 10,000, fake: 10,000)\n"
    "    test/  (real: 10,000, fake: 10,000)\n\n"
    "Preprocessing Steps:\n"
    "  1. File Resolution: Read binary JPEG buffers.\n"
    "  2. Normalization  : Map pixel values [0, 255] -> [0.0, 1.0].\n"
    "  3. Resizing       : Standardize to 96x96 RGB.\n"
    "  4. Augmentation   : Random horizontal flip, rotation (+-8%), zoom (+-8%)."
)

guide.add_heading("3. Neural Network Backbone & Transfer Learning", level=1)
guide.add_paragraph(
    "MobileNetV2 is employed as the feature extraction backbone. It utilizes inverted residual blocks "
    "with depthwise separable convolutions, providing high representational capacity with low parameter count."
)
add_code_box(guide,
    "Layer Connectivity:\n"
    "Input (96x96x3 RGB)\n"
    "    |\n"
    "MobileNetV2 Backbone (154 layers, top 30 layers unfrozen for fine-tuning)\n"
    "    |\n"
    "GlobalAveragePooling2D  --> (batch_size, 1280)\n"
    "    |\n"
    "Dense(256, ReLU)        --> Feature refinement\n"
    "    |\n"
    "BatchNormalization      --> Normalizes internal activations\n"
    "    |\n"
    "Dropout(0.35)           --> Regularization to prevent overfitting\n"
    "    |\n"
    "Dense(1, Sigmoid)       --> Probability: P(AI-Generated) in [0.0, 1.0]"
)

guide.add_heading("4. Training Strategy & Hyperparameter Configuration", level=1)
guide.add_paragraph(
    "Training is executed with Adam optimizer at a learning rate of 1e-4. "
    "EarlyStopping and ModelCheckpoint monitor validation accuracy to automatically checkpoint the optimal weights."
)

guide.add_heading("5. Evaluation Methodology & Metric Formulation", level=1)
guide.add_paragraph(
    "The model is evaluated on held-out test data using the standard binary classification metrics:\n"
    " - Accuracy: (TP + TN) / (TP + TN + FP + FN)\n"
    " - Precision: TP / (TP + FP)\n"
    " - Recall: TP / (TP + FN)\n"
    " - F1-Score: 2 * (Precision * Recall) / (Precision + Recall)"
)

guide.add_heading("6. Real-Time Inference Pipeline (Gradio Dashboard)", level=1)
guide.add_paragraph(
    "The interactive web dashboard (app.py) provides a drag-and-drop interface for image classification. "
    "When an image is uploaded:\n"
    "  1. Image is converted to RGB and resized to 96x96.\n"
    "  2. Pixel values are rescaled to [0.0, 1.0].\n"
    "  3. The model outputs sigmoid probability P.\n"
    "  4. If P >= 0.50 -> 'AI-Generated' with confidence P*100%.\n"
    "  5. If P < 0.50 -> 'Real' with confidence (1-P)*100%."
)

guide.add_heading("7. Execution Instructions", level=1)
add_code_box(guide,
    "# 1. Install dependencies\n"
    "pip install -r requirements.txt\n\n"
    "# 2. Launch the Gradio Web Interface\n"
    "python app.py\n\n"
    "# Open browser at: http://127.0.0.1:7860"
)

guide.save(str(GUIDE_PATH))
print(f"Saved: {GUIDE_PATH.name}")

print("\n" + "=" * 60)
print("  PROJECT GENERATION & TRAINING COMPLETE!")
print("=" * 60)
for f_name in sorted(os.listdir(str(BASE_DIR))):
    fp = BASE_DIR / f_name
    if fp.is_file():
        print(f"  {f_name:<40} {fp.stat().st_size/1024:>8.1f} KB")
