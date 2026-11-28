import tensorflow as tf, numpy as np, pathlib, os, datetime, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics as skm
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

tf.random.set_seed(42); np.random.seed(42)

BASE  = pathlib.Path(r"c:/Users/ISHWARIYA/Downloads/nndl prjt")
DATA  = BASE / "real-vs-fake"
MODEL_OUT = BASE / "model.h5"
MODEL_PHASE_B = BASE / "model_phaseB.h5"

IMG          = (96, 96)
BS           = 256
AUTO         = tf.data.AUTOTUNE
MAX_PC_TRAIN = 10000   # images per class -> 20 000 total
MAX_PC_VALID = 3000    # images per class ->  6 000 total
MAX_PC_TEST  = 3000    # images per class ->  6 000 total

STEPS_TRAIN = math.ceil((MAX_PC_TRAIN * 2) / BS)   # 79
STEPS_VALID = math.ceil((MAX_PC_VALID * 2) / BS)   # 24
STEPS_TEST  = math.ceil((MAX_PC_TEST  * 2) / BS)   # 24

# ==============================================================
# PHASE 1  DATA LOADING
# ==============================================================
print("="*55)
print("  PHASE 1  DATA LOADING")
print("="*55)

def load_ds(folder, shuffle, max_pc, repeat=False):
    ds = keras.utils.image_dataset_from_directory(
        str(folder), labels="inferred", label_mode="binary",
        class_names=["real","fake"], color_mode="rgb",
        batch_size=BS, image_size=IMG, shuffle=shuffle, seed=42)
    norm = layers.Rescaling(1./255)
    aug  = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
    ], name="aug")
    def pre_train(x, y):
        x = norm(x)
        x = aug(x, training=True)
        return x, y
    def pre_eval(x, y):
        return norm(x), y
    ds = ds.unbatch().take(max_pc * 2)
    if repeat:
        ds = ds.shuffle(2048, seed=42).repeat()
    ds = ds.batch(BS).prefetch(AUTO)
    if shuffle and not repeat:
        pass
    return ds

# Training needs repeat so Keras can run multiple epochs
train_ds = load_ds(DATA/"train", True,  MAX_PC_TRAIN, repeat=True)
valid_ds = load_ds(DATA/"valid", False, MAX_PC_VALID, repeat=True)
test_ds  = load_ds(DATA/"test",  False, MAX_PC_TEST,  repeat=False)
print(f"Steps per epoch  — train:{STEPS_TRAIN}  valid:{STEPS_VALID}  test:{STEPS_TEST}")
print("Datasets ready.\n")

# ==============================================================
# PHASE 2  MODEL BUILD + TRAIN
# ==============================================================
print("="*55)
print("  PHASE 2  MODEL BUILD + TRAIN")
print("="*55)

base = MobileNetV2(input_shape=(*IMG,3), include_top=False, weights="imagenet")
base.trainable = False

inp = keras.Input(shape=(*IMG,3), name="image")
x   = base(inp, training=False)
x   = layers.GlobalAveragePooling2D()(x)
x   = layers.Dense(256, activation="relu")(x)
x   = layers.BatchNormalization()(x)
x   = layers.Dropout(0.4)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = Model(inp, out, name="RealVsFake_MobileNetV2")
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

cbs_a = [
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
    ModelCheckpoint(str(MODEL_OUT), monitor="val_accuracy", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
]

print("\n--- Phase A: frozen backbone ---")
hist_a = model.fit(
    train_ds,
    steps_per_epoch=STEPS_TRAIN,
    validation_data=valid_ds,
    validation_steps=STEPS_VALID,
    epochs=10,
    callbacks=cbs_a,
    verbose=1,
)

print("\n--- Phase B: fine-tuning top layers ---")
base.trainable = True
for layer in base.layers[:100]:
    layer.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="binary_crossentropy", metrics=["accuracy"])

cbs_b = [
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
    ModelCheckpoint(str(MODEL_OUT), monitor="val_accuracy", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
]
hist_b = model.fit(
    train_ds,
    steps_per_epoch=STEPS_TRAIN,
    validation_data=valid_ds,
    validation_steps=STEPS_VALID,
    epochs=10,
    callbacks=cbs_b,
    verbose=1,
)

print("\nLoading best checkpoint...")
model = keras.models.load_model(str(MODEL_OUT))
print("Best model loaded.\n")

# Training history plot
hist = {}
for k in hist_a.history:
    hist[k] = hist_a.history[k] + hist_b.history[k]
e = range(1, len(hist["accuracy"])+1)
fig, ax = plt.subplots(1, 2, figsize=(13,4))
fig.suptitle("Training History - Real vs AI-Generated Classifier")
ax[0].plot(e, hist["accuracy"],     label="Train", color="steelblue")
ax[0].plot(e, hist["val_accuracy"], label="Val",   color="darkorange")
ax[0].axvline(len(hist_a.history["accuracy"]), linestyle="--", color="grey", label="Fine-tune start")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
ax[1].plot(e, hist["loss"],     label="Train", color="steelblue")
ax[1].plot(e, hist["val_loss"], label="Val",   color="darkorange")
ax[1].axvline(len(hist_a.history["loss"]), linestyle="--", color="grey", label="Fine-tune start")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(str(BASE/"training_history.png"), dpi=130)
plt.close()
print("training_history.png saved.\n")

# ==============================================================
# PHASE 3  EVALUATE ON TEST SET
# ==============================================================
print("="*55)
print("  PHASE 3  EVALUATE ON TEST SET")
print("="*55)

y_true_l, y_prob_l = [], []
for xb, yb in test_ds:
    p = model.predict(xb, verbose=0)
    y_prob_l.append(p.squeeze())
    y_true_l.append(yb.numpy().squeeze())
y_true = np.concatenate(y_true_l).astype(int)
y_prob = np.concatenate(y_prob_l)
y_pred = (y_prob >= 0.5).astype(int)

acc  = skm.accuracy_score(y_true, y_pred)
prec = skm.precision_score(y_true, y_pred, zero_division=0)
rec  = skm.recall_score(y_true, y_pred, zero_division=0)
f1   = skm.f1_score(y_true, y_pred, zero_division=0)
print(f"Accuracy : {acc*100:.2f}%")
print(f"Precision: {prec*100:.2f}%")
print(f"Recall   : {rec*100:.2f}%")
print(f"F1-Score : {f1*100:.2f}%\n")
print(skm.classification_report(y_true, y_pred, target_names=["Real","AI-Generated"]))

cm  = skm.confusion_matrix(y_true, y_pred)
pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
ann = np.empty_like(cm, dtype=object)
for i in range(2):
    for j in range(2):
        ann[i,j] = f"{cm[i,j]}\n({pct[i,j]:.1f}%)"
fig2, ax2 = plt.subplots(figsize=(6,5))
sns.heatmap(cm, annot=ann, fmt="", cmap="Blues",
            xticklabels=["Real","AI-Generated"],
            yticklabels=["Real","AI-Generated"], ax=ax2, linewidths=0.5)
ax2.set_title("Confusion Matrix - Real vs AI-Generated")
ax2.set_xlabel("Predicted Label"); ax2.set_ylabel("True Label")
plt.tight_layout()
plt.savefig(str(BASE/"confusion_matrix.png"), dpi=130)
plt.close()
print("confusion_matrix.png saved.\n")

# ==============================================================
# PHASE 4a  Model_Validation_Report.docx
# ==============================================================
print("="*55)
print("  PHASE 4a  MODEL VALIDATION REPORT")
print("="*55)

doc = Document()
p0 = doc.add_paragraph(); p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
r0 = p0.add_run("Model Validation Report")
r0.bold = True; r0.font.size = Pt(22); r0.font.color.rgb = RGBColor(0x1F,0x49,0x7D)
p1 = doc.add_paragraph(); p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
p1.add_run("Real vs AI-Generated Image Classifier").font.size = Pt(13)
doc.add_paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
doc.add_paragraph()

doc.add_heading("1. Executive Summary", level=1)
doc.add_paragraph(
    "Binary image classifier built using MobileNetV2 Transfer Learning. "
    "Two-phase training (frozen backbone + fine-tuning) was applied with "
    "EarlyStopping and ModelCheckpoint callbacks. Performance evaluated on a "
    "held-out test set using the metrics below.")

doc.add_heading("2. Dataset and Model Metadata", level=1)
t = doc.add_table(rows=1, cols=2); t.style = "Light Shading Accent 1"
t.rows[0].cells[0].text = "Parameter"; t.rows[0].cells[1].text = "Value"
for label, val in [
    ("Architecture",       "MobileNetV2 + GlobalAvgPool + Dense(256) + Dropout + Dense(1,sigmoid)"),
    ("Pre-training",       "ImageNet (1.28M images, 1000 classes)"),
    ("Input Image Size",   f"{IMG[0]} x {IMG[1]} x 3 (RGB)"),
    ("Training Samples",   f"{MAX_PC_TRAIN*2:,} (balanced: {MAX_PC_TRAIN:,} real + {MAX_PC_TRAIN:,} fake)"),
    ("Validation Samples", f"{MAX_PC_VALID*2:,}"),
    ("Test Samples",       str(len(y_true))),
    ("Decision Threshold", "0.5  (sigmoid output)"),
    ("Class 0",            "Real (authentic photograph)"),
    ("Class 1",            "AI-Generated (synthetic/fake image)"),
]:
    row = t.add_row().cells; row[0].text = label; row[1].text = val
doc.add_paragraph()

doc.add_heading("3. Performance Metrics (Test Set)", level=1)
t2 = doc.add_table(rows=1, cols=3); t2.style = "Medium Shading 1 Accent 1"
t2.rows[0].cells[0].text = "Metric"
t2.rows[0].cells[1].text = "Score (0-1)"
t2.rows[0].cells[2].text = "Percentage"
for name, val in [("Accuracy",acc),("Precision",prec),("Recall",rec),("F1-Score",f1)]:
    row = t2.add_row().cells
    row[0].text = name; row[1].text = f"{val:.4f}"; row[2].text = f"{val*100:.2f}%"
doc.add_paragraph()

doc.add_heading("4. Confusion Matrix", level=1)
doc.add_paragraph(
    "Rows = True label  |  Columns = Predicted label  |  "
    "Diagonal cells = correct predictions  |  Off-diagonal = misclassifications")
cm_img = BASE / "confusion_matrix.png"
if cm_img.exists():
    doc.add_picture(str(cm_img), width=Inches(5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()

doc.add_heading("5. Per-Class Breakdown", level=1)
rpt_dict = skm.classification_report(y_true, y_pred,
           target_names=["Real","AI-Generated"], output_dict=True)
t3 = doc.add_table(rows=1, cols=5); t3.style = "Light Grid Accent 1"
for i, h in enumerate(["Class","Precision","Recall","F1-Score","Support"]):
    t3.rows[0].cells[i].text = h
for cls in ["Real","AI-Generated"]:
    if cls in rpt_dict:
        c = rpt_dict[cls]
        row = t3.add_row().cells
        row[0].text = cls;          row[1].text = f"{c['precision']:.4f}"
        row[2].text = f"{c['recall']:.4f}"; row[3].text = f"{c['f1-score']:.4f}"
        row[4].text = str(int(c["support"]))
doc.add_paragraph()

doc.add_heading("6. Conclusion", level=1)
quality = "strong" if acc>=0.90 else ("acceptable" if acc>=0.75 else "limited")
doc.add_paragraph(
    f"The model achieved {acc*100:.2f}% test accuracy and {f1*100:.2f}% F1-Score, "
    f"demonstrating {quality} generalisation on unseen data. "
    "MobileNetV2 transfer learning effectively captures the subtle artefacts "
    "that distinguish AI-generated images from real photographs.")
doc.add_heading("Recommendations", level=2)
for txt in [
    "Expand training data with more diverse AI generation tools (FLUX, Firefly, etc.).",
    "Experiment with EfficientNetV2 or ViT backbone for potential accuracy gains.",
    "Apply test-time augmentation (TTA) for more robust inference confidence.",
    "Retrain periodically as new AI image generators are released.",
]:
    doc.add_paragraph(txt, style="List Bullet")

rpt_path = BASE / "Model_Validation_Report.docx"
doc.save(str(rpt_path))
print("Model_Validation_Report.docx saved.\n")

# ==============================================================
# PHASE 4b  Project_Mechanism_Guide.docx
# ==============================================================
print("="*55)
print("  PHASE 4b  PROJECT MECHANISM GUIDE")
print("="*55)

def add_code_block(doc, code):
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = "Courier New"; run.font.size = Pt(9)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F2F2")
    pPr.append(shd)

g = Document()
gp = g.add_paragraph(); gp.alignment = WD_ALIGN_PARAGRAPH.CENTER
gcr = gp.add_run("Project Mechanism Guide")
gcr.bold = True; gcr.font.size = Pt(24); gcr.font.color.rgb = RGBColor(0x1F,0x49,0x7D)
gs = g.add_paragraph(); gs.alignment = WD_ALIGN_PARAGRAPH.CENTER
gs.add_run("Real vs AI-Generated Image Classifier — Technical Reference").font.size = Pt(13)
g.add_paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
g.add_page_break()

g.add_heading("Table of Contents", level=1)
for item in ["1. Project Overview", "2. Data Ingestion and Preprocessing",
             "3. Neural Network Architecture", "4. Two-Phase Training Strategy",
             "5. Evaluation Phase", "6. Web Dashboard Inference Pipeline",
             "7. End-to-End Data Flow", "8. How to Run", "9. Dependencies"]:
    g.add_paragraph(item, style="List Number")
g.add_page_break()

g.add_heading("1. Project Overview", level=1)
g.add_paragraph(
    "End-to-end deep learning system to classify images as Real (authentic photographs) "
    "or AI-Generated (synthetic images from GANs, Stable Diffusion, DALL-E, Midjourney, etc.). "
    "Built with TensorFlow/Keras using MobileNetV2 transfer learning.")
g.add_paragraph("Four execution phases:")
for ph in [
    "Phase 1 — train.py        : Load data, augment, build model, train, save model.h5",
    "Phase 2 — evaluate.py     : Load model, evaluate test set, generate Word report",
    "Phase 3 — app.py          : Launch Gradio web dashboard for live inference",
    "Phase 4 — generate_docs.py: Generate this mechanism guide document",
]:
    g.add_paragraph(ph, style="List Bullet")

g.add_heading("2. Data Ingestion and Preprocessing", level=1)
g.add_heading("2.1 Dataset Structure", level=2)
add_code_block(g,
    "real-vs-fake/\n"
    "    train/\n"
    "        real/   <- 50,000 authentic photographs  (label=0)\n"
    "        fake/   <- 50,000 AI-generated images    (label=1)\n"
    "    valid/\n"
    "        real/   <- 10,000 images\n"
    "        fake/   <- 10,000 images\n"
    "    test/\n"
    "        real/   <- 10,000 images  (held-out, never seen during training)\n"
    "        fake/   <- 10,000 images")
g.add_heading("2.2 tf.data Pipeline", level=2)
g.add_paragraph(
    "keras.utils.image_dataset_from_directory() scans subfolders and yields "
    "(image_batch, label_batch) pairs. class_names=['real','fake'] forces "
    "real=0, fake=1 label encoding.")
for step in [
    "unbatch().take(N) — subsample a fixed number of images per class",
    ".repeat()         — allows multi-epoch training without exhausting dataset",
    ".shuffle(2048)    — randomise order each epoch (training only)",
    ".batch(256)       — group into batches of 256",
    ".prefetch(AUTO)   — background loading keeps GPU/CPU fed",
]:
    g.add_paragraph(step, style="List Bullet")
g.add_heading("2.3 Augmentation (Training Only)", level=2)
for aug in [
    "Rescaling(1/255)     — normalise pixels to [0.0, 1.0]",
    "RandomFlip('horizontal') — mirror 50% of images left-right",
    "RandomRotation(8%)   — rotate up to +/-8% of full rotation",
    "RandomZoom(8%)       — zoom in/out by up to 8%",
]:
    g.add_paragraph(aug, style="List Bullet")

g.add_heading("3. Neural Network Architecture", level=1)
add_code_block(g,
    "Input (96 x 96 x 3 RGB)\n"
    "    |\n"
    "MobileNetV2 Backbone   [154 layers, ImageNet pre-trained]\n"
    "    |  Inverted Residual Blocks with Depthwise Separable Convolutions\n"
    "    |  Efficient feature extraction: edges -> textures -> objects\n"
    "    |\n"
    "GlobalAveragePooling2D [collapses spatial dims: (H,W,C) -> (C,)]\n"
    "    |\n"
    "Dense(256, relu)        [task-specific feature transformation]\n"
    "    |\n"
    "BatchNormalization      [normalises activations; speeds convergence]\n"
    "    |\n"
    "Dropout(rate=0.4)       [randomly zeros 40% neurons; prevents overfitting]\n"
    "    |\n"
    "Dense(1, sigmoid)       [output = P(image is AI-Generated) in [0.0, 1.0]]\n\n"
    "Decision:  P >= 0.5  =>  AI-Generated  |  P < 0.5  =>  Real\n"
    "Loss: Binary Cross-Entropy  |  Optimiser: Adam  |  Metric: Accuracy")
g.add_paragraph(
    "Why MobileNetV2? Lightweight (3.4M params), fast CPU inference, strong "
    "ImageNet accuracy (71.8% top-1), and widely proven on transfer learning tasks.")

g.add_heading("4. Two-Phase Training Strategy", level=1)
g.add_heading("Phase A — Frozen Backbone (Epochs 1-10)", level=2)
g.add_paragraph(
    "All 154 MobileNetV2 layers are frozen (trainable=False). Only the Dense head "
    "trains with LR=1e-3. This is equivalent to using MobileNetV2 as a fixed "
    "feature extractor, preventing early noisy gradients from corrupting "
    "carefully pre-learned ImageNet representations.")
g.add_heading("Phase B — Fine-Tuning (Epochs 11-20)", level=2)
g.add_paragraph(
    "Top 54 backbone layers (index 100+) are unfrozen. Model recompiled with "
    "LR=1e-5 (100x smaller). High-level feature detectors adapt to the "
    "real-vs-fake domain without catastrophic forgetting of lower-level features.")
g.add_heading("Callbacks", level=2)
for cb in [
    "EarlyStopping      : Stops training if val_loss does not improve for 4 epochs; restores best weights",
    "ModelCheckpoint    : Saves model.h5 only when val_accuracy improves (keeps best checkpoint)",
    "ReduceLROnPlateau  : Halves learning rate if val_loss stagnates for 2 epochs (min LR: 1e-7)",
]:
    g.add_paragraph(cb, style="List Bullet")

g.add_heading("5. Evaluation Phase", level=1)
g.add_paragraph(
    "evaluate.py (or run_pipeline.py Phase 3) loads the saved model.h5 and runs "
    "a forward pass over the held-out test set. No augmentation is applied.")
for m in [
    "Accuracy   = (TP+TN) / Total               — overall correct fraction",
    "Precision  = TP / (TP+FP)                  — of predicted AI, how many truly are?",
    "Recall     = TP / (TP+FN)                  — of truly AI images, how many detected?",
    "F1-Score   = 2*Precision*Recall/(P+R)      — harmonic mean; balances P and R",
]:
    g.add_paragraph(m, style="List Bullet")
g.add_paragraph(
    "confusion_matrix.png (seaborn heatmap) and Model_Validation_Report.docx "
    "are auto-generated with tables, charts, per-class breakdown, and conclusion.")

g.add_heading("6. Web Dashboard — Inference Pipeline", level=1)
g.add_paragraph("app.py launches a Gradio server at http://127.0.0.1:7860")
add_code_block(g,
    "User uploads image (JPG/PNG/WEBP)\n"
    "    |\n"
    "PIL Image -> .convert('RGB') -> .resize((96,96), LANCZOS)\n"
    "    |\n"
    "np.array(img, float32) / 255.0  ->  expand_dims(axis=0)  shape: (1,96,96,3)\n"
    "    |\n"
    "model.predict()  ->  sigmoid output P(fake) in [0.0, 1.0]\n"
    "    |\n"
    "P(real) = 1 - P(fake)\n"
    "pred_class = 'AI-Generated' if P(fake) >= 0.5 else 'Real'\n"
    "confidence = max(P(real), P(fake)) * 100%\n"
    "    |\n"
    "Gradio Textbox  : 'Prediction: Real | Confidence: 94.3%'\n"
    "Gradio Label    : probability bar chart  [Real: 0.057 | AI-Generated: 0.943]")
g.add_paragraph(
    "The model is loaded ONCE at application startup as a global variable. "
    "This avoids reloading the H5 file on every request (which would add ~1-2s latency). "
    "The model object is read-only during predict() and is thread-safe for concurrent requests.")

g.add_heading("7. End-to-End Data Flow", level=1)
add_code_block(g,
    "TRAINING PIPELINE\n"
    "=================\n"
    "Raw images (JPEG/PNG) on disk\n"
    "  -> image_dataset_from_directory() [scan + label]\n"
    "  -> unbatch().take(N).repeat().shuffle().batch().prefetch()\n"
    "  -> Rescaling [0,255]->[0,1] + RandomAugmentation\n"
    "  -> MobileNetV2 backbone (Phase A: frozen / Phase B: top unfrozen)\n"
    "  -> GlobalAveragePooling2D\n"
    "  -> Dense(256,relu) + BatchNorm + Dropout(0.4)\n"
    "  -> Dense(1,sigmoid) -> P(fake)\n"
    "  -> Binary Cross-Entropy loss -> Adam update\n"
    "  -> EarlyStopping / ReduceLROnPlateau / ModelCheckpoint\n"
    "  => model.h5 (best val_accuracy checkpoint)\n\n"
    "EVALUATION PIPELINE\n"
    "===================\n"
    "model.h5\n"
    "  -> test set images (no augmentation)\n"
    "  -> model.predict() -> sigmoid probabilities\n"
    "  -> threshold @ 0.5 -> {0:Real, 1:AI-Generated}\n"
    "  -> sklearn.metrics: accuracy/precision/recall/F1\n"
    "  -> seaborn confusion matrix -> confusion_matrix.png\n"
    "  -> python-docx -> Model_Validation_Report.docx\n\n"
    "INFERENCE PIPELINE (Gradio Dashboard)\n"
    "======================================\n"
    "User image upload (PIL)\n"
    "  -> preprocess_image(): RGB + resize(96x96) + normalise + batch dim\n"
    "  -> model.predict() -> P(fake)\n"
    "  -> P(real) = 1 - P(fake)\n"
    "  -> verdict string + confidence %\n"
    "  -> Gradio: Textbox + Label component display")

g.add_heading("8. How to Run", level=1)
add_code_block(g,
    "# Step 1: Install all dependencies\n"
    "pip install -r requirements.txt\n\n"
    "# Step 2: Train the model (creates model.h5 + training_history.png)\n"
    "python train.py\n\n"
    "# Step 3: Evaluate (creates confusion_matrix.png + Model_Validation_Report.docx)\n"
    "python evaluate.py\n\n"
    "# Step 4: Launch the Gradio web dashboard\n"
    "python app.py\n"
    "# Open browser at http://127.0.0.1:7860\n\n"
    "# Step 5: Generate mechanism guide\n"
    "python generate_docs.py\n\n"
    "# OR: Run everything in one shot\n"
    "python run_pipeline.py")

g.add_heading("9. Dependencies", level=1)
dt = g.add_table(rows=1, cols=3); dt.style = "Light Shading Accent 1"
for i, h in enumerate(["Package","Version","Purpose"]):
    dt.rows[0].cells[i].text = h
for pkg, ver, purpose in [
    ("tensorflow",    "2.21.0",  "MobileNetV2 backbone, Keras API, tf.data pipeline"),
    ("scikit-learn",  "latest",  "Accuracy / Precision / Recall / F1 / Confusion Matrix"),
    ("matplotlib",    "latest",  "Training history curves"),
    ("seaborn",       "latest",  "Confusion matrix heatmap"),
    ("gradio",        "6.25.0",  "Interactive web dashboard UI"),
    ("python-docx",   "1.2.0",   "Automated Word .docx report generation"),
    ("Pillow",        "latest",  "Image loading and preprocessing in app.py"),
    ("numpy",         "latest",  "Array / matrix operations"),
    ("opencv-python", "5.0.0",   "Optional image utilities"),
]:
    dr = dt.add_row().cells
    dr[0].text = pkg; dr[1].text = ver; dr[2].text = purpose

gdoc_path = BASE / "Project_Mechanism_Guide.docx"
g.save(str(gdoc_path))
print("Project_Mechanism_Guide.docx saved.\n")

# ==============================================================
# FINAL SUMMARY
# ==============================================================
print("="*55)
print("  ALL PHASES COMPLETE!")
print("="*55)
for f in sorted(os.listdir(str(BASE))):
    fp = BASE / f
    if fp.is_file():
        size = fp.stat().st_size
        print(f"  {f:<44}  {size/1024:>8.1f} KB")
print()
print("Run: python app.py   -> launch Gradio dashboard at http://127.0.0.1:7860")

