import os, pathlib, random, time, datetime
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics as skm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# Seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

BASE_DIR    = pathlib.Path(r"c:/Users/ISHWARIYA/Downloads/nndl prjt")
DATA_DIR    = BASE_DIR / "real-vs-fake"
MODEL_PATH  = BASE_DIR / "model.pth"
REPORT_PATH = BASE_DIR / "Model_Validation_Report.docx"
GUIDE_PATH  = BASE_DIR / "Project_Mechanism_Guide.docx"
CM_PATH     = BASE_DIR / "confusion_matrix.png"
HIST_PATH   = BASE_DIR / "training_history.png"

IMG_SIZE   = 96
BATCH_SIZE = 128
EPOCHS     = 5
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print(f"  STEP 1: PREPARING BALANCED PYTORCH DATASETS (Device: {DEVICE})")
print("=" * 60)

class RealVsFakeDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

def build_split_data(split_name, n_per_class):
    real_paths = [(str(p), 0.0) for p in (DATA_DIR / split_name / "real").glob("*.jpg")]
    fake_paths = [(str(p), 1.0) for p in (DATA_DIR / split_name / "fake").glob("*.jpg")]
    
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    
    combined = real_paths[:n_per_class] + fake_paths[:n_per_class]
    random.shuffle(combined)
    
    paths  = [x[0] for x in combined]
    labels = [x[1] for x in combined]
    print(f"[{split_name.upper():<5}] Samples: {len(paths)} (Real: {n_per_class}, Fake: {n_per_class})")
    return paths, labels

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_paths, train_labels = build_split_data("train", 10000)
val_paths, val_labels     = build_split_data("valid", 2500)
test_paths, test_labels   = build_split_data("test", 2500)

train_loader = DataLoader(RealVsFakeDataset(train_paths, train_labels, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(RealVsFakeDataset(val_paths, val_labels, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(RealVsFakeDataset(test_paths, test_labels, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print("\n" + "=" * 60)
print("  STEP 2: DEFINING TRANSFER LEARNING MODEL (MobileNetV2)")
print("=" * 60)

weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)

# Freeze lower layers, unfreeze top feature blocks
for param in model.features[:-4].parameters():
    param.requires_grad = False
for param in model.features[-4:].parameters():
    param.requires_grad = True

# Custom classification head
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(model.last_channel, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.3),
    nn.Linear(256, 1)
)

model = model.to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1, verbose=True)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params     = sum(p.numel() for p in model.parameters())
print(f"Total Parameters     : {total_params:,}")
print(f"Trainable Parameters : {trainable_params:,}")

print("\n" + "=" * 60)
print(f"  STEP 3: TRAINING FOR {EPOCHS} EPOCHS")
print("=" * 60)

history = {"train_acc": [], "train_loss": [], "val_acc": [], "val_loss": []}
best_val_acc = 0.0

t_start = time.time()
for epoch in range(1, EPOCHS + 1):
    # Training phase
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, targets in train_loader:
        imgs, targets = imgs.to(DEVICE), targets.to(DEVICE).unsqueeze(1)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        running_loss += loss.item() * targets.size(0)
    
    train_acc = correct / total
    train_loss = running_loss / total
    
    # Validation phase
    model.eval()
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE).unsqueeze(1)
            logits = model(imgs)
            loss = criterion(logits, targets)
            
            preds = (torch.sigmoid(logits) >= 0.5).float()
            val_correct += (preds == targets).sum().item()
            val_total += targets.size(0)
            val_running_loss += loss.item() * targets.size(0)
            
    val_acc = val_correct / val_total
    val_loss = val_running_loss / val_total
    
    scheduler.step(val_acc)
    
    history["train_acc"].append(train_acc)
    history["train_loss"].append(train_loss)
    history["val_acc"].append(val_acc)
    history["val_loss"].append(val_loss)
    
    print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), str(MODEL_PATH))
        print(f"  --> Checkpoint saved (Val Acc improved to {val_acc*100:.2f}%)")

print(f"\nTraining completed in {time.time() - t_start:.1f}s | Best Val Acc: {best_val_acc*100:.2f}%")

# Plot training curves
epochs_range = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Training & Validation History — Real vs AI-Generated Classifier", fontsize=14)

axes[0].plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o", color="#1f77b4", lw=2)
axes[0].plot(epochs_range, history["val_acc"], label="Val Accuracy", marker="s", color="#ff7f0e", lw=2)
axes[0].set_title("Model Accuracy Across Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, history["train_loss"], label="Train Loss", marker="o", color="#1f77b4", lw=2)
axes[1].plot(epochs_range, history["val_loss"], label="Val Loss", marker="s", color="#ff7f0e", lw=2)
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

# Load best checkpoint for evaluation
model.load_state_dict(torch.load(str(MODEL_PATH), map_location=DEVICE))
model.eval()

all_preds = []
all_probs = []
all_targets = []

with torch.no_grad():
    for imgs, targets in test_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_targets.extend(targets.numpy().astype(int))

y_true = np.array(all_targets)
y_pred = np.array(all_preds)
y_prob = np.array(all_probs)

acc  = skm.accuracy_score(y_true, y_pred)
prec = skm.precision_score(y_true, y_pred, zero_division=0)
rec  = skm.recall_score(y_true, y_pred, zero_division=0)
f1   = skm.f1_score(y_true, y_pred, zero_division=0)

print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
print(f"Precision : {prec:.4f} ({prec*100:.2f}%)")
print(f"Recall    : {rec:.4f} ({rec*100:.2f}%)")
print(f"F1-Score  : {f1:.4f} ({f1*100:.2f}%)")
print("\nDetailed Classification Report:\n")
print(skm.classification_report(y_true, y_pred, target_names=["Real", "AI-Generated"]))

# Confusion Matrix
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
    "This report provides a comprehensive performance validation of the deep learning image classifier "
    "developed to distinguish authentic photographs ('Real') from synthetically generated images "
    "('AI-Generated'). The system leverages transfer learning on a fine-tuned MobileNetV2 architecture."
)

doc.add_heading("2. Dataset & Model Specifications", level=1)
tbl_spec = doc.add_table(rows=1, cols=2)
tbl_spec.style = "Light Shading Accent 1"
tbl_spec.rows[0].cells[0].text = "Parameter"
tbl_spec.rows[0].cells[1].text = "Value"

specs = [
    ("Model Architecture", "MobileNetV2 (Pre-trained on ImageNet-1K)"),
    ("Classification Head", "Linear(1280, 256) + BatchNorm1d + ReLU + Dropout(0.3) + Linear(256, 1)"),
    ("Input Resolution", f"{IMG_SIZE} x {IMG_SIZE} x 3 (RGB Normalized)"),
    ("Training Split", f"{len(train_labels):,} balanced samples (10,000 Real, 10,000 AI-Generated)"),
    ("Validation Split", f"{len(val_labels):,} balanced samples (2,500 Real, 2,500 AI-Generated)"),
    ("Test Split", f"{len(test_labels):,} balanced samples (2,500 Real, 2,500 AI-Generated)"),
    ("Loss Function", "Binary Cross-Entropy with Logits (BCEWithLogitsLoss)"),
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
    "The confusion matrix below details the distribution of true vs predicted labels on the unseen test set:"
)
if CM_PATH.exists():
    doc.add_picture(str(CM_PATH), width=Inches(4.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()

doc.add_heading("5. Per-Class Classification Report", level=1)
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

doc.add_heading("6. Conclusion & Recommendations", level=1)
quality = "high-performing" if acc >= 0.85 else ("effective" if acc >= 0.75 else "functional")
doc.add_paragraph(
    f"The model demonstrated {quality} generalisation capability on unseen data, achieving "
    f"an accuracy of {acc*100:.2f}% and an F1-Score of {f1*100:.2f}%. Transfer learning with "
    "MobileNetV2 effectively identifies structural artifacts that distinguish AI-generated imagery."
)
doc.add_paragraph("Recommendations for continuous improvement:", style="List Bullet")
for item in [
    "Incorporate real-time inference latency monitoring in the web interface.",
    "Periodically fine-tune the model weights as newer generative models emerge.",
    "Utilize test-time augmentation (TTA) for borderline image inputs."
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
    "| 1. Ingestion: Balanced JPEG Loading -> Normalization -> Augmentation    |\n"
    "| 2. Backbone : MobileNetV2 (ImageNet) -> Fine-Tuned Top Layers           |\n"
    "| 3. Head     : Dropout(0.3) -> Linear(256) -> BatchNorm1d -> Linear(1)   |\n"
    "| 4. Training : Adam(1e-4) -> BCEWithLogitsLoss -> Checkpointing          |\n"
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
    "  1. PIL RGB Loading : Reads any JPG/PNG/WEBP image into 3 channels.\n"
    "  2. Resizing        : Standardizes to 96x96 px.\n"
    "  3. Tensor Transform: Scales pixels from [0, 255] to [0.0, 1.0].\n"
    "  4. Normalization   : Applies ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225].\n"
    "  5. Augmentation    : Random horizontal flips and rotations (+-8%) for training."
)

guide.add_heading("3. Neural Network Backbone & Transfer Learning", level=1)
guide.add_paragraph(
    "MobileNetV2 is employed as the feature extraction backbone. It utilizes inverted residual blocks "
    "with depthwise separable convolutions, providing high representational capacity with low parameter count."
)
add_code_box(guide,
    "Layer Connectivity:\n"
    "Input (96x96x3 RGB Normalized)\n"
    "    |\n"
    "MobileNetV2 Backbone (top 4 inverted residual blocks unfrozen for fine-tuning)\n"
    "    |\n"
    "Dropout(0.3)\n"
    "    |\n"
    "Linear(1280, 256)        --> Feature compression\n"
    "    |\n"
    "BatchNorm1d(256)         --> Stabilizes activation distribution\n"
    "    |\n"
    "ReLU(inplace=True)\n"
    "    |\n"
    "Dropout(0.3)             --> Regularization\n"
    "    |\n"
    "Linear(256, 1)           --> Output logit (Sigmoid gives probability P(AI-Generated))"
)

guide.add_heading("4. Training Strategy & Hyperparameter Configuration", level=1)
guide.add_paragraph(
    "Training is executed using the Adam optimizer with a learning rate of 1e-4 and BCEWithLogitsLoss. "
    "A ReduceLROnPlateau scheduler dynamically reduces the learning rate when validation accuracy plateaus."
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
    "The interactive web dashboard (app.py) provides a clean interface for image classification. "
    "When an image is uploaded:\n"
    "  1. Image is loaded via PIL, converted to RGB, and resized to 96x96.\n"
    "  2. Normalization transforms are applied.\n"
    "  3. PyTorch runs a forward pass under torch.no_grad().\n"
    "  4. Sigmoid activation calculates probability P.\n"
    "  5. If P >= 0.50 -> 'AI-Generated' with confidence P*100%.\n"
    "  6. If P < 0.50 -> 'Real' with confidence (1-P)*100%."
)

guide.add_heading("7. Execution Instructions", level=1)
add_code_box(guide,
    "# 1. Install dependencies\n"
    "pip install -r requirements.txt\n\n"
    "# 2. Launch the Gradio Web Dashboard\n"
    "python app.py\n\n"
    "# Open browser at: http://127.0.0.1:7860"
)

guide.save(str(GUIDE_PATH))
print(f"Saved: {GUIDE_PATH.name}")

print("\n" + "=" * 60)
print("  ALL STEPS COMPLETED SUCCESSFULLY!")
print("=" * 60)
for f_name in sorted(os.listdir(str(BASE_DIR))):
    fp = BASE_DIR / f_name
    if fp.is_file():
        print(f"  {f_name:<40} {fp.stat().st_size/1024:>8.1f} KB")
