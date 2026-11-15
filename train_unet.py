import random
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    r"C:\Users\SIDDIQ\Downloads\archive\dataset"
)

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "training_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.001
THRESHOLD = 0.5
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 55)
print("SAR OIL SPILL DETECTION - U-NET TRAINING")
print("=" * 55)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. DATASET
# ============================================================

class SARDataset(Dataset):

    def __init__(self, image_dir, mask_dir, augment=False):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.augment = augment

        self.samples = []

        images = sorted(
            self.image_dir.glob("*.png"),
            key=lambda p: int(p.stem)
            if p.stem.isdigit()
            else p.stem
        )

        for image_path in images:

            mask_path = self.mask_dir / image_path.name

            if mask_path.exists():
                self.samples.append(
                    (image_path, mask_path)
                )

        print(
            f"Loaded {len(self.samples)} image-mask pairs"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        image = np.array(
            image, dtype=np.float32
        ) / 255.0

        # White = oil spill
        # Black = background

        mask = np.array(mask, dtype=np.uint8)

        mask = (mask > 127).astype(np.float32)

        # Data augmentation

        if self.augment:

            if random.random() > 0.5:

                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()

            if random.random() > 0.5:

                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()

            if random.random() > 0.5:

                image = np.rot90(image).copy()
                mask = np.rot90(mask).copy()

        image = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        mask = torch.from_numpy(
            mask.copy()
        ).unsqueeze(0)

        return image, mask


# ============================================================
# 3. U-NET ARCHITECTURE
# ============================================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.MaxPool2d(2)

        # Encoder

        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)

        # Bottleneck

        self.bottleneck = DoubleConv(128, 256)

        # Decoder

        self.up4 = nn.ConvTranspose2d(
            256, 128, 2, stride=2
        )

        self.dec4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )

        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(
            32, 16, 2, stride=2
        )

        self.dec1 = DoubleConv(32, 16)

        self.output = nn.Conv2d(
            16, 1, kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        b = self.bottleneck(
            self.pool(e4)
        )

        d4 = self.up4(b)
        d4 = self.dec4(
            torch.cat([d4, e4], dim=1)
        )

        d3 = self.up3(d4)
        d3 = self.dec3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = self.up2(d3)
        d2 = self.dec2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)
        d1 = self.dec1(
            torch.cat([d1, e1], dim=1)
        )

        return self.output(d1)


# ============================================================
# 4. LOSS FUNCTION
# ============================================================

def dice_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    smooth = 1.0

    intersection = (
        probabilities * targets
    ).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice = (
        2 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1 - dice.mean()


def combined_loss(logits, targets):

    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets
    )

    return bce + dice_loss(logits, targets)


# ============================================================
# 5. METRICS
# ============================================================

def calculate_metrics(model, loader):

    model.eval()

    tp = 0
    fp = 0
    fn = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            with autocast(
                device_type="cuda",
                enabled=(DEVICE.type == "cuda")
            ):

                logits = model(images)

            predictions = (
                torch.sigmoid(logits) > THRESHOLD
            )

            targets = masks > 0.5

            tp += (
                predictions & targets
            ).sum().item()

            fp += (
                predictions & ~targets
            ).sum().item()

            fn += (
                ~predictions & targets
            ).sum().item()

    precision = tp / (tp + fp + 1e-8)

    recall = tp / (tp + fn + 1e-8)

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + 1e-8
    )

    iou = tp / (
        tp + fp + fn + 1e-8
    )

    return {
        "Precision": precision,
        "Recall": recall,
        "Dice": dice,
        "IoU": iou
    }


# ============================================================
# 6. LOAD TRAINING DATA
# ============================================================

print("\nLoading dataset...")

train_dataset = SARDataset(
    DATA_DIR / "train" / "sentinel" / "image",
    DATA_DIR / "train" / "sentinel" / "label",
    augment=True
)

validation_dataset = SARDataset(
    DATA_DIR / "train" / "sentinel" / "image",
    DATA_DIR / "train" / "sentinel" / "label",
    augment=False
)

# Reproducible 85:15 split

total = len(train_dataset)

train_size = int(0.85 * total)

generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    total,
    generator=generator
).tolist()

train_indices = indices[:train_size]

val_indices = indices[train_size:]

train_subset = Subset(
    train_dataset,
    train_indices
)

validation_subset = Subset(
    validation_dataset,
    val_indices
)

print("\nTraining samples:", len(train_subset))
print("Validation samples:", len(validation_subset))


# ============================================================
# 7. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    validation_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 8. MODEL INITIALISATION
# ============================================================

model = UNet().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)

best_dice = -1.0

history = {
    "train_loss": [],
    "val_dice": [],
    "val_iou": []
}


# ============================================================
# 9. TRAINING LOOP
# ============================================================

print("\nStarting U-Net training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, masks in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

            loss = combined_loss(
                outputs,
                masks
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = (
        running_loss / len(train_loader)
    )

    metrics = calculate_metrics(
        model,
        val_loader
    )

    history["train_loss"].append(
        average_loss
    )

    history["val_dice"].append(
        metrics["Dice"]
    )

    history["val_iou"].append(
        metrics["IoU"]
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    print(
        "Training loss:",
        round(average_loss, 4)
    )

    print(
        "Validation Dice:",
        round(metrics["Dice"], 4)
    )

    print(
        "Validation IoU:",
        round(metrics["IoU"], 4)
    )

    # Save best model

    if metrics["Dice"] > best_dice:

        best_dice = metrics["Dice"]

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "validation_dice": best_dice,
                "threshold": THRESHOLD
            },
            MODEL_DIR / "best_unet.pth"
        )

        print("Best model saved!")


# ============================================================
# 10. TRAINING GRAPH
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    [1 - x for x in history["val_dice"]],
    label="Validation Dice Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("U-Net Training Performance")

plt.legend()

plt.grid(True)

plt.savefig(
    RESULT_DIR / "training_graph.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. LOAD BEST MODEL
# ============================================================

print("\nLoading best model...")

checkpoint = torch.load(
    MODEL_DIR / "best_unet.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

print("\nLoading independent test dataset...")

test_dataset = SARDataset(
    DATA_DIR / "test" / "sentinel" / "image",
    DATA_DIR / "test" / "sentinel" / "label",
    augment=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_metrics = calculate_metrics(
    model,
    test_loader
)

print("\n" + "=" * 45)
print("FINAL TEST RESULTS")
print("=" * 45)

for name, value in test_metrics.items():

    print(
        f"{name}: {value * 100:.2f}%"
    )

print(
    "Best epoch:",
    checkpoint["epoch"]
)


# ============================================================
# 13. SAVE TEST METRICS
# ============================================================

with open(
    RESULT_DIR / "test_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(
        ["Metric", "Score"]
    )

    for name, value in test_metrics.items():

        writer.writerow(
            [name, value]
        )


# ============================================================
# 14. SAVE PREDICTION COMPARISON
# ============================================================

print("\nGenerating prediction visualisations...")

model.eval()

images, masks = next(iter(test_loader))

images = images.to(DEVICE)

with torch.no_grad():

    with autocast(
        device_type="cuda",
        enabled=(DEVICE.type == "cuda")
    ):

        predictions = torch.sigmoid(
            model(images)
        )

predictions = (
    predictions > THRESHOLD
).float().cpu().numpy()

images = images.cpu().numpy()

masks = masks.numpy()

count = min(6, len(images))

fig, axes = plt.subplots(
    count,
    3,
    figsize=(10, 3 * count)
)

if count == 1:

    axes = np.expand_dims(
        axes,
        axis=0
    )

for i in range(count):

    axes[i, 0].imshow(
        images[i, 0],
        cmap="gray"
    )

    axes[i, 0].set_title(
        "SAR Image"
    )

    axes[i, 1].imshow(
        masks[i, 0],
        cmap="gray"
    )

    axes[i, 1].set_title(
        "Ground Truth"
    )

    axes[i, 2].imshow(
        predictions[i, 0],
        cmap="gray"
    )

    axes[i, 2].set_title(
        "U-Net Prediction"
    )

    for ax in axes[i]:

        ax.axis("off")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "prediction_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n" + "=" * 55)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 55)

print(
    "Best model:",
    MODEL_DIR / "best_unet.pth"
)

print(
    "Training graph:",
    RESULT_DIR / "training_graph.png"
)

print(
    "Prediction comparison:",
    RESULT_DIR / "prediction_comparison.png"
)

print(
    "Test metrics:",
    RESULT_DIR / "test_metrics.csv"
)
