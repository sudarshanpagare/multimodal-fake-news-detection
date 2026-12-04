import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.models as models
from tqdm import tqdm

# Add root directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from backend.config import MODEL_CACHE_DIR
from backend.utils.logger import get_logger

logger = get_logger("model_training")

# Path configuration
TRAINING_DIR = Path(__file__).resolve().parent
BASE_DIR = TRAINING_DIR.parent
PROCESSED_DIR = BASE_DIR / "datasets" / "processed"
IMAGES_DIR = BASE_DIR / "datasets" / "raw" / "images"
WEIGHTS_DIR = BASE_DIR / "backend" / "models" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────
# Model Architectures
# ─────────────────────────────────────────────────────────

class LiarTextClassifier(nn.Module):
    """
    Pure text classification head for the LIAR benchmark.
    Takes 768-dimensional DistilBERT [CLS] text representations and
    classifies statements into REAL or FAKE.
    Strictly text-only: zero placeholder images or visual features attached.
    """
    def __init__(self, text_dim: int = 768, num_classes: int = 2):
        super(LiarTextClassifier, self).__init__()
        self.text_dim = text_dim
        self.classifier_head = nn.Sequential(
            nn.Linear(self.text_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        logger.info(f"Initialized Text-Only Classifier (Text: {text_dim} -> {num_classes})")

    def forward(self, text_embed: torch.Tensor) -> torch.Tensor:
        return self.classifier_head(text_embed)


class VisualFeatureExtractor(nn.Module):
    """
    Extracts 512-dimensional visual features from image tensors.
    Uses frozen ResNet-18 convolutional backbone with L2 normalization.
    Features are strictly extracted from input image pixel arrays with ZERO label dependency.
    Retained for interactive multimodal inference and regression verification.
    """
    def __init__(self, output_dim: int = 512):
        super(VisualFeatureExtractor, self).__init__()
        backbone = models.resnet18(weights=None)
        self.conv_layers = nn.Sequential(*list(backbone.children())[:-1])
        self.output_dim = output_dim

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.conv_layers(image_tensor)
            feat = feat.view(feat.size(0), -1)
            norm = feat.norm(dim=1, keepdim=True).clamp(min=1e-8)
            feat = feat / norm
        return feat


class MultimodalFusionClassifier(nn.Module):
    """
    Multimodal fusion classifier combining text (768) and visual (512) embeddings.
    Used for interactive multi-modal analysis when user provides an image.
    """
    def __init__(self, text_dim: int = 768, visual_dim: int = 512, num_classes: int = 2):
        super(MultimodalFusionClassifier, self).__init__()
        self.fusion_dim = text_dim + visual_dim
        self.classifier_head = nn.Sequential(
            nn.Linear(self.fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        logger.info(f"Initialized Multimodal Fusion Classifier (Text: {text_dim} + Vision: {visual_dim} -> {num_classes})")

    def forward(self, text_embed: torch.Tensor, visual_embed: torch.Tensor) -> torch.Tensor:
        fused_features = torch.cat((text_embed, visual_embed), dim=1)
        return self.classifier_head(fused_features)


# ─────────────────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────────────────

class LiarTextDataset(Dataset):
    """
    Pure text PyTorch dataset loader for LIAR statements and political context.
    No image tensors or placeholders attached.
    """
    def __init__(self, csv_path: Path, text_model_name: str = "distilbert-base-uncased"):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, cache_dir=MODEL_CACHE_DIR)
        self.label_map = {"REAL": 1, "FAKE": 0}
        logger.info(f"Initialized LiarTextDataset from {csv_path.name} with {len(self.df)} text records.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        headline = str(row.get("clean_title", row.get("headline", "")))
        article = str(row.get("article", ""))
        label_str = str(row.get("label", "FAKE"))

        text_inputs = self.tokenizer(
            f"{headline} {article[:300]}", 
            padding="max_length", 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )

        return {
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "label": self.label_map.get(label_str, 0)
        }


class MultimodalNewsDataset(Dataset):
    """
    PyTorch dataset loader supporting paired image tensors when available.
    Retained for interactive upload pipeline & regression tests.
    """
    def __init__(self, csv_path: Path, images_dir: Path, text_model_name: str = "distilbert-base-uncased"):
        self.df = pd.read_csv(csv_path)
        self.images_dir = images_dir
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, cache_dir=MODEL_CACHE_DIR)
        self.label_map = {"REAL": 1, "FAKE": 0}
        self.image_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.image_cache = {}
        logger.info(f"Initialized MultimodalNewsDataset from {csv_path.name} with {len(self.df)} samples.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        headline = str(row.get("clean_title", row.get("headline", "")))
        article = str(row.get("article", ""))
        img_name = str(row.get("image_filename", ""))
        label_str = str(row.get("label", "FAKE"))

        text_inputs = self.tokenizer(
            f"{headline} {article[:300]}", 
            padding="max_length", 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )

        img_path = self.images_dir / img_name
        if img_name and img_name in self.image_cache:
            image_tensor = self.image_cache[img_name]
        elif img_name and img_path.exists():
            try:
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB")
                    image_tensor = self.image_transforms(img_rgb)
                    self.image_cache[img_name] = image_tensor
            except Exception:
                image_tensor = torch.zeros(3, 224, 224)
                self.image_cache[img_name] = image_tensor
        else:
            image_tensor = torch.zeros(3, 224, 224)

        return {
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "image_tensor": image_tensor,
            "label": self.label_map.get(label_str, 0)
        }


# ─────────────────────────────────────────────────────────
# Feature Extraction (Single Pass with Frozen Backbone)
# ─────────────────────────────────────────────────────────

def extract_text_embeddings(dataset: LiarTextDataset, text_backbone, device, batch_size: int = 64, desc: str = "Extracting Text Embeddings"):
    """
    Extracts 768-dim DistilBERT [CLS] representations in a single pass with frozen backbone.
    Returns TensorDataset(text_embeds, labels).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_text = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            text_outputs = text_backbone(input_ids=input_ids, attention_mask=attention_mask)
            text_embeds = text_outputs.last_hidden_state[:, 0, :]

            all_text.append(text_embeds.cpu())
            all_labels.append(labels.cpu())

    return torch.utils.data.TensorDataset(
        torch.cat(all_text, dim=0),
        torch.cat(all_labels, dim=0)
    )


# ─────────────────────────────────────────────────────────
# Main Training Routine
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LIAR Benchmark Text Classifier Trainer")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Patience epochs for early stopping")
    parser.add_argument("--text_backbone", type=str, default="distilbert-base-uncased", help="Text transformer backbone")
    parser.add_argument("--log_dir", type=str, default=str(TRAINING_DIR / "runs"), help="TensorBoard logs directory")
    parser.add_argument("--quick_test", action="store_true", help="Run a quick test on small subset")
    parser.add_argument("--max_train_samples", type=int, default=0, help="Max train samples (0 for full)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    logger.info("Executing LIAR Text Benchmark Training Sequence (TEXT-ONLY, AUDITED)...")

    train_csv = PROCESSED_DIR / "train_paired_multimodal.csv"
    val_csv = PROCESSED_DIR / "val_paired_multimodal.csv"

    if not train_csv.exists() or not val_csv.exists():
        logger.error("Split datasets not found in processed folder. Run download_dataset.py first.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Active Device for Training: {device.type.upper()}")

    train_dataset = LiarTextDataset(train_csv, text_model_name=args.text_backbone)
    val_dataset = LiarTextDataset(val_csv, text_model_name=args.text_backbone)

    if args.quick_test:
        logger.info("Quick test mode: subsetting to 128 train and 32 validation samples...")
        train_dataset.df = train_dataset.df.head(128)
        val_dataset.df = val_dataset.df.head(32)
    elif args.max_train_samples and args.max_train_samples > 0:
        logger.info(f"Subsetting train dataset to {args.max_train_samples} samples...")
        train_dataset.df = train_dataset.df.head(args.max_train_samples)

    # Calculate class weights for imbalance
    train_labels = [train_dataset.label_map.get(str(l), 0) for l in train_dataset.df["label"]]
    n_fake = sum(1 for l in train_labels if l == 0)
    n_real = sum(1 for l in train_labels if l == 1)
    total_samples = len(train_labels)
    if n_fake > 0 and n_real > 0:
        w_fake = total_samples / (2.0 * n_fake)
        w_real = total_samples / (2.0 * n_real)
        class_weights = torch.tensor([w_fake, w_real], dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        logger.info(f"Class weighting applied: FAKE(0)={w_fake:.4f}, REAL(1)={w_real:.4f}")
    else:
        criterion = nn.CrossEntropyLoss()

    logger.info(f"Loading Frozen Text Transformer Backbone: {args.text_backbone}")
    text_backbone = AutoModel.from_pretrained(args.text_backbone, cache_dir=MODEL_CACHE_DIR).to(device)
    text_backbone.eval()

    logger.info("Extracting text features with frozen backbone (single forward pass)...")
    train_tensors = extract_text_embeddings(
        train_dataset, text_backbone, device,
        batch_size=args.batch_size, desc="Extracting Train Features"
    )
    val_tensors = extract_text_embeddings(
        val_dataset, text_backbone, device,
        batch_size=args.batch_size, desc="Extracting Val Features"
    )

    train_loader = DataLoader(train_tensors, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_tensors, batch_size=args.batch_size, shuffle=False)

    model = LiarTextClassifier(text_dim=768, num_classes=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    writer = SummaryWriter(log_dir=args.log_dir)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    logger.info(f"Beginning training loop. Epochs: {args.epochs} | Seed: {args.seed}")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for text_embeds, labels in train_loader:
            text_embeds = text_embeds.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(text_embeds)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            train_loss += loss.item() * batch_size
            _, predicted = torch.max(logits, 1)
            train_total += batch_size
            train_correct += (predicted == labels).sum().item()

        avg_train_loss = train_loss / train_total
        train_acc = (train_correct / train_total) * 100

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for text_embeds, labels in val_loader:
                text_embeds = text_embeds.to(device)
                labels = labels.to(device)

                logits = model(text_embeds)
                loss = criterion(logits, labels)

                batch_size = labels.size(0)
                val_loss += loss.item() * batch_size
                _, predicted = torch.max(logits, 1)
                val_total += batch_size
                val_correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / val_total
        val_acc = (val_correct / val_total) * 100

        train_losses.append(round(avg_train_loss, 4))
        val_losses.append(round(avg_val_loss, 4))
        train_accs.append(round(train_acc, 2))
        val_accs.append(round(val_acc, 2))

        logger.info(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Train Acc={train_acc:.2f}% | Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.2f}%")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_path = WEIGHTS_DIR / "liar_text_model.pt"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_acc": val_acc,
                "seed": args.seed,
                "label_map": {"REAL": 1, "FAKE": 0},
                "version": "3.0-text-only",
                "modality": "text-only",
                "text_dim": 768,
                "num_classes": 2
            }, best_path)
            logger.info(f"Saved best model checkpoint to: {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break

    # Save training statistics
    stats_path = PROCESSED_DIR / "training_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump({
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accs": train_accs,
            "val_accs": val_accs,
            "best_val_loss": round(best_val_loss, 4),
            "final_epoch": len(train_losses),
            "seed": args.seed,
            "modality": "text-only"
        }, f, indent=2)
    logger.info(f"Saved real training stats to: {stats_path}")


if __name__ == "__main__":
    main()
