import argparse
import copy
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from prepare import load_data

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Samples(Dataset):
    def __init__(self, frame, archive, train):
        self.features = torch.from_numpy(np.stack(frame.features))
        self.labels = frame.label.to_numpy(dtype=np.float32)
        self.images = frame.image.tolist() if "image" in frame else None
        self.archive = archive
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=.15, contrast=.15) if train else nn.Identity(),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.empty(0)
        if self.images is not None:
            with self.archive.open(self.images[index]) as stream, Image.open(stream) as source:
                image = self.transform(source.convert("RGB"))
        return image, self.features[index], self.labels[index]


class Detector(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.vision = None
        self.url = None
        channels = 0
        if kind == "resnet18":
            self.vision = models.resnet18(weights=None)
            self.vision.fc = nn.Identity()
            channels += 512
        elif kind == "cnn":
            layers = []
            previous = 3
            for size in (32, 64, 128, 192):
                layers.extend((nn.Conv2d(previous, size, 3, padding=1, bias=False),
                               nn.BatchNorm2d(size), nn.ReLU(), nn.MaxPool2d(2)))
                previous = size
            self.vision = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            channels += previous
        if kind == "mlp":
            self.url = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.ReLU(),
                                     nn.Dropout(.3), nn.Linear(128, 64), nn.ReLU())
            channels += 64
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(channels, 1))

    def forward(self, image, features):
        parts = []
        if self.vision is not None:
            parts.append(self.vision(image))
        if self.url is not None:
            parts.append(self.url(features))
        return self.head(torch.cat(parts, dim=1)).flatten()


def evaluate(model, loader, loss_function, optimizer=None):
    model.train(optimizer is not None)
    truth, scores, total_loss = [], [], 0.
    with torch.set_grad_enabled(optimizer is not None):
        for image, features, label in loader:
            label = label.to(DEVICE, dtype=torch.float32)
            prediction = model(image.to(DEVICE), features.to(DEVICE))
            loss = loss_function(prediction, label)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(label)
            truth.extend(label.cpu().tolist())
            scores.extend(prediction.detach().sigmoid().cpu().tolist())
    return total_loss / len(truth), np.array(truth), np.array(scores)


def metrics(truth, scores):
    decision = scores >= .5
    return {
        "accuracy": accuracy_score(truth, decision),
        "precision": precision_score(truth, decision, zero_division=0),
        "recall": recall_score(truth, decision, zero_division=0),
        "f1": f1_score(truth, decision, zero_division=0),
        "roc_auc": roc_auc_score(truth, scores),
        "confusion_matrix": confusion_matrix(truth, decision, labels=[0, 1]).tolist(),
        "per_class": classification_report(truth, decision, labels=[0, 1],
                                           output_dict=True, zero_division=0),
    }


def train(kind, frame, archive, args, output, preprocessing):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaders = {
        split: DataLoader(Samples(frame[frame.split == split], archive, split == "train"),
                          batch_size=args.batch, shuffle=split == "train",
                          pin_memory=DEVICE.type == "cuda")
        for split in ("train", "validation", "test")
    }
    width = len(frame.iloc[0].features)
    train_labels = frame.loc[frame.split == "train", "label"]
    positive_weight = None
    if kind != "mlp":
        positive_weight = torch.tensor((train_labels == 0).sum() / (train_labels == 1).sum(),
                                       dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    best = None
    history = []
    for optimizer_type, rate in ((torch.optim.Adam, .001), (torch.optim.RMSprop, .001),
                                 (torch.optim.Adam, .0005)):
        name = f"{optimizer_type.__name__}_{rate}"
        torch.manual_seed(461)
        model = Detector(kind, width).to(DEVICE)
        optimizer = optimizer_type(model.parameters(), lr=rate, weight_decay=1e-4)
        local = None
        for epoch in range(1, args.epochs + 1):
            train_loss, y_train, p_train = evaluate(model, loaders["train"], criterion, optimizer)
            loss, y_val, p_val = evaluate(model, loaders["validation"], criterion)
            accuracy = accuracy_score(y_val, p_val >= .5)
            f1 = f1_score(y_val, p_val >= .5, zero_division=0)
            history.append(dict(setup=name, epoch=epoch, train_loss=train_loss,
                                train_accuracy=accuracy_score(y_train, p_train >= .5),
                                validation_loss=loss, validation_accuracy=accuracy,
                                validation_f1=f1))
            print(f"{kind} {name} epoch {epoch}: val loss={loss:.4f} "
                  f"accuracy={accuracy:.2%} f1={f1:.4f}", flush=True)
            rank = (accuracy, f1, -loss) if kind == "mlp" else (f1, accuracy, -loss)
            if local is None or rank > local[0]:
                local = (rank, epoch, name, copy.deepcopy(model.state_dict()), accuracy)
            if epoch - local[1] >= 6:
                break
        if best is None or local[0] > best[0]:
            best = local
    model.load_state_dict(best[3])
    torch.save({"model": kind, "state_dict": model.cpu().state_dict(), "width": width,
                "threshold": .5, "preprocessing": preprocessing}, output / f"{kind}.pt")
    model.to(DEVICE)
    _, truth, scores = evaluate(model, loaders["test"], criterion)
    result = metrics(truth, scores)
    result.update(setup=best[2], epoch=best[1], validation_accuracy=best[4],
                  accuracy_target_met=bool(result["accuracy"] >= .90),
                  split_counts={split: len(loader.dataset) for split, loader in loaders.items()})
    table = pd.DataFrame(history)
    table.to_csv(output / f"{kind}_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for setup, rows in table.groupby("setup", sort=False):
        axes[0].plot(rows.epoch, rows.validation_loss, label=setup)
        axes[1].plot(rows.epoch, rows.validation_accuracy, label=setup)
    for ax, title in zip(axes, ("Validation loss", "Validation accuracy")):
        ax.set(title=title, xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / f"{kind}_tuning.png", dpi=140)
    plt.close(fig)
    (output / f"{kind}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{kind} test accuracy {result['accuracy']:.2%} | recall {result['recall']:.2%}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "dataset.zip")
    parser.add_argument("--model", choices=["all", "mlp", "cnn", "resnet18"], default="all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE}", flush=True)
    with zipfile.ZipFile(args.archive) as archive:
        frames, preprocessing, audit = load_data(archive)
        (args.output / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit, indent=2), flush=True)
        if args.inspect:
            return
        if args.model != "all" and args.model not in frames:
            parser.error(f"{args.model} is unavailable for this archive.")
        for kind in frames if args.model == "all" else [args.model]:
            train(kind, frames[kind], archive, args, args.output, preprocessing.get(kind, {}))


if __name__ == "__main__":
    main()


