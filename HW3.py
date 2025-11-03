import os
import re
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim.lr_scheduler
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.datasets import DatasetFolder
import torchvision.models as models
import torchvision.transforms as transforms

# Avoid MKL/OMP conflicts on some environments
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -------------------------------
# Transforms
# -------------------------------
MEAN = [0.5547646880149841, 0.45078927278518677, 0.3434925079345703]
STD = [0.2703065872192383, 0.27314603328704834, 0.2803323566913605]

train_tfm = transforms.Compose(
    [
        transforms.RandomResizedCrop((299, 299)),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0
                )
            ],
            p=0.9,
        ),
        transforms.RandomAffine(
            degrees=30, translate=(0, 0.2), scale=(0.9, 1.1), shear=(6, 9)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ]
)
test_tfm = transforms.Compose(
    [
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ]
)


def image_loader(path):
    return Image.open(path)


class PseudoLabeledDataset(Dataset):
    """A simple dataset wrapper for pseudo-labeled samples."""

    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------
# Dataloader defaults
# -------------------------------
num_workers = 12
DATALOADER_KWARGS = dict(
    pin_memory=True if device == "cuda" else False,
    num_workers=num_workers,
    persistent_workers=True,
    prefetch_factor=4,
)


def make_loader(dataset, batch_size, shuffle, drop_last):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        **DATALOADER_KWARGS,
    )


def get_pseudo_labels(
    teacher_dataset, model, threshold, student_transform, batch_size=64
):
    """Generate pseudo-labels from an unlabeled dataset using the current model."""
    loader = DataLoader(
        teacher_dataset,
        batch_size=batch_size,
        shuffle=False,
        **DATALOADER_KWARGS,
    )
    softmax = nn.Softmax(dim=-1)
    was_training = model.training
    model.eval()
    total_probs = []
    pseudo_labels = []
    for imgs, _ in tqdm(loader, desc="pseudo-labeling"):
        imgs = imgs.to(device, non_blocking=True)
        with torch.no_grad():
            out = model(imgs)
            logits = out[0] if isinstance(out, tuple) else out
            probs = softmax(logits)
        max_prob, max_idx = torch.max(probs, dim=1)
        total_probs.append(max_prob.cpu())
        pseudo_labels.append(max_idx.cpu())
    if was_training:
        model.train()
    total_probs = torch.cat(total_probs, dim=0)
    pseudo_labels = torch.cat(pseudo_labels, dim=0)

    select_idx = [
        i for i in range(len(total_probs)) if total_probs[i].item() > threshold
    ]
    selected_paths = [teacher_dataset.samples[i][0] for i in select_idx]
    selected_labels = [int(pseudo_labels[i].item()) for i in select_idx]
    print(f"Selected {len(selected_paths)} pseudo samples @ threshold={threshold:.3f}")
    return PseudoLabeledDataset(selected_paths, selected_labels, student_transform)


def validate_acc(model, loader):
    """Compute average accuracy over a loader."""
    model.eval()
    accs = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out = model(imgs)
            logits = out[0] if isinstance(out, tuple) else out
            acc = (logits.argmax(dim=-1) == labels).float().mean()
            accs.append(acc)
    return torch.stack(accs).mean().item()


# -------------------------------
# Main (Windows needs this guard for multi-process DataLoader)
# -------------------------------
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True

    # -------------------------------
    # Datasets / Dataloaders
    # -------------------------------
    train_set = DatasetFolder(
        "./food-11/training/labeled",
        loader=image_loader,
        extensions=(".jpg",),
        transform=train_tfm,
    )
    valid_set = DatasetFolder(
        "./food-11/validation",
        loader=image_loader,
        extensions=(".jpg",),
        transform=test_tfm,
    )
    test_set = DatasetFolder(
        "./food-11/testing",
        loader=image_loader,
        extensions=(".jpg",),
        transform=test_tfm,
    )
    unlabeled_teacher = DatasetFolder(
        "./food-11/training/unlabeled",
        loader=image_loader,
        extensions=(".jpg",),
        transform=test_tfm,
    )

    print(f"train_set = {len(train_set)}")
    print(f"valid_set = {len(valid_set)}")
    print(f"test_set  = {len(test_set)}")
    print(f"unlabeled_teacher = {len(unlabeled_teacher)}")

    train_loader = make_loader(train_set, batch_size=64, shuffle=True, drop_last=True)
    valid_loader = make_loader(valid_set, batch_size=64, shuffle=False, drop_last=False)
    test_loader = make_loader(test_set, batch_size=32, shuffle=False, drop_last=False)

    # -------------------------------
    # Device / Model / Optimizer / Scheduler
    # -------------------------------
    model = models.Inception3(num_classes=11, init_weights=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=1e-1, momentum=0.9, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=200, eta_min=1e-5
    )

    # -------------------------------
    # Evaluation utilities
    # -------------------------------
    def evaluate(model, test_loader, epoch):
        """Run inference on test set and write predictions to CSV."""
        model.eval()
        predictions = []
        for imgs, _ in test_loader:
            with torch.no_grad():
                logits = model(imgs.to(device, non_blocking=True))
            predictions.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        os.makedirs("./Inceptionv3", exist_ok=True)
        with open(f"./Inceptionv3/predict_{epoch}.csv", "w") as f:
            f.write("Id,Category\n")
            for i, pred in enumerate(predictions):
                f.write(f"{i},{pred}\n")

    # -------------------------------
    # Checkpoint utils
    # -------------------------------
    checkpoint_dir = Path("./Inceptionv3")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        path, model, optimizer, scheduler, epoch, best_val, acc_trigger, do_semi
    ):
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_val": best_val,
                "acc_trigger": acc_trigger,
                "do_semi": do_semi,
            },
            path,
        )

    def find_latest_numbered_ckpt(dirpath: Path):
        candidates = []
        for p in glob.glob(str(dirpath / "checkpoint_*")):
            m = re.search(r"checkpoint_(\d+)$", p)
            if m:
                candidates.append((p, int(m.group(1))))
        if not candidates:
            return None, None
        return max(candidates, key=lambda x: x[1])

    resume = True
    start_epoch = 0

    # -------------------------------
    # Hyper-params & stateful vars
    # -------------------------------
    n_epochs = 2000
    do_semi = False
    acc_trigger = 0.83
    best_val = 0.0

    train_data_for_epoch = train_set
    train_loader = make_loader(
        train_data_for_epoch, batch_size=64, shuffle=True, drop_last=True
    )

    if resume:
        latest_ckpt_path, latest_epoch = find_latest_numbered_ckpt(checkpoint_dir)
        if latest_ckpt_path is not None:
            print(
                f"[Resume] Found latest checkpoint: {latest_ckpt_path} (epoch={latest_epoch})"
            )
            ckpt = torch.load(latest_ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt.get("epoch", latest_epoch)
            best_val = ckpt.get("best_val", best_val)
            acc_trigger = ckpt.get("acc_trigger", acc_trigger)
            do_semi = ckpt.get("do_semi", do_semi)
            print(
                f"[Resume] start_epoch={start_epoch}, best_val={best_val:.4f}, "
                f"acc_trigger={acc_trigger:.4f}, do_semi={do_semi}"
            )
        else:
            print("[Resume] No numbered checkpoint found. Start from scratch.")

    # -------------------------------
    # Training loop
    # -------------------------------
    for epoch in range(start_epoch, n_epochs):
        print(f"\nEpoch {epoch+1}/{n_epochs}")

        # Semi-supervised step: build pseudo-labeled dataset when triggered
        if do_semi:
            thr = 0.95 - 0.05 * (epoch / n_epochs)
            pseudo_ds = get_pseudo_labels(
                unlabeled_teacher,
                model,
                thr,
                student_transform=train_tfm,
                batch_size=64,
            )
            train_data_for_epoch = ConcatDataset([train_set, pseudo_ds])
            train_loader = make_loader(
                train_data_for_epoch, batch_size=64, shuffle=True, drop_last=True
            )
            do_semi = False

        model.train()
        train_loss_vals, train_accs = [], []
        pbar = tqdm(total=len(train_loader), desc="Train", unit="batch", leave=False)

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, aux_logits = model(imgs)
            loss1 = criterion(logits, labels)
            loss2 = criterion(aux_logits, labels)
            loss = loss1 + 0.4 * loss2 * (1 - (epoch / n_epochs))

            optimizer.zero_grad()
            loss.backward()
            _ = nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            optimizer.step()

            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            train_loss_vals.append(loss.item())
            train_accs.append(acc)

            pbar.set_postfix(
                loss=sum(train_loss_vals) / len(train_loss_vals),
                acc=sum(train_accs) / len(train_accs),
            )
            pbar.update(1)

        pbar.close()
        scheduler.step()

        train_loss = float(np.mean(train_loss_vals))
        train_acc = float(np.mean(train_accs))
        print(f"[ Train ] loss={train_loss:.5f} acc={train_acc:.5f}")

        # -------- Validation --------
        model.eval()
        valid_accs = []
        pbar_val = tqdm(
            total=len(valid_loader), desc="Valid", unit="batch", leave=False
        )
        with torch.no_grad():
            for imgs, labels in valid_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                out = model(imgs)
                logits = out[0] if isinstance(out, tuple) else out
                acc = (logits.argmax(dim=-1) == labels).float().mean().item()
                valid_accs.append(acc)
                pbar_val.set_postfix(acc=sum(valid_accs) / len(valid_accs))
                pbar_val.update(1)
        pbar_val.close()

        val_acc = float(np.mean(valid_accs))
        print(f"[ Valid ] acc={val_acc:.5f}")

        # -------- Save best checkpoint --------
        if val_acc > best_val:
            best_val = val_acc
            os.makedirs("./Inceptionv3", exist_ok=True)
            save_checkpoint(
                "./Inceptionv3/checkpoint_best",
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                best_val=best_val,
                acc_trigger=acc_trigger,
                do_semi=do_semi,
            )
            print(f"Saved best checkpoint (val acc={best_val:.4f})")

        # -------- Semi-supervised trigger update --------
        if val_acc >= acc_trigger:
            do_semi = True
            acc_trigger += 0.01

        # -------- Periodic checkpoint & evaluation --------
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                f"./Inceptionv3/checkpoint_{epoch+1}",
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                best_val=best_val,
                acc_trigger=acc_trigger,
                do_semi=do_semi,
            )
            evaluate(model, test_loader, epoch + 1)

    # -------------------------------
    # Evaluate best checkpoint on test set
    # -------------------------------
    ckpt = torch.load("./Inceptionv3/checkpoint_best", map_location=device)
    model.load_state_dict(ckpt["model"])
    evaluate(model, test_loader, epoch="best")
