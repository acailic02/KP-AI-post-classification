import copy

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.optim.lr_scheduler import OneCycleLR

from utils.preprocessing import MASK, PAD


def mask_tokens(x, mask_prob=0.15):
    masked = (torch.rand(x.shape, device=x.device) < mask_prob) & (x != PAD)
    return x.masked_fill(masked, MASK), masked


def pretrain_mlm(model, dataloader, lr, epochs, device, verbose=True):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(dataloader), pct_start=0.1)

    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, _ in dataloader:
            x = x.to(device)
            x_masked, masked = mask_tokens(x)
            optimizer.zero_grad()
            loss = criterion(model(x_masked, masked), x[masked])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        losses.append(total_loss / len(dataloader))
        if verbose:
            print(f"MLM epoha {epoch + 1}/{epochs}, loss: {losses[-1]:.4f}")
    return losses


def predict(model, dataloader, device):
    model.eval()
    outputs, targets = [], []
    with torch.no_grad():
        for x, y in dataloader:
            outputs.append(model(x.to(device)).cpu())
            targets.append(y)
    return torch.cat(outputs), torch.cat(targets)


def evaluate_model(model, dataloader, device):
    outputs, y_true = predict(model, dataloader, device)
    y_pred = outputs.argmax(dim=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "loss": nn.functional.cross_entropy(outputs, y_true).item(),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def train_model(model, train_dataloader, val_dataloader, lr, weight_decay, label_smoothing, epochs, patience,
                device, verbose=True, token_dropout=0.0):
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_dataloader), pct_start=0.1)

    history = []
    best_f1, best_state, epochs_without_improvement = 0, None, 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_dataloader:
            x, y = x.to(device), y.to(device)
            if token_dropout > 0:
                x, _ = mask_tokens(x, token_dropout)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        results = evaluate_model(model, val_dataloader, device)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(train_dataloader),
                        **{f"val_{name}": value for name, value in results.items()}})
        if verbose:
            print(f"Epoha {epoch + 1}/{epochs}, trening loss: {history[-1]['train_loss']:.4f}, "
                  f"val loss: {results['loss']:.4f}, val accuracy: {results['accuracy']:.4f}, "
                  f"val macro F1: {results['f1_macro']:.4f}")

        if results["f1_macro"] > best_f1:
            best_f1, best_state = results["f1_macro"], copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == patience:
                break

    model.load_state_dict(best_state)
    return history
