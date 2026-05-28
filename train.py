import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings("ignore")

# ── 설정 ──────────────────────────────────────────────
MODEL_NAME = "klue/bert-base"
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

os.makedirs("results", exist_ok=True)
os.makedirs("model", exist_ok=True)


# ── Dataset 클래스 ────────────────────────────────────
class NSMCDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df["document"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(label, dtype=torch.long)
        }


# ── 데이터 로드 ───────────────────────────────────────
def load_data():
    print("데이터 로드 중...")
    train_df = pd.read_csv("train.csv").dropna()
    test_df = pd.read_csv("test.csv").dropna()

    # 샘플링 (빠른 학습을 위해)
    train_df = train_df.sample(n=min(20000, len(train_df)), random_state=42)
    test_df = test_df.sample(n=min(5000, len(test_df)), random_state=42)

    print(f"학습 데이터: {len(train_df)}건")
    print(f"테스트 데이터: {len(test_df)}건")
    print(f"긍정 비율: {train_df['label'].mean():.2%}")

    return train_df, test_df


# ── 학습 함수 ─────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch in tqdm(loader, desc="Training", leave=False):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


# ── 평가 함수 ─────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds = outputs.logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(loader), acc, all_preds, all_labels


# ── 그래프 저장 ───────────────────────────────────────
def save_plots(train_losses, val_losses, train_accs, val_accs, all_preds, all_labels):
    # 학습 곡선
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label="Train Loss", color="#E74C3C", marker="o")
    ax1.plot(val_losses, label="Val Loss", color="#3498DB", marker="o")
    ax1.set_title("Loss Curve", fontsize=14)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(train_accs, label="Train Acc", color="#E74C3C", marker="o")
    ax2.plot(val_accs, label="Val Acc", color="#3498DB", marker="o")
    ax2.set_title("Accuracy Curve", fontsize=14)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150)
    plt.close()
    print("저장: results/training_curves.png")

    # Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["부정", "긍정"],
                yticklabels=["부정", "긍정"])
    plt.title("Confusion Matrix", fontsize=15)
    plt.ylabel("실제"); plt.xlabel("예측")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    plt.close()
    print("저장: results/confusion_matrix.png")


# ── 메인 ──────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  네이버 영화 리뷰 감성 분석 (KoBERT)")
    print("=" * 50)

    train_df, test_df = load_data()

    print("\n토크나이저 & 모델 로드 중...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = model.to(DEVICE)

    train_dataset = NSMCDataset(train_df, tokenizer, MAX_LEN)
    test_dataset = NSMCDataset(test_df, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps
    )

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_acc = 0

    print(f"\n학습 시작! ({EPOCHS} epochs)")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler)
        val_loss, val_acc, all_preds, all_labels = evaluate(model, test_loader)

        train_losses.append(train_loss); val_losses.append(val_loss)
        train_accs.append(train_acc); val_accs.append(val_acc)

        print(f"Epoch [{epoch}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            model.save_pretrained("model/best_model")
            tokenizer.save_pretrained("model/best_model")
            print(f"  ✓ Best model saved! (acc: {best_acc:.4f})")

    print(f"\n최종 테스트 정확도: {best_acc:.4f}")
    print("\n── Classification Report ──")
    print(classification_report(all_labels, all_preds, target_names=["부정", "긍정"]))

    save_plots(train_losses, val_losses, train_accs, val_accs, all_preds, all_labels)
    print("\n학습 완료!")


if __name__ == "__main__":
    main()