from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ── 설정 ──────────────────────────────────────────────
MODEL_PATH = "model/best_model"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ── 모델 로드 ─────────────────────────────────────────
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model = model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ── 예측 ──────────────────────────────────────────────
def predict(text: str, tokenizer, model):
    encoding = tokenizer(
        text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1).squeeze().cpu().numpy()
        pred = probs.argmax()

    label = "긍정 😊" if pred == 1 else "부정 😞"
    confidence = probs[pred] * 100

    return label, confidence, probs


# ── 메인 ──────────────────────────────────────────────
if __name__ == "__main__":
    print("모델 로드 중...")
    tokenizer, model = load_model()
    print("준비 완료! 영화 리뷰를 입력하세요. (종료: q)\n")

    while True:
        text = input("리뷰 입력: ").strip()
        if text.lower() == "q":
            break
        if not text:
            continue

        label, confidence, probs = predict(text, tokenizer, model)
        print(f"결과: {label} (확신도: {confidence:.1f}%)")
        print(f"  부정: {probs[0]*100:.1f}% | 긍정: {probs[1]*100:.1f}%\n")