# 🎬 네이버 영화 리뷰 감성 분석 (KoBERT)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/BERT-0052CC?style=for-the-badge&logo=bert&logoColor=white"/>
</p>

<p align="center">
  네이버 영화 리뷰 실제 데이터(NSMC) 20만건으로 학습한 한국어 감성 분석 모델<br/>
  klue/bert-base 파인튜닝 → 88% 정확도 달성
</p>

---

## 📊 결과

![Training Curves](results/training_curves.png)
![Confusion Matrix](results/confusion_matrix.png)

---

## 🏆 모델 성능

| 지표 | 점수 |
|------|------|
| Accuracy | 88% |
| Precision | 0.88 |
| Recall | 0.88 |
| F1-Score | 0.88 |

---

## 🗂️ 데이터셋

- **NSMC** (Naver Sentiment Movie Corpus)
- 네이버 영화 리뷰 실제 데이터
- 학습: 150,000건 / 테스트: 50,000건
- 긍정(1) / 부정(0) 레이블

---

## 🧠 모델

- **klue/bert-base** 파인튜닝
- Max Length: 128
- Batch Size: 32
- Epochs: 3
- Learning Rate: 2e-5

---

## ⚙️ Setup

```bash
git clone https://github.com/wwnsgh0622-sys/sentiment-analysis.git
cd sentiment-analysis
python3 -m venv sentiment-env
source sentiment-env/bin/activate
pip install -r requirements.txt
```

## 🚀 Run

```bash
# 학습
python train.py

# 감성 분석 테스트
python predict.py
```

---

## 🛠️ Tech Stack

- **Model**: klue/bert-base (HuggingFace)
- **Framework**: PyTorch, Transformers
- **Data**: NSMC (20만건 실제 네이버 리뷰)

---

## 👤 Author

**문준호** · [wwnsgh0622-sys](https://github.com/wwnsgh0622-sys)
Chung-Ang University, Software Engineering
📧 wwnsgh0622@gmail.com