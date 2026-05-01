# 현대 미술 낙찰가 예측 프로젝트

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://contemporary-art-auction-price-prediction-cy7ib3kumfrcq4hyeumg.streamlit.app/)

한국 경매 데이터를 기반으로 **현대 미술 작품의 낙찰가를 예측**하고, 예측 모델을 실제 서비스로 배포하는 End-to-End MLOps 프로젝트입니다.

---

## 프로젝트 개요

미술 경매 시장에서 낙찰가는 작품 특성, 작가 이력, 경매 시장 동향, 거시경제 지표 등 다양한 요인에 의해 결정됩니다.
본 프로젝트는 이러한 복합적인 요인들을 머신러닝 모델로 학습하여 낙찰가를 예측하고, 누구나 쉽게 사용할 수 있는 웹 서비스로 배포합니다.

---

## MLOps 파이프라인

```
데이터 수집 / 전처리
        ↓
피처 엔지니어링 (작품·작가·경매·경제 지표)
        ↓
SHAP 기반 피처 선택 (상위 15개 + 필수 피처)
        ↓
PyCaret AutoML (MAE 최적화, 10-Fold CV)
        ↓
모델 저장 (auction_model.pkl)
        ↓
서비스 배포
   ├── Streamlit  →  웹 UI (Streamlit Cloud)
   └── FastAPI    →  REST API (Docker)
```

---

## 피처 구성

총 30개 피처 중 SHAP 분석을 통해 상위 15개를 선택합니다.

| 카테고리 | 피처 예시 |
|----------|-----------|
| 작품 정보 | 제작연도, 면적, 장르, 재료, 색상 분석 |
| 작가 정보 | 학력, 수상 이력, 전시 가중 점수 |
| 경매 시장 | 최근 12개월 낙찰 통계, 경매 그룹 |
| 경제 지표 | KOSPI, 부동산 지수 |

> `Total_Weighted_Score` (전시 가중 점수)는 도메인 지식에 의해 필수 포함됩니다.

---

## 모델링

- **라이브러리**: PyCaret 3.3
- **최적화 지표**: MAE (Mean Absolute Error)
- **교차 검증**: 10-Fold CV
- **피처 선택**: SHAP TreeExplainer 기반 Mean |SHAP| 상위 15개
- **타겟 변수**: `log1p(Hammer_Price)` → 역변환으로 실제 낙찰가 출력

---

## 서비스 배포

### Streamlit Web UI
작품 정보를 탭별로 입력하면 예상 낙찰가를 즉시 확인할 수 있습니다.

🔗 **[앱 바로가기](https://contemporary-art-auction-price-prediction-cy7ib3kumfrcq4hyeumg.streamlit.app/)**

### FastAPI REST API
외부 서비스에서 JSON으로 예측 요청을 보낼 수 있는 API 서버입니다.

```bash
POST /predict
{
  "Area": 5000,
  "Year_Created": 2000,
  "Total_Weighted_Score": 10.0,
  ...
}
→ { "predicted_price_wan": 856.4, "predicted_price_won": 8564000 }
```

---

## 파일 구조

```
📦 auction-price-prediction
├── 📓 modeling_final.ipynb       # 모델 학습 · SHAP 분석 · 비교 실험
├── 🖥️  streamlit_app.py           # Streamlit 웹 UI
├── 📁 fastapi_app/
│   ├── main.py                   # FastAPI REST API 서버
│   ├── Dockerfile                # FastAPI Docker 이미지
│   └── requirements.txt
├── 📁 models/
│   └── auction_model.pkl         # 학습된 PyCaret 파이프라인 모델
├── 🐳 docker-compose.yml         # Streamlit + FastAPI 동시 실행
├── 🐳 streamlit.Dockerfile       # Streamlit Docker 이미지
├── 📋 requirements.txt           # Streamlit Cloud 배포용 패키지 목록
└── 🚫 .gitignore
```

---

## 로컬 실행

```bash
# 1. 가상환경 설치 (최초 1회)
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Streamlit 실행
.venv/bin/streamlit run streamlit_app.py

# 3. FastAPI 실행 (새 터미널)
.venv/bin/uvicorn fastapi_app.main:app --reload
```

| 서비스 | 주소 |
|--------|------|
| Streamlit UI | http://localhost:8501 |
| FastAPI Swagger | http://localhost:8000/docs |

---

## Docker 실행

```bash
docker-compose up --build
```

---

## 기술 스택

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyCaret](https://img.shields.io/badge/PyCaret-3.3-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green)
![Docker](https://img.shields.io/badge/Docker-compose-blue)

| 분류 | 기술 |
|------|------|
| 모델링 | PyCaret, scikit-learn, CatBoost, LightGBM, XGBoost |
| 해석 | SHAP |
| 웹 UI | Streamlit |
| API 서버 | FastAPI, Uvicorn |
| 배포 | Streamlit Cloud, Docker |
