import os
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pycaret.regression import load_model, predict_model

MODEL_PATH = os.getenv("MODEL_PATH", "models/auction_model")
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = load_model(MODEL_PATH)
    yield


app = FastAPI(
    title="미술품 경매 낙찰가 예측 API",
    version="1.0.0",
    lifespan=lifespan,
)


class AuctionInput(BaseModel):
    Auction_Group_Encoded:    int   = Field(..., ge=0, le=4,    description="경매 그룹 (0-4)")
    Genre_Encoded:            int   = Field(..., ge=0, le=1,    description="장르 (0=평면, 1=입체)")
    Area:                     float = Field(..., gt=0,          description="작품 면적 cm²")
    Avg_Price_Prev_12M:       float = Field(..., ge=0,          description="최근 12개월 평균 낙찰가 (만원)")
    Abs_Sum_Prev_12M:         float = Field(..., ge=0,          description="최근 12개월 총 낙찰가 (만원)")
    New_Solo_Overseas:        int   = Field(..., ge=0,          description="해외 개인전 횟수")
    Sign_Location_Encoded:    int   = Field(..., ge=0, le=2,    description="서명 위치 (0=앞, 1=뒤, 2=없음)")
    Total_Weighted_Score:     float = Field(..., ge=0,          description="전시 가중 점수")
    New_Solo_Korea:           int   = Field(..., ge=0,          description="국내 개인전 횟수")
    Material_Label:           int   = Field(..., ge=0, le=22,   description="재료 코드 (0-22)")
    New_Group_Overseas:       int   = Field(..., ge=0,          description="해외 단체전 횟수")
    Ratio_White:              float = Field(..., ge=0, le=1,    description="흰색 비율")
    Domestic_Awards:          int   = Field(..., ge=0,          description="국내 수상 횟수")
    Real_Estate_Index_1Q_Pre: float = Field(...,                description="전분기 부동산 지수")
    Abs_Count_Prev_12M:       int   = Field(..., ge=0,          description="최근 12개월 낙찰 건수")
    Avg_Saturation:           float = Field(..., ge=0, le=1,    description="평균 채도")
    Year_Created:             int   = Field(..., ge=1950, le=2024, description="제작 연도")
    Avg_Brightness:           float = Field(..., ge=0, le=1,    description="평균 밝기")
    Is_Overseas_School:       int   = Field(..., ge=0, le=1,    description="해외 학교 출신 여부")
    Elapsed_Year:             int   = Field(..., ge=0,          description="경과 연도")
    Overseas_Awards:          int   = Field(..., ge=0,          description="해외 수상 횟수")
    New_Group_Korea:          int   = Field(..., ge=0,          description="국내 단체전 횟수")
    Ratio_Blue:               float = Field(..., ge=0, le=1,    description="파란색 비율")
    Posthumous_Trade:         int   = Field(..., ge=0, le=1,    description="사후 거래 여부")
    Color_Count:              int   = Field(..., ge=1, le=8,    description="색상 수")
    Is_Masters_Or_Higher:     int   = Field(..., ge=0, le=1,    description="석사 이상 여부")
    Medal:                    int   = Field(..., ge=0, le=1,    description="메달 수상 여부")
    Ratio_Orange:             float = Field(..., ge=0, le=1,    description="주황색 비율")
    KOSPI_2Q_Pre_MA:          float = Field(...,                description="KOSPI 2분기 이동평균")
    Ratio_Green:              float = Field(..., ge=0, le=1,    description="초록색 비율")


class PredictionResponse(BaseModel):
    predicted_price_wan: float  # 만원
    predicted_price_won: int    # 원
    log_value:           float


@app.get("/")
def root():
    return {"service": "미술품 경매 낙찰가 예측 API", "version": "1.0.0", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: AuctionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다.")

    input_df = pd.DataFrame([data.model_dump()])
    result   = predict_model(model, data=input_df)
    log_val  = float(result["prediction_label"].values[0])
    price_wan = float(np.expm1(log_val))

    return PredictionResponse(
        predicted_price_wan=round(price_wan, 2),
        predicted_price_won=int(price_wan * 10000),
        log_value=round(log_val, 4),
    )
