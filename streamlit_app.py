import numpy as np
import pandas as pd
import streamlit as st
from pycaret.regression import load_model, predict_model

WAN_TO_WON = 10_000

st.set_page_config(page_title="미술품 경매 낙찰가 예측", page_icon="🎨", layout="wide")

@st.cache_resource
def get_model():
    return load_model("models/auction_model")

model = get_model()

st.title("🎨 미술품 경매 낙찰가 예측")
st.caption("SHAP 기반 선택 피처 + MAE 최적화 모델")

tab1, tab2, tab3, tab4 = st.tabs(["🖼️ 작품 정보", "🎨 색상 분석", "👤 작가 정보", "📈 시장/경제 지표"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        year_created       = st.number_input("제작 연도",        1950, 2024, 2000)
        area               = st.number_input("작품 면적 (cm²)",  100.0, 120000.0, 5000.0, step=100.0)
        elapsed_year       = st.number_input("경과 연도",        0, 80, 20)
    with c2:
        genre_encoded      = st.selectbox("장르", [0, 1],
                                format_func=lambda x: "평면" if x == 0 else "입체")
        sign_location      = st.selectbox("서명 위치", [0, 1, 2],
                                format_func=lambda x: {0:"앞면", 1:"뒷면", 2:"없음"}[x])
        material_label     = st.selectbox("재료 코드", list(range(23)),
                                format_func=lambda x: f"재료 {x:02d}")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        color_count    = st.slider("색상 수",        1, 8,   6)
        avg_saturation = st.slider("평균 채도",      0.0, 1.0, 0.30, 0.01)
        avg_brightness = st.slider("평균 밝기",      0.0, 1.0, 0.70, 0.01)
    with c2:
        ratio_white    = st.slider("흰색 비율",      0.0, 1.0, 0.10, 0.01)
        ratio_blue     = st.slider("파란색 비율",    0.0, 1.0, 0.10, 0.01)
        ratio_green    = st.slider("초록색 비율",    0.0, 1.0, 0.10, 0.01)
        ratio_orange   = st.slider("주황색 비율",    0.0, 1.0, 0.05, 0.01)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        is_overseas_school   = st.checkbox("해외 학교 출신")
        is_masters_or_higher = st.checkbox("석사 이상")
        posthumous_trade     = st.checkbox("사후 거래")
        medal                = st.checkbox("메달 수상")
    with c2:
        domestic_awards      = st.number_input("국내 수상 횟수",  0, 10, 0)
        overseas_awards      = st.number_input("해외 수상 횟수",  0, 6,  0)
        new_solo_korea       = st.number_input("국내 개인전",     0, 10, 0)
        new_group_korea      = st.number_input("국내 단체전",     0, 10, 0)
        new_solo_overseas    = st.number_input("해외 개인전",     0, 10, 0)
        new_group_overseas   = st.number_input("해외 단체전",     0, 10, 0)
        total_weighted_score = st.number_input("전시 가중 점수 (Total_Weighted_Score)", 0.0, 200.0, 0.0)

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        auction_group       = st.selectbox("경매 그룹", [0, 1, 2, 3, 4],
                                  format_func=lambda x: f"그룹 {x}")
        avg_price_prev_12m  = st.number_input("최근 12개월 평균 낙찰가 (만원)", 0.0, 100000.0, 3443.0)
        abs_sum_prev_12m    = st.number_input("최근 12개월 총 낙찰가 (만원)",   0.0, 5000000.0, 260448.0)
        abs_count_prev_12m  = st.number_input("최근 12개월 낙찰 건수",          0, 400, 57)
    with c2:
        kospi               = st.number_input("KOSPI 2분기 이동평균",           1500.0, 3500.0, 2300.0)
        real_estate_index   = st.number_input("전분기 부동산 지수",             100.0, 130.0, 109.3)

st.divider()

if st.button("💰 낙찰가 예측", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "Auction_Group_Encoded":    auction_group,
        "Genre_Encoded":            genre_encoded,
        "Area":                     area,
        "Avg_Price_Prev_12M":       avg_price_prev_12m,
        "Abs_Sum_Prev_12M":         abs_sum_prev_12m,
        "New_Solo_Overseas":        new_solo_overseas,
        "Sign_Location_Encoded":    sign_location,
        "Total_Weighted_Score":     total_weighted_score,
        "New_Solo_Korea":           new_solo_korea,
        "Material_Label":           material_label,
        "New_Group_Overseas":       new_group_overseas,
        "Ratio_White":              ratio_white,
        "Domestic_Awards":          domestic_awards,
        "Real_Estate_Index_1Q_Pre": real_estate_index,
        "Abs_Count_Prev_12M":       abs_count_prev_12m,
        "Avg_Saturation":           avg_saturation,
        "Year_Created":             year_created,
        "Avg_Brightness":           avg_brightness,
        "Is_Overseas_School":       int(is_overseas_school),
        "Elapsed_Year":             elapsed_year,
        "Overseas_Awards":          overseas_awards,
        "New_Group_Korea":          new_group_korea,
        "Ratio_Blue":               ratio_blue,
        "Posthumous_Trade":         int(posthumous_trade),
        "Color_Count":              color_count,
        "Is_Masters_Or_Higher":     int(is_masters_or_higher),
        "Medal":                    int(medal),
        "Ratio_Orange":             ratio_orange,
        "KOSPI_2Q_Pre_MA":          kospi,
        "Ratio_Green":              ratio_green,
    }])

    result    = predict_model(model, data=input_df)
    log_price = float(result["prediction_label"].values[0])
    price_wan = float(np.expm1(log_price))

    st.success(f"### 예상 낙찰가: **{price_wan * 10000:,.0f} 원**")
    col1, col2, col3 = st.columns(3)
    col1.metric("만원 단위",     f"{price_wan:,.1f} 만원")
    col2.metric("원 단위",       f"{price_wan * 10000:,.0f} 원")
    col3.metric("로그 변환값",   f"{log_price:.4f}")
