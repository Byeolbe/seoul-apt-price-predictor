import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

DATA_PATH = "data/raw_seoul_apt.csv"
MODEL_PATH = "model.joblib"

FEATURES_NUM = ["excluUseAr", "floor", "building_age", "deal_ym"]
FEATURES_CAT = ["gu", "umdNm", "apt_key"]


def load_and_clean(path=DATA_PATH):
    df = pd.read_csv(path, dtype=str)
    print(f"원본: {len(df)}행")

    # 1) 취소된 거래 제외
    df = df[df["cdealType"].fillna("").str.strip() == ""]

    # 2) 숫자형 변환 (가격 단위: 만원)
    df["price"] = pd.to_numeric(
        df["dealAmount"].str.replace(",", "").str.strip(), errors="coerce"
    )
    for col in ["excluUseAr", "floor", "buildYear", "dealYear", "dealMonth"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["price", "excluUseAr", "floor", "buildYear", "dealYear", "dealMonth"])

    # 3) 이상치 제거
    df = df[(df["excluUseAr"] >= 10) & (df["excluUseAr"] <= 300)]
    df = df[df["price"] >= 10000]

    # 4) 파생 변수
    df["building_age"] = (df["dealYear"] - df["buildYear"]).clip(lower=0)
    df["deal_ym"] = df["dealYear"] * 12 + df["dealMonth"]
    df["umdNm"] = df["umdNm"].str.strip()
    df["aptNm"] = df["aptNm"].str.strip()
    df["apt_key"] = df["gu"] + " " + df["umdNm"] + " " + df["aptNm"]

    print(f"정제 후: {len(df)}행")
    return df


def make_model(regressor):
    """전처리 + 회귀 모델을 하나로 묶고, 가격은 로그 변환해서 학습한다."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), FEATURES_NUM),
            ("cat", TargetEncoder(target_type="continuous", random_state=42), FEATURES_CAT),
        ]
    )
    pipe = Pipeline([("pre", pre), ("reg", regressor)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return r2_score(y_test, pred), mean_absolute_error(y_test, pred)


def main():
    df = load_and_clean()
    X = df[FEATURES_NUM + FEATURES_CAT]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- 알고리즘 비교 ---
    candidates = {
        "선형회귀": LinearRegression(),
        "랜덤포레스트": RandomForestRegressor(
            n_estimators=50, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    }
    print("\n[알고리즘 비교] (테스트 R², 평균절대오차)")
    for name, reg in candidates.items():
        t0 = time.time()
        model = make_model(reg)
        model.fit(X_train, y_train)
        r2, mae = evaluate(model, X_test, y_test)
        print(f"{name}: R²={r2:.4f}, MAE={mae:,.0f}만원 ({time.time() - t0:.0f}초)")

    # --- 하이퍼파라미터 튜닝 (HistGradientBoosting) ---
    print("\n[하이퍼파라미터 튜닝]")
    param_dist = {
        "regressor__reg__learning_rate": [0.05, 0.1, 0.2],
        "regressor__reg__max_iter": [200, 400, 600],
        "regressor__reg__max_depth": [None, 8, 12],
        "regressor__reg__min_samples_leaf": [20, 50, 100],
        "regressor__reg__l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(
        make_model(HistGradientBoostingRegressor(random_state=42)),
        param_distributions=param_dist,
        n_iter=10,
        cv=3,
        scoring="r2",
        n_jobs=1,
        random_state=42,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print("최적 파라미터:", search.best_params_)

    r2, mae = evaluate(best, X_test, y_test)
    print(f"\n[최종 모델] R²={r2:.4f}, MAE={mae:,.0f}만원")
    print("목표(80% 이상) 달성!" if r2 >= 0.8 else "목표 미달: 전처리/모델 개선 필요")

    # --- 모델 저장 (응용 SW에서 불러 쓸 정보도 함께 저장) ---
    ppm = (df["price"] / df["excluUseAr"]).groupby(df["gu"]).median()
    bundle = {
        "model": best,
        "features_num": FEATURES_NUM,
        "features_cat": FEATURES_CAT,
        "r2": r2,
        "mae": mae,
        "latest_ym": int(df["deal_ym"].max()),
        "gu_median_price_per_m2": ppm.to_dict(),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()