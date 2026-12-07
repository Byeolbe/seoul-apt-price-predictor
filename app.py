import joblib
import pandas as pd

MODEL_PATH = "model.joblib"


def load_bundle(path=MODEL_PATH):
    return joblib.load(path)


def format_price(man_won):
    """만원 단위 숫자를 '12억 3,400만원' 형태로 바꾼다."""
    man_won = int(round(man_won))
    eok, man = divmod(man_won, 10000)
    if eok and man:
        return f"{eok}억 {man:,}만원"
    if eok:
        return f"{eok}억원"
    return f"{man:,}만원"


def ask_text(prompt):
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("값을 입력해 주세요.")


def ask_number(prompt, min_value, max_value):
    while True:
        try:
            value = float(input(prompt).strip())
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue
        if min_value <= value <= max_value:
            return value
        print(f"{min_value:g} ~ {max_value:g} 사이 값을 입력해 주세요.")


def ask_apartment(bundle):
    """아파트 정보를 사용자에게 입력받아 딕셔너리로 반환한다."""
    gu_list = sorted(bundle["gu_median_price_per_m2"].keys())
    print(f"\n구 목록: {', '.join(gu_list)}")
    while True:
        gu = ask_text("구 (예: 강남구): ")
        if gu in gu_list:
            break
        print("목록에 있는 구 이름을 정확히 입력해 주세요.")
    return {
        "gu": gu,
        "dong": ask_text("동 (예: 대치동): "),
        "name": ask_text("아파트 이름 (예: 은마): "),
        "area": ask_number("전용면적(㎡) (예: 84): ", 10, 300),
        "floor": ask_number("층 (예: 10): ", 1, 100),
        "build_year": ask_number("건축년도 (예: 1990): ", 1950, 2026),
    }


def predict_price(bundle, apt):
    """모델로 예상 매매가(만원)를 계산한다. 가장 최근 시점 기준이다."""
    latest_ym = bundle["latest_ym"]
    deal_year = (latest_ym - 1) // 12
    row = pd.DataFrame(
        [
            {
                "excluUseAr": apt["area"],
                "floor": apt["floor"],
                "building_age": max(deal_year - apt["build_year"], 0),
                "deal_ym": latest_ym,
                "gu": apt["gu"],
                "umdNm": apt["dong"],
                "apt_key": f'{apt["gu"]} {apt["dong"]} {apt["name"]}',
            }
        ]
    )
    row = row[bundle["features_num"] + bundle["features_cat"]]
    return float(bundle["model"].predict(row)[0])


# ---------------- 기능 1: 예상 가격 예측 ----------------
def feature_predict(bundle):
    print("\n=== 기능 1. 아파트 예상 가격 예측 ===")
    apt = ask_apartment(bundle)
    price = predict_price(bundle, apt)
    mae = bundle["mae"]
    print(f"\n예상 매매가: {format_price(price)}")
    print(f"(모델 평균 오차 약 {format_price(mae)}, R² {bundle['r2']:.3f})")
    return apt, price


# ---------------- 기능 2: 예산 대비 구매 가능 여부 ----------------
def feature_budget(bundle):
    print("\n=== 기능 2. 예산 대비 구매 가능 여부 ===")
    apt = ask_apartment(bundle)
    budget = ask_number("총 예산(억원) (예: 15.5): ", 0.1, 500) * 10000  # 만원 단위
    price = predict_price(bundle, apt)
    mae = bundle["mae"]
    diff = budget - price

    print(f"\n예상 매매가: {format_price(price)}")
    print(f"내 예산:     {format_price(budget)}")
    print(f"예산 / 예상가: {budget / price * 100:.1f}%")
    if diff >= mae:
        print(f"결과: 구매 가능 (예산이 {format_price(diff)} 남아요)")
    elif diff >= -mae:
        print(
            f"결과: 경계선 (모델 오차 범위 안이에요. "
            f"{'여유' if diff >= 0 else '부족'} 약 {format_price(abs(diff))})"
        )
    else:
        print(f"결과: 예산 부족 ({format_price(-diff)} 더 필요해요)")


# ---------------- 기능 3: 구 평균 대비 가격 수준 평가 ----------------
def feature_compare(bundle):
    print("\n=== 기능 3. 구 평균 대비 가격 수준 평가 ===")
    apt = ask_apartment(bundle)
    price = predict_price(bundle, apt)
    per_m2 = price / apt["area"]

    gu_medians = bundle["gu_median_price_per_m2"]
    gu_median = gu_medians[apt["gu"]]
    ratio = per_m2 / gu_median
    rank = sorted(gu_medians.values(), reverse=True).index(gu_median) + 1

    print(f"\n예상 매매가: {format_price(price)}")
    print(f"예상 ㎡당 가격: {format_price(per_m2)}")
    print(f"{apt['gu']} ㎡당 중위 가격: {format_price(gu_median)} (서울 25개 구 중 {rank}위)")
    print(f"{apt['gu']} 중위 대비: {ratio * 100:.0f}%")
    if ratio < 0.85:
        print("평가: 구 평균보다 저렴한 편이에요")
    elif ratio <= 1.15:
        print("평가: 구 평균 수준이에요")
    else:
        print("평가: 구 평균보다 비싼 편이에요")


def main():
    bundle = load_bundle()
    while True:
        print("\n===== 서울 아파트 가격 예측 서비스 =====")
        print("1. 아파트 예상 가격 예측")
        print("2. 예산 대비 구매 가능 여부")
        print("3. 구 평균 대비 가격 수준 평가")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "1":
            feature_predict(bundle)
        elif choice == "2":
            feature_budget(bundle)
        elif choice == "3":
            feature_compare(bundle)
        elif choice == "0":
            print("종료합니다.")
            break
        else:
            print("0, 1, 2, 3 중에서 입력해 주세요.")


if __name__ == "__main__":
    main()