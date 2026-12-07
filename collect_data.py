import os
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("DATA_GO_KR_KEY")
URL = "https://apis.data.go.kr/1613000/RTMSDataSvcAptTradeDev/getRTMSDataSvcAptTradeDev"

SEOUL_GU = {
    "11110": "종로구", "11140": "중구", "11170": "용산구", "11200": "성동구",
    "11215": "광진구", "11230": "동대문구", "11260": "중랑구", "11290": "성북구",
    "11305": "강북구", "11320": "도봉구", "11350": "노원구", "11380": "은평구",
    "11410": "서대문구", "11440": "마포구", "11470": "양천구", "11500": "강서구",
    "11530": "구로구", "11545": "금천구", "11560": "영등포구", "11590": "동작구",
    "11620": "관악구", "11650": "서초구", "11680": "강남구", "11710": "송파구",
    "11740": "강동구",
}


def fetch_month(gu_code, ym):
    """구 코드와 계약년월을 주면 해당 달의 거래 목록을 반환한다."""
    rows = []
    page = 1
    while True:
        params = {
            "serviceKey": API_KEY,
            "LAWD_CD": gu_code,
            "DEAL_YMD": ym,
            "pageNo": page,
            "numOfRows": 1000,
        }
        r = requests.get(URL, params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        result_code = root.findtext(".//resultCode")
        if result_code not in ("00", "000"):
            raise RuntimeError(f"API 오류: {r.text[:300]}")
        for item in root.findall(".//item"):
            rows.append({c.tag: (c.text or "").strip() for c in item})
        total = int(root.findtext(".//totalCount") or 0)
        if page * 1000 >= total:
            break
        page += 1
        time.sleep(0.2)
    return rows


def month_list(start, end):
    """'202401' ~ '202611' 형태의 계약년월 리스트를 만든다."""
    months = []
    y, m = int(start[:4]), int(start[4:])
    while f"{y}{m:02d}" <= end:
        months.append(f"{y}{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return months


MONTHS = month_list("202401", "202611")


def main():
    if not API_KEY:
        raise SystemExit(".env에서 DATA_GO_KR_KEY를 찾지 못했습니다.")
    all_rows = []
    total_jobs = len(SEOUL_GU) * len(MONTHS)
    done = 0
    for code, name in SEOUL_GU.items():
        for ym in MONTHS:
            for attempt in range(3):
                try:
                    rows = fetch_month(code, ym)
                    break
                except Exception as e:
                    print(f"재시도 {attempt + 1}/3 ({name} {ym}): {type(e).__name__}: {e}")
                    time.sleep(2)
            else:
                print(f"건너뜀: {name} {ym}")
                continue
            for row in rows:
                row["gu"] = name
            all_rows.extend(rows)
            done += 1
        print(f"[{done}/{total_jobs}] {name} 완료, 누적 {len(all_rows)}건")
    df = pd.DataFrame(all_rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/raw_seoul_apt.csv", index=False, encoding="utf-8-sig")
    print(f"저장 완료: data/raw_seoul_apt.csv ({len(df)}행)")


if __name__ == "__main__":
    main()