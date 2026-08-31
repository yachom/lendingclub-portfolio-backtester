"""
데모용 합성 데이터 생성기.

원본 팀 프로젝트는 실제 Lending Club 대출 데이터 + 팀원이 학습한 XGBoost 모델의
OOF(Out-of-Fold) 예측값을 입력으로 썼다. 그 데이터/모델은 이 저장소에 포함하지 않으므로,
같은 스키마의 가짜 대출 300건을 생성해 백테스트 파이프라인을 처음부터 끝까지 돌려볼 수
있게 한다. 숫자 자체에는 아무 의미가 없다 — 파이프라인이 정상 동작함을 보여주기 위한 용도.

실행: python scripts/generate_synthetic_data.py
"""
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_LOANS = 300
OUT_RAW = "data/raw"
OUT_PROCESSED = "data/processed"
OUT_EXPERIMENTS = "experiments/dummy_model"


def _amortization_schedule(principal: float, annual_rate: float, term_months: int):
    """원리금균등상환 스케줄. 월별 (지급액, 잔액) 배열을 반환."""
    r = annual_rate / 12
    if r <= 1e-9:
        pmt = principal / term_months
    else:
        pmt = principal * r / (1 - (1 + r) ** (-term_months))

    balances = np.zeros(term_months)
    payments = np.zeros(term_months)
    bal = principal
    for m in range(term_months):
        interest = bal * r
        pay = min(pmt, bal + interest)
        principal_paid = pay - interest
        bal = max(0.0, bal - principal_paid)
        payments[m] = pay
        balances[m] = bal
    return payments, balances


def main():
    os.makedirs(OUT_RAW, exist_ok=True)
    os.makedirs(OUT_PROCESSED, exist_ok=True)
    os.makedirs(OUT_EXPERIMENTS, exist_ok=True)

    loan_ids = [f"LC{100000 + i}" for i in range(N_LOANS)]
    issue_dates = pd.to_datetime(
        RNG.choice(pd.date_range("2015-01-01", "2018-12-01", freq="MS"), size=N_LOANS)
    )
    terms = RNG.choice([36, 60], size=N_LOANS, p=[0.7, 0.3])
    int_rates = np.round(RNG.uniform(6.0, 24.0, size=N_LOANS), 2)
    loan_amnts = np.round(RNG.uniform(3000, 35000, size=N_LOANS), -2)
    prob_default = np.round(RNG.beta(2, 8, size=N_LOANS), 4)  # 대부분 낮고 일부만 높은 분포
    pred_recovery = np.round(RNG.uniform(0.2, 0.6, size=N_LOANS), 4)

    # --- raw meta (원본 스키마: id, issue_d, term, int_rate, loan_amnt) ---
    raw = pd.DataFrame({
        "id": loan_ids,
        "issue_d": issue_dates.strftime("%b-%Y"),
        "term": [f"{t} months" for t in terms],
        "int_rate": [f"{r}%" for r in int_rates],
        "loan_amnt": loan_amnts,
    })
    raw.to_csv(os.path.join(OUT_RAW, "lending_club_synthetic.csv"), index=False)

    # --- OOF 예측값 (여러 모델 후보 중 "가장 좋은 모델"의 출력이라고 가정) ---
    oof = pd.DataFrame({
        "loan_id": loan_ids,
        "prob_default": prob_default,
        "pred_recovery": pred_recovery,
    })
    oof.to_csv(os.path.join(OUT_EXPERIMENTS, "oof_predictions.csv"), index=False)

    # --- 무위험 이자율 (국채 3년/5년물) ---
    date_range = pd.date_range("2015-01-01", "2024-12-01", freq="MS")
    for col, base in [("GS3", 1.8), ("GS5", 2.2)]:
        rate = base + np.cumsum(RNG.normal(0, 0.05, size=len(date_range)))
        rate = np.clip(rate, 0.1, 5.0)
        pd.DataFrame({"DATE": date_range.strftime("%Y-%m-%d"), col: np.round(rate, 3)}).to_csv(
            os.path.join(OUT_RAW, f"{col}.csv"), index=False
        )

    # --- 실현 현금흐름/잔액 매트릭스 (월별) ---
    all_months = pd.date_range("2015-01-01", "2023-12-01", freq="MS").strftime("%Y-%m")
    cf_matrix = pd.DataFrame(0.0, index=loan_ids, columns=all_months)
    bal_matrix = pd.DataFrame(0.0, index=loan_ids, columns=all_months)

    for i, loan_id in enumerate(loan_ids):
        start = issue_dates[i]
        term = int(terms[i])
        payments, balances = _amortization_schedule(loan_amnts[i], int_rates[i] / 100, term)

        defaults = RNG.random() < prob_default[i]
        default_month = RNG.integers(1, term) if defaults else None

        month_cols = pd.date_range(start, periods=term, freq="MS").strftime("%Y-%m")
        for m, col in enumerate(month_cols):
            if col not in cf_matrix.columns:
                continue
            if defaults and m == default_month:
                # 부도 시점에 잔액의 recovery 비율만큼 한 번에 회수, 이후 현금흐름 없음
                cf_matrix.loc[loan_id, col] = balances[m] * pred_recovery[i]
                bal_matrix.loc[loan_id, col] = 0.0
                break
            elif defaults and m > default_month:
                break
            else:
                cf_matrix.loc[loan_id, col] = payments[m]
                bal_matrix.loc[loan_id, col] = balances[m]

    cf_matrix.to_csv(os.path.join(OUT_PROCESSED, "lending_club_cashflow_matrix.csv"))
    bal_matrix.to_csv(os.path.join(OUT_PROCESSED, "lending_club_balance_matrix.csv"))

    print(f"✅ 합성 데이터 {N_LOANS}건 생성 완료 → data/, experiments/dummy_model/")


if __name__ == "__main__":
    main()
