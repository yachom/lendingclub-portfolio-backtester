"""
합성 데이터로 백테스트 파이프라인 전체를 실행하는 데모 진입점.

먼저 `python scripts/generate_synthetic_data.py` 로 데이터를 생성해야 한다.

원본 팀 프로젝트의 __main__ 블록에는 Backtester 생성자 인자명과 실제 호출부의
키워드 인자명이 서로 달라(raw_data_path vs raw_path 등) 실행하면 TypeError가 나는
버그가 있었다. 정리하면서 이 부분도 함께 고쳤다.
"""
from src.backtester import Backtester

if __name__ == "__main__":
    bt = Backtester(
        oof_path="experiments/dummy_model/oof_predictions.csv",
        raw_path="data/raw/lending_club_synthetic.csv",
        cf_path="data/processed/lending_club_cashflow_matrix.csv",
        bal_path="data/processed/lending_club_balance_matrix.csv",
        gs3_path="data/raw/GS3.csv",
        gs5_path="data/raw/GS5.csv",
    )

    result = bt.optimize("2nd")
    print("\n=== Threshold Sweep Result (top 5) ===")
    print(result.sort_values("sharpe", ascending=False).head())
