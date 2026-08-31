import numpy as np

class StrategyScorer:
    """예측모델의 출력(부도확률, 회수율)을 받아 대출 선별에 쓸 점수를 계산한다.

    모델 자체(XGBoost 등)는 이 모듈의 책임이 아니다 — 어떤 모델이든
    prob_default / pred_recovery 두 컬럼만 만들어내면 이 스코어러에 꽂을 수 있도록
    설계했다. 여러 후보 모델을 같은 기준(Sharpe 효율)으로 비교하기 위함.
    """

    @staticmethod
    def calculate_scores(df):
        """
        Input DataFrame에 'score_momentum_1', 'score_momentum_2' 컬럼을 추가
        """
        p = df['prob_default']
        rec = df['pred_recovery'] if 'pred_recovery' in df.columns else 0.5
        r_int = df['int_rate'] / 100
        rf_annual = df['rf_monthly'] * 12

        # --- Strategy 1: Expected Return ---
        # E[R] = (1-p)*r + p*(rec-1)
        expected_ret = (1 - p) * r_int + p * (rec - 1)
        df['score_momentum_1'] = expected_ret

        # --- Strategy 2: Sharpe Efficiency ---
        # Score = (E[R] - Rf) / Std(R)
        spread = r_int - (rec - 1)
        variance = p * (1 - p) * (spread ** 2)
        std = np.sqrt(variance)
        std = np.where(std < 1e-9, 1e-6, std)  # 0 나누기 방지

        df['score_momentum_2'] = (expected_ret - rf_annual) / std

        return df
