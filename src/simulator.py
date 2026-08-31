import pandas as pd
import numpy as np
from tqdm import tqdm

class PortfolioSimulator:
    """주어진 선별 기준(threshold)에서 포트폴리오의 월별 수익률과 Sharpe Ratio를 계산한다.

    핵심 아이디어(Shadow Matrix): 특정 대출을 선택하지 않았다면 그 돈은 무위험자산(국채)에
    투자했을 것이다 — 라는 기회비용을 명시적으로 모델링해서, '선택'과 '패스'를 공정하게
    비교할 수 있게 만들었다.
    """

    def __init__(self, df, cf_matrix, bal_matrix, date_cols):
        self.df = df
        self.cf_matrix = cf_matrix
        self.bal_matrix = bal_matrix
        self.date_cols = date_cols

        # 초기화 시점에 Shadow Matrix 생성 (무거운 작업)
        self.rf_cf_matrix, self.rf_bal_matrix = self._create_rf_matrices_optimized()

    def _create_rf_matrices_optimized(self):
        """국채 투자 시나리오(Shadow Matrix) 생성 - GroupBy 최적화"""
        print("   [Simulator] Generating Risk-Free Shadow Matrices...")
        n_loans = len(self.df)
        n_dates = len(self.date_cols)

        rf_cf = np.zeros((n_loans, n_dates), dtype=np.float32)
        rf_bal = np.zeros((n_loans, n_dates), dtype=np.float32)

        # Grouping을 위한 키 생성
        self.df['issue_m_str'] = self.df['issue_d'].dt.strftime('%Y-%m')
        date_map = {d: i for i, d in enumerate(self.date_cols)}

        groups = self.df.groupby(['issue_m_str', 'term'])

        for (issue_str, term), idxs in tqdm(groups.indices.items(), desc="   Shadow Matrix"):
            if issue_str not in date_map:
                continue

            start_idx = date_map[issue_str]
            end_idx = min(start_idx + term, n_dates)
            duration = end_idx - start_idx
            if duration <= 0:
                continue

            # 그룹 내 평균 금리 사용
            avg_rf = self.df['rf_monthly'].iloc[idxs].mean()
            amounts = self.df['loan_amnt'].iloc[idxs].values.astype(np.float32)

            # 1달러 기준 스케줄 생성
            if avg_rf <= 1e-9:
                unit_pmt = 1.0 / term
                unit_bals = np.linspace(1.0, 0.0, duration + 1)[:-1]
                cf_block = amounts[:, None] * unit_pmt
                bal_block = amounts[:, None] * unit_bals[None, :]
            else:
                factor_n = (1 + avg_rf) ** term
                unit_pmt = (avg_rf * factor_n) / (factor_n - 1)
                k = np.arange(1, duration + 1)
                unit_bals_curve = ((1 + avg_rf) ** term - (1 + avg_rf) ** k) / ((1 + avg_rf) ** term - 1)

                cf_block = amounts[:, None] * unit_pmt
                bal_block = amounts[:, None] * unit_bals_curve[None, :]

            # 할당
            rf_cf[idxs, start_idx:end_idx] = cf_block
            rf_bal[idxs, start_idx:end_idx] = bal_block

        return rf_cf, rf_bal  # Numpy Array 상태로 유지 (속도 위함)

    def run(self, strategy_col, threshold):
        """주어진 임계값으로 시뮬레이션 실행"""
        # Selection
        mask_selected = (self.df[strategy_col] > threshold).values
        mask_rejected = ~mask_selected

        # Vectorized Sum (Numpy 연산이므로 매우 빠름)
        if isinstance(self.cf_matrix, pd.DataFrame):
            real_cf = self.cf_matrix.values
            real_bal = self.bal_matrix.values
        else:
            real_cf, real_bal = self.cf_matrix, self.bal_matrix

        sel_cf = real_cf[mask_selected].sum(axis=0)
        sel_bal = real_bal[mask_selected].sum(axis=0)

        rej_cf = self.rf_cf_matrix[mask_rejected].sum(axis=0)
        rej_bal = self.rf_bal_matrix[mask_rejected].sum(axis=0)

        total_cf = sel_cf + rej_cf
        total_bal = sel_bal + rej_bal

        # Return Calculation
        prev_bal = np.roll(total_bal, 1)
        prev_bal[0] = 0

        valid_mask = prev_bal > 1000  # 잔액이 1000불 이상인 구간만
        if valid_mask.sum() < 6:
            return -999, [], 0.0

        returns = total_cf[valid_mask] / prev_bal[valid_mask]

        avg_rf = self.df['rf_monthly'].mean()
        sharpe = 0 if np.std(returns) == 0 else (np.mean(returns) - avg_rf) / np.std(returns)

        return sharpe, returns, mask_selected.mean()
