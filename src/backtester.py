import pandas as pd
import numpy as np
import os
from tqdm import tqdm

from src.treasury import TreasuryLoader
from src.strategies import StrategyScorer
from src.simulator import PortfolioSimulator

class Backtester:
    """모델 예측(OOF) → 국채금리 매핑 → 전략 스코어링 → 시뮬레이션까지 한 번에 조립하는 파사드.

    oof_path 하나만 바꾸면 어떤 예측 모델의 결과든 동일한 기준(Sharpe Ratio)으로
    백테스트할 수 있도록 설계했다 — 여러 모델 후보를 평가하고 그중 최선을 고르기 위함.
    """

    def __init__(self, oof_path, raw_path, cf_path, bal_path, gs3_path, gs5_path):
        print("\n=== [Backtester] Initialization ===")

        # 1. 데이터 로드 및 병합
        self.df = self._load_and_merge(oof_path, raw_path)

        # 2. 국채 금리 매핑 (Treasury Module)
        print("1. Mapping Treasury Rates...")
        loader = TreasuryLoader(gs3_path, gs5_path)
        self.df['rf_monthly'] = loader.get_monthly_rf(self.df['issue_d'], self.df['term'])

        # 3. 전략 점수 계산 (Strategy Module)
        print("2. Calculating Scores...")
        self.df = StrategyScorer.calculate_scores(self.df)

        # 4. 매트릭스 로드 및 시뮬레이터 준비 (Simulator Module)
        print("3. Preparing Simulator (Matrices)...")
        cf_matrix, bal_matrix, date_cols = self._load_matrices(cf_path, bal_path)

        self.sim = PortfolioSimulator(self.df, cf_matrix, bal_matrix, date_cols)

    def _load_and_merge(self, oof_path, raw_path):
        oof = pd.read_csv(oof_path)
        cols = ['id', 'issue_d', 'term', 'int_rate', 'loan_amnt']
        meta = pd.read_csv(raw_path, usecols=cols)

        # 전처리
        if meta['int_rate'].dtype == 'O':
            meta['int_rate'] = meta['int_rate'].astype(str).str.replace('%', '').str.strip().astype(float)
        if meta['term'].dtype == 'O':
            meta['term'] = meta['term'].astype(str).str.replace('months', '').str.strip().astype(int)
        meta['issue_d'] = pd.to_datetime(meta['issue_d'], format='%b-%Y', errors='coerce')

        return pd.merge(oof, meta, left_on='loan_id', right_on='id', how='inner')

    def _load_matrices(self, cf_path, bal_path):
        cf = pd.read_csv(cf_path, index_col=0)
        bal = pd.read_csv(bal_path, index_col=0) if os.path.exists(bal_path) else pd.DataFrame(0, index=cf.index, columns=cf.columns)

        # 순서 및 ID 동기화
        target_ids = self.df['loan_id'].astype(str).values
        cf.index = cf.index.astype(str)
        bal.index = bal.index.astype(str)

        cf = cf.reindex(target_ids).fillna(0)
        bal = bal.reindex(target_ids).fillna(0)

        return cf, bal, sorted(list(cf.columns))

    def optimize(self, strategy='2nd', steps=20):
        """임계값(threshold)을 스윕하며 Sharpe Ratio가 최대인 지점을 찾는다."""
        col = 'score_momentum_1' if strategy == '1st' else 'score_momentum_2'
        scores = self.df[col]
        thresholds = np.percentile(scores, np.linspace(0, 90, steps))

        print(f"\n🚀 Optimizing {strategy} Momentum Strategy...")
        results = []
        best_sr = -999
        best_res = None

        for th in tqdm(thresholds, desc="   Simulating"):
            sr, _, sel_rate = self.sim.run(col, th)
            res = {'threshold': th, 'sharpe': sr, 'selection_rate': sel_rate}
            results.append(res)

            if sr > best_sr:
                best_sr = sr
                best_res = res

        print(f"✅ Best SR: {best_res['sharpe']:.4f} (Top {best_res['selection_rate']*100:.1f}%)")
        return pd.DataFrame(results)
