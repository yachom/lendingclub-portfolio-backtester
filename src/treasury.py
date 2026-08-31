import pandas as pd
import numpy as np
import os

class TreasuryLoader:
    """대출 발행 시점의 무위험 이자율(3년/5년 국채)을 매핑한다.

    Backtester가 '선택하지 않은 대출'의 기회비용(= 그 돈을 국채에 넣었다면 얻었을 수익)을
    계산할 때 사용한다 (simulator.py의 shadow matrix 참고).
    """

    def __init__(self, gs3_path, gs5_path):
        self.gs3 = self._load_treasury(gs3_path, 'GS3')
        self.gs5 = self._load_treasury(gs5_path, 'GS5')

    def _load_treasury(self, path, value_col):
        if not os.path.exists(path):
            print(f"⚠️ [Treasury] Warning: 파일 없음 ({path}). 기본값(2.0%) 사용.")
            dates = pd.date_range('2000-01-01', '2025-12-31')
            return pd.Series(0.02, index=dates)

        df = pd.read_csv(path)
        date_col = [c for c in df.columns if 'date' in c.lower()][0]

        df = df.rename(columns={date_col: 'date', value_col: 'rate'})
        df['date'] = pd.to_datetime(df['date'])
        # % 단위 제거 및 소수점 변환 (5.0 -> 0.05)
        df['rate'] = pd.to_numeric(df['rate'], errors='coerce') / 100.0

        return df.sort_values('date').set_index('date')['rate'].resample('D').ffill()

    def get_monthly_rf(self, date_series, term_series):
        """대출 리스트에 맞는 월별 무위험 이자율(Decimal) 반환"""
        rates = []
        dates = pd.to_datetime(date_series).values
        terms = term_series.values

        # 범위 캐싱
        min_gs3, max_gs3 = self.gs3.index.min(), self.gs3.index.max()

        for dt, term in zip(dates, terms):
            # 60개월물이 포함되면 5년물(GS5), 아니면 3년물(GS3)
            target = self.gs5 if '60' in str(term) else self.gs3

            try:
                ts = pd.Timestamp(dt)
                if ts < min_gs3: ts = min_gs3
                if ts > max_gs3: ts = max_gs3

                # 날짜 매핑 (없으면 직전일)
                if ts in target.index:
                    annual_rate = target.loc[ts]
                else:
                    idx = target.index.get_indexer([ts], method='ffill')[0]
                    annual_rate = target.iloc[idx] if idx != -1 else 0.02
            except Exception:
                annual_rate = 0.02

            rates.append(annual_rate / 12)  # 연율 -> 월율

        return np.array(rates)
