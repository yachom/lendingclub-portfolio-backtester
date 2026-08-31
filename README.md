# 💰 Lending Club Portfolio Backtester

P2P 대출(Lending Club) 부도예측 모델의 출력을 받아, **국채 대비 기회비용까지 반영한
포트폴리오 시뮬레이션으로 Sharpe Ratio가 최대가 되는 대출 선별 기준(threshold)을
찾는 백테스트 엔진**.

> 서울대 핀테크 과정 '통계데이터사이언스' 팀 프로젝트([snu12_3team_LendingClub](https://github.com/yachom/snu12_3team_LendingClub),
> 비공개)에서 제가 설계·구현한 평가/백테스트 모듈만 분리해 정리한 저장소입니다.
> 부도확률·회수율을 예측하는 XGBoost 모델링 부분은 팀원이 담당했고, 이 저장소에는
> 포함하지 않았습니다 — 아래 "이 프로젝트에서 제 역할" 참고.

## 이 프로젝트에서 제 역할

팀에서는 여러 명이 각자 다른 방식(피처 엔지니어링, 모델 종류)으로 부도예측 모델을
만들고 있었습니다. 문제는 "어떤 모델이 실제로 더 좋은 투자 성과로 이어지는가"를
비교할 공통 기준이 없었다는 것 — 저는 **어떤 모델의 예측값이든 동일한 파이프라인에
꽂아서 Sharpe Ratio 기준으로 비교할 수 있는 모델-비종속 백테스트 하네스**를
설계했습니다.

- `src/treasury.py` — 대출 발행 시점의 3년/5년 국채 금리를 매핑 (무위험 수익률 기준선)
- `src/strategies.py` — 예측모델의 `prob_default`(부도확률) / `pred_recovery`(회수율)만
  입력받아 두 가지 선별 점수(기대수익률, Sharpe 효율)를 계산 — **모델 종류에 의존하지 않음**
- `src/simulator.py` — "선택하지 않은 대출은 그 돈을 국채에 투자했다" 는 기회비용을
  Shadow Matrix로 명시적으로 모델링해, 선택/미선택을 공정하게 비교
- `src/backtester.py` — 위 세 모듈을 조립해 threshold를 스윕하며 최적점을 탐색하는 파사드

## 왜 이렇게 설계했나

단순히 "부도확률이 낮은 대출만 고르자"는 접근은 수익률을 놓친다 — 이자율이 높은
고위험 대출도 기대값 상으로는 매력적일 수 있다. 그래서 부도확률·회수율·이자율을
결합한 **기대수익 기반 스코어**와, 그 위에 **분산 대비 초과수익(Sharpe 효율)** 두
지표를 모두 만들고, 실제 시뮬레이션으로 어느 임계값에서 Sharpe Ratio가 최대가
되는지 직접 스윕해서 찾도록 했다.

## 정리하면서 고친 것

- `Backtester.__init__`의 파라미터명(`raw_path`)과 원본 실행부의 키워드 인자명
  (`raw_data_path`)이 서로 달라 실제로 실행하면 `TypeError`가 나는 버그가 있었다 →
  `run_demo.py`에서 올바른 인자명으로 수정
- `PortfolioSimulator.run()`이 특정 분기(선택된 대출이 6개월 미만)에서 2-tuple
  `(-999, [])`을 반환했는데, 호출부(`optimize`)는 3개 값을 언패킹하고 있어 해당
  분기를 타면 크래시하는 버그 → 3-tuple로 통일

## 실행 방법 (합성 데이터 데모)

원본 팀 프로젝트의 실제 데이터·모델 출력은 포함되어 있지 않다. 대신 같은 스키마의
합성 대출 300건을 생성해 파이프라인 전체를 끝까지 돌려볼 수 있게 했다 (숫자 자체에는
의미가 없다 — 파이프라인이 정상 동작함을 보여주기 위한 용도).

```bash
pip install -r requirements.txt
python scripts/generate_synthetic_data.py   # data/, experiments/dummy_model/ 생성
python run_demo.py                           # threshold 스윕 + 최적 Sharpe Ratio 탐색
```

실제 모델 출력을 붙이려면, `experiments/{model_name}/oof_predictions.csv`에
`loan_id, prob_default, pred_recovery` 컬럼만 맞춰 넣으면 나머지 파이프라인은
그대로 재사용할 수 있다.

## 디렉토리 구조

```
src/
  treasury.py       국채 금리 매핑
  strategies.py     모델 예측값 → 선별 점수 (모델-비종속)
  simulator.py       Shadow Matrix 기반 포트폴리오 시뮬레이션
  backtester.py       위 세 모듈 조립 + threshold 스윕 최적화
scripts/
  generate_synthetic_data.py   데모용 합성 데이터 생성
run_demo.py           합성 데이터로 파이프라인 실행
```
