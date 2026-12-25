# Human Action Recognition: 야구 스윙 · 태권도 · K-pop 댄스

MediaPipe Pose의 3D 키포인트(33관절 × xyz)로 1초(30프레임) 단위 동작을 **baseball / taekwondo / dance** 중 하나로 분류합니다.
제공된 베이스라인 MLP를 기준(E0)으로 하고, 실험 E1~E4를 거쳐 최종 설정(E1: 몸 방향·크기 정규화 + MLP)을 정했습니다.

- 데이터: YouTube Shorts 21개 (클래스당 학습·검증 5개 + 테스트 2개). 영상 목록과 제외 구간은 [data/sources.csv](data/sources.csv)에 있습니다.
- 이 레포에는 **영상이 없고 키포인트만 있습니다**. 키포인트만으로 p1_2부터 다시 실행할 수 있습니다.
- 데이터셋 구성은 [docs/dataset_notes.md](docs/dataset_notes.md), 실험 기록은 [docs/experiments.md](docs/experiments.md)에 정리했습니다.

## 1. 설치 (Python 3.9)

Python 3.9.25에서 확인했습니다.

```bash
conda create -n ai_ml python=3.9 -y
conda activate ai_ml
pip install -r requirements.txt
```

## 2. 다시 실행하는 순서: p1_2 → p2 → p3 → p4

모든 명령은 이 README가 있는 폴더에서 실행합니다.

```bash
# (선택) p1: 영상 다운로드 + MediaPipe 키포인트 추출. 키포인트가 이미 레포에 있으므로 건너뛰어도 됩니다.
#      데모 영상을 만들려면 원본 영상이 필요하므로 이때만 실행하세요(이미 추출된 영상은 키포인트를 다시 만들지 않습니다).
python scripts/p1_create_raw_keypoints.py

# p1_2: 제외 구간 잘라내기, 높이 보정, 구간 분할  -> data/processed/
python scripts/p1_2_post_processing.py

# p2: 30프레임 윈도우(15프레임 간격), 영상 단위 학습/검증 분할(seed 42), 테스트 분리  -> data/dataset/
python scripts/p2_create_dataset.py

# p3: 최종 모델 학습  -> checkpoints/E1_norm_body_s1.pth, results/E1_norm_body_s1/
python scripts/p3_train_mlp.py --exp E1_norm_body_s1 --model mlp --norm body --seed 1

# p4: 테스트 영상 평가 (혼동 행렬, 윈도우·영상 정확도)  -> results/E1_norm_body_s1/test_*
python scripts/p4_predict.py --exp E1_norm_body_s1
```

학습된 체크포인트(`checkpoints/*.pth`)도 레포에 들어 있으므로, p3를 건너뛰고 p4만 실행해도 됩니다.

### 실험 전체 재현 (E0~E4, 시드 0·1·2)

```bash
# E2~E4는 30fps로 맞춘 데이터를 씁니다
python scripts/p1_2_post_processing.py --fps 30 --out processed_fps30
python scripts/p2_create_dataset.py --src processed_fps30 --out dataset_fps30

python scripts/run_experiments.py --exps E0_baseline E1_norm_body E2_fps30 E3_vel E4_cnn1d --seeds 0 1 2
```

결과는 `results/experiments/`(summary.md, runs.csv, compare.png, 혼동 행렬)에 저장됩니다. CPU에서 시드를 고정하면 같은 숫자가 나옵니다.

## 3. 데모 실행

```bash
# 테스트 영상에 예측 라벨·확신도·클래스별 확률·타임라인을 그린 MP4 (원본 영상 필요: p1 먼저 실행)
python scripts/p4_predict.py --exp E1_norm_body_s1 --demo all
#   -> results/E1_norm_body_s1/demo.mp4   (영상 하나만: --demo dance/<data/keypoint_index.csv의 name>)

# 키포인트 파일 하나를 3D 뷰어(viser)로 보기
python scripts/p4_predict.py --exp E1_norm_body_s1 --input data/processed/test/dance/<name>.npz
```

데모 화면은 왼쪽에 원본 영상, 오른쪽에 정답·예측·확신도·클래스별 확률 막대를 보여 줍니다. 예측이 틀린 순간에는 테두리가 빨갛게 바뀝니다.

## 4. 결과 요약

테스트: 학습·검증에 쓰지 않은 영상 6개(386 윈도우). 시드 3개의 평균 ± 표준편차입니다.

| 실험 | 바꾼 것 | 검증 정확도 | 테스트 윈도우 정확도 | 테스트 영상 정확도 | dance→taekwondo |
|---|---|---|---|---|---|
| E0 베이스라인 | 제공된 MLP, 원본 좌표 | 0.733 ± 0.026 | 0.734 ± 0.085 | 0.778 ± 0.096 | 0.442 ± 0.278 |
| **E1 (최종)** | 몸 방향·위치·크기 정규화 | 0.738 ± 0.020 | **0.765 ± 0.026** | **0.889 ± 0.096** | 0.346 ± 0.019 |
| E2 | E1 + 30fps 재샘플링 | 0.746 ± 0.021 | 0.742 ± 0.065 | 0.778 ± 0.096 | 0.273 ± 0.197 |
| E3 | E2 + 속도 입력 | 0.609 ± 0.019 | 0.604 ± 0.039 | 0.833 ± 0.000 | 0.134 ± 0.012 |
| E4 | E3 + 1D CNN | 0.707 ± 0.030 | 0.621 ± 0.153 | 0.667 ± 0.167 | 0.083 ± 0.087 |

- 최종 체크포인트는 E1 시드 3개 중 **검증 정확도가 가장 높은 시드 1**입니다. 테스트 윈도우 정확도는 0.762, 영상 정확도는 6/6입니다.
- 가장 많이 헷갈린 쌍은 **dance → taekwondo**입니다(최종 모델 기준 dance 테스트 윈도우 132개 중 48개).
- 자세한 진단·해석은 [docs/experiments.md](docs/experiments.md)에 있습니다.

## 폴더 구조

```
scripts/   p1 ~ p4 파이프라인, common.py(공통 함수), run_experiments.py, make_contact_sheets.py
data/      sources.csv, keypoint_index.csv, raw_keypoints/, test_keypoints/, processed*/, dataset*/
checkpoints/  학습된 모델 (.pth)
results/   실험별 학습 곡선, 혼동 행렬, 테스트 예측 (demo.mp4는 올리지 않음)
docs/      데이터셋 노트, 실험 기록
report/    보고서 그림·슬라이드 생성 스크립트
```
