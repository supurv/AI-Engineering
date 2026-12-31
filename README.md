# AI-Engineering

파이썬으로 공부하는 AI 엔지니어링 — 코드잇 스프린트 AI 17기 학습 기록.

## 실행 방법 (여기부터)

```bash
# 1. 이 저장소 받기 (처음 한 번만)
git clone https://github.com/supurv/AI-Engineering.git
cd AI-Engineering

# 2. 오늘 파일 실행
python week01/1210_hello.py
```

## 오늘 한 것

| 날짜 | 파일 | 배운 것 |
|---|---|---|
| 12/10 | `week01/1210_hello.py` | print로 출력하기, 변수에 값 담기 |
| 12/11 | `week01/1211_overfitting.py` | 과적합·정규화(Dropout, Weight Decay, BatchNorm, Early Stopping) 연습 |
| 12/12 | `week01/1212_gradient_vanishing.py` | 기울기 소실(20층 Sigmoid vs ReLU + He 초기화, BatchNorm 비교) 연습 |
| 12/14 | `week01/1214_dataset_dataloader.py` | Dataset·DataLoader로 미니배치 만들기, Fashion-MNIST MLP 분류(학습 5단계, 정확도) 정리 |
| 12/15 | `week01/1215_pytorch_basics.py` | PyTorch 텐서 기초: arange·view/reshape, 인덱싱·슬라이싱, squeeze/unsqueeze, 타입 캐스팅, cat/stack, 행렬곱, autograd, 활성화 함수, device |
| 12/16 | `week01/1216_pytorch_quickstart.py` | PyTorch 최소 작동 quickstart: 텐서 만들기(arange·view/reshape), nn.Linear 모델, MSELoss·SGD, 학습 4단계(zero_grad→forward→backward→step)로 loss 줄이기 |
| 12/17 | `week01/1217_cnn_basics.py` | CNN 기초: MLP vs CNN 가중치 수 비교(3,072,000 vs 1,728), 출력 크기 공식 (입력+2P-K)//S+1, nn.Conv2d·nn.ReLU·nn.MaxPool2d 블록으로 32×32 이미지 통과시키며 모양 변화 확인, CNN 핵심 용어 16개(지역성·가중치 공유·Stride·Padding·Pooling·1×1 Conv·Inception·Skip Connection·GAP) 한 줄 정리 |
| 12/18 | `week01/1218_cnn_evolution.py` | CNN 모델 발전 과정: LeNet(1998)→AlexNet(2012)→VGG(2014)→GoogLeNet(2014)→ResNet(2015) 각각의 구조·등장 이유 정리, 3×3 두 층이 5×5 한 층보다 파라미터 28%↓, 1×1 Conv로 153,632→15,920개(약 1/10), `out = F(x) + x` Skip Connection 모양 유지·항등 보장 확인 |
| 12/21 | `week01/1221_rnn_basics.py` | RNN 기초: `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`를 손으로 계산해 nn.RNN 출력과 비교, 시점이 달라도 가중치 공유, nn.RNN·nn.LSTM·nn.GRU 출력 모양과 파라미터 수(416·1,664·1,248개, GRU는 LSTM의 3/4), LSTM 게이트 4묶음(i·f·g·o)과 Cell State, Many-to-One 분류(마지막 h), 양방향 LSTM(특성 32=16×2), 20시점에서 첫 입력 차이가 사라지는 장기 의존성 확인 |
| 12/22 | `week01/1222_sentiment_analysis.py` | 텍스트 감성 분석 파이프라인: 문장 → 토큰화 → 어휘 사전(0=패딩, 1=미등록)·정수 인코딩 → 앞쪽 0 패딩 → `nn.Embedding(padding_idx=0)` → `nn.LSTM` 마지막 Hidden State → `nn.Linear` 이진 분류, `BCEWithLogitsLoss`로 50스텝 학습(loss 0.69→0.00, 정확도 100%), 새 문장 긍정 확률 예측 |
| 12/23 | `week01/1223_autoencoder.py` | AutoEncoder 기초: 입력 → 인코더(784→256→32) → 잠재 벡터 z → 디코더(32→256→784)+Sigmoid → `MSELoss(x_hat, images)`(정답은 라벨이 아닌 입력 자신) 5단계 구조와 AutoEncoder class 코드, 변형 비교(Denoising=입력에 노이즈·정답은 원본, Sparse=손실+λΣ\|z\|, VAE=평균·분산 출력→샘플링), 잠재 벡터 32→16은 인코더 마지막·디코더 첫 Linear만 바꿈, 활용(특징 추출·이상 탐지·생성) |
| 12/24 | `week01/1224_ae_anomaly_detection.py` | 어제(12/23) 개념판과 달리 실전 응용 2개 직접 구현 — ① Denoising AE: `add_noise(amount=0.2)` Salt-and-Pepper(rand<0.1→0, rand>0.9→1), Conv2d(1→32→64, stride=2) 인코더 (1,28,28)→(64,7,7) + ConvTranspose2d(64→32→1)+Sigmoid 디코더, `loss = loss_fn(outputs, images)`(노이즈 입력 → 원본 정답), `psnr = 10·log10(1/MSE)`로 10.76dB → 21.23dB; 노트북 오타 `loss_fn(o imagesutputs,)`를 `loss_fn(outputs, images)`로 수정 / ② AE 이상 탐지: 정상 칫솔(good) 60장만 학습(라벨은 `is_normal = labels == class_names.index("good")` 확인용) → Conv2d×4→Flatten→Linear(8192→64)→Linear→view→ConvTranspose×4, `pixel_errors`는 채널 평균 `dim=1, keepdim=True` (N,1,128,128), `anomaly_scores`는 `F.avg_pool2d(kernel 8)` 블록 → `amax(dim=(1,2,3))` (N,), 기준값 `torch.quantile(train_scores, 0.95)`=0.0169 → `test_scores > threshold`로 정상 오탐 0.0%·이상 80.0% 탐지 |
| 12/30 | `week01/1230_image_basics.py` | 이미지 기초 복습(TOPIC 17, 1~4강): 이미지는 숫자 배열 — NumPy `(높이, 너비, 채널)` vs Tensor `(배치, 채널, 높이, 너비)`(32×224×224 RGB → `(32, 3, 224, 224)`), `img[100, 200]`은 세로 100·가로 200, R=G=B이면 회색; 크롭 `img[1:5, 2:6]`·좌우 반전 `img[:, ::-1]`·패딩 `np.pad(img, ((1,1),(0,0)))`·밝게 `np.clip(img+100, 0, 255)`(255 픽셀 1→21개, 밝은 영역 차이 소실); 크기 맞추기 — 640×480은 패딩 위·아래 80씩(→640×640) 또는 가운데 크롭 480×480(가로 25% 버림), 빈 배경 제품 사진은 가운데 크롭 후 축소; 3×3 필터 — 미디언 `np.median(windows)` vs 평균 `windows.mean`(노이즈 5% 오차 0.50 vs 10.90, 60% 27.19 vs 46.63, `sliding_window_view`+edge 패딩); Sobel 경계 — 노이즈도 경계로 잡혀 블러 먼저(평평한 곳 가짜 경계 665→127개), 밝기 +20은 Sobel 그대로·대비 ×1.1은 Sobel ×1.10; 표준화 되돌리기 `restored = standardized * std + mean` → `image = restored.permute(1, 2, 0)`, mean·std는 `(3,1,1)`로 채널마다 따로; 전처리(Resize·ToTensor·Normalize, 학습·예측 동일) vs 증강(반전·회전·노이즈, 무작위) — 증강으로 없던 배경은 못 만든다; 컴퓨터 비전 문제 5가지(분류·객체 검출·이미지 분할·자세 추정·OCR); 모델 입력 3단계 — Resize로 307,200→50,176 픽셀(세부 정보 소실, 되돌릴 수 없음), ToTensor `(3,224,224)` 0~1, Normalize(0.5) −1~1 |
| 12/31 | `week01/1231_model_diagnosis.py` | 모델 진단과 분석(TOPIC 18, 3강): 저장한 ResNet18 분류기 불러오기 — `models.resnet18()` → `fc = nn.Linear(fc.in_features, 10)` → `load_state_dict(torch.load("pets_classifier.pth", map_location=device))` → `eval()`, 전처리는 학습 때와 동일한 Resize(128)·CenterCrop(128)·ToTensor·Normalize, 테스트 997장 예측(`torch.no_grad`·`torch.argmax(dim=1)`) 정확도 0.9147(해설 0.9178); Confusion Matrix 행=실제·열=예측, 가장 큰 혼동 Bengal→Abyssinian 8장·Abyssinian→Bengal 7장, `classification_report`로 Abyssinian이 Precision 0.830·Recall 0.796·F1 0.812로 최저(macro F1 0.917, Abyssinian 98장 중 20장 오분류); 오분류 82장 중 12장을 `np.where(all_preds != all_labels)[0]`에서 뽑아 `denormalize = (x*std+mean).clamp(0,1)` → `permute(1,2,0)`로 시각화; Grad-CAM `target_layers=[classifier.layer4[-1]]`(128 입력 → 4×4 히트맵)·`ClassifierOutputTarget(예측)`·`show_cam_on_image(rgb, gray, use_rgb=True)`로 맞힌 3장+틀린 3장 비교; TTA 4변형(원본·좌우 반전 `flip(dims=[3])`·`clamp(x*1.1,-3,3)`·`clamp(x*0.9,-3,3)`)의 `softmax(dim=1)` 확률을 `torch.stack(...).mean(dim=0)`으로 평균 → 정확도 0.9178→0.9198(+0.20%p, 2장) |

## 규칙 (3개만)

1. 폴더는 주 단위: `week01`, `week02` …
2. 파일은 하루 하나: `MMDD_주제.py` (예: `1211_for_loop.py`)
3. 커밋 메시지는 한 줄: `1210 print 연습`

## 폴더

```
AI-Engineering/
├── README.md          # 이 파일 (실행 명령어 + 기록 표)
├── week01/
│   └── 1210_hello.py
└── week02/
```
