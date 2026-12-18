# 12/17 CNN 기초 — 핵심 명령어·공식부터
# 실행: python week01/1217_cnn_basics.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어 — CNN 블록은 이 세 층의 반복]
#   1. 합성곱    nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
#   2. 활성화    nn.ReLU()        → 음수는 0, 양수는 그대로
#   3. 풀링      nn.MaxPool2d(2)  → 2×2 영역에서 가장 큰 값만 남김 (높이·너비 절반)
#
# [출력 크기 공식]
#   출력 = (입력 + 2×Padding - 필터) // Stride + 1
#   32×32, 3×3 필터, Padding 1  → (32 + 2 - 3) // 1 + 1 = 32   (크기 유지)
#   32×32, MaxPool2d(2)         → (32 - 2) // 2 + 1 = 16       (절반)
#
# [가중치 수 비교 — 왜 CNN 인가]
#   완전 연결층(MLP): 높이 × 너비 × 채널 × 뉴런     → 이미지가 커지면 폭발
#   합성곱층(CNN)    : 필터높이 × 필터너비 × 채널 × 필터 수 → 이미지 크기와 무관
#   MLP 뉴런 1,000개: 32×32×3 = 3,072,000개 / 64×64×3 = 12,288,000개 (2배 크기 → 4배)
#   CNN 3×3 필터 64개: 3×3×3×64 = 1,728개 (이미지가 커져도 그대로)
#
# [한 줄 구분]
#   지역성(Local Connectivity) = 필터가 한 번에 작은 영역만 본다
#   가중치 공유(Weight Sharing) = 같은 필터를 모든 위치에 옮겨 가며 쓴다

try:
    import torch
    from torch import nn
except ImportError:  # PyTorch가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None


def output_size(input_size, kernel_size, stride=1, padding=0):
    """합성곱·풀링을 지난 뒤의 높이(너비) 크기."""
    return (input_size + 2 * padding - kernel_size) // stride + 1


def linear_weights(height, width, channels, n_neurons):
    """이미지를 한 줄로 펴서 완전 연결층에 넣을 때의 가중치 수 (편향 제외)."""
    return height * width * channels * n_neurons


def conv_weights(kernel_size, channels, n_filters):
    """합성곱 층의 가중치 수 (편향 제외) — 이미지 크기와 관계없다."""
    return kernel_size * kernel_size * channels * n_filters


if torch is None:
    print("PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch)\n")
    print("출력 크기 = (입력 + 2×Padding - 필터) // Stride + 1")
    print("  32×32, 3×3, Padding 1 →", output_size(32, 3, 1, 1))
    print("  32×32, MaxPool2d(2)   →", output_size(32, 2, 2))
    print("\n가중치 수")
    print(f"  MLP 32×32×3 → 뉴런 1,000개: {linear_weights(32, 32, 3, 1000):,}개")
    print(f"  MLP 64×64×3 → 뉴런 1,000개: {linear_weights(64, 64, 3, 1000):,}개")
    print(f"  CNN 3×3 필터 64개          : {conv_weights(3, 3, 64):,}개")
    print("\nCNN 블록: nn.Conv2d → nn.ReLU → nn.MaxPool2d")
else:
    torch.manual_seed(0)  # 결과를 실행마다 같게 고정

    # ── 1. 같은 이미지를 MLP와 CNN에 넣으면 가중치가 몇 개? ──────────
    print("① MLP vs CNN 가중치 수 (편향 제외)")
    for height, width in [(32, 32), (64, 64)]:
        mlp = linear_weights(height, width, 3, 1000)
        cnn = conv_weights(3, 3, 64)
        print(f"  {height}×{width} 컬러 이미지 → MLP(뉴런 1,000): {mlp:,}개 / CNN(3×3, 64개): {cnn:,}개")

    # ── 2. Conv → ReLU → MaxPool을 통과하며 텐서 모양 보기 ───────────
    print("\n② Conv2d → ReLU → MaxPool2d 통과 (입력: 배치 1장, 3채널, 32×32)")
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),  # 패턴 16종 검출, 크기 유지
        nn.ReLU(),                                   # 음수 → 0
        nn.MaxPool2d(2),                             # 32 → 16
        nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 16채널 → 32채널
        nn.ReLU(),
        nn.MaxPool2d(2),                             # 16 → 8
        nn.Flatten(),                                # (1, 32, 8, 8) → (1, 2048)
        nn.Linear(32 * 8 * 8, 10),                   # 10개 클래스 점수
    )

    x = torch.randn(1, 3, 32, 32)
    print(f"  입력       : {tuple(x.shape)}")
    for layer in model:
        x = layer(x)
        print(f"  {type(layer).__name__:<10}: {tuple(x.shape)}")

    params = sum(p.numel() for p in model.parameters())
    # conv(3→16): 3*3*3*16+16, conv(16→32): 3*3*16*32+32, linear: 2048*10+10
    print(f"\n  전체 파라미터: {params:,}개  (합성곱 {3*3*3*16+16:,} + {3*3*16*32+32:,}, Linear {2048*10+10:,})")

    # ── 3. 공식 확인: 224×224가 풀링 5번에 7×7이 되는지 ──────────────
    sizes, size = [224], 224
    for _ in range(5):
        size = output_size(size, 2, 2)
        sizes.append(size)
    print("\n③ 2×2 풀링 5번: ", sizes, " (VGG에서 본 224 → 7)")


# ═══════════════════════════════════════════════════════════════════════
# 부록 · CNN 핵심 용어 정리 (Topic 14 교안 기준, 16개)
#   실행하면 아래 목록이 분류별로 한 줄씩 출력됩니다.
#   형식: (분류, 용어, English, 어린이도 이해하는 한 줄)
#   모델 발전 기법의 실제 코드는 week01/1218_cnn_evolution.py 에 있습니다.
# ═══════════════════════════════════════════════════════════════════════
CNN_TERMS = [
    # ── 기본 원리: 왜 CNN 인가 ──────────────────────────────────────
    ("기본 원리", "CNN", "Convolutional Neural Network",
     "이미지를 한 줄로 펴지 않고 작은 필터로 훑어서 패턴을 찾는 신경망 — MLP 는 펴면서 공간 정보를 잃고 파라미터가 폭발"),
    ("기본 원리", "지역성", "Local Connectivity",
     "필터는 한 번에 작은 영역만 본다 — 이웃한 픽셀이 모여 패턴을 이룬다는 이미지의 성질을 그대로 이용"),
    ("기본 원리", "가중치 공유", "Weight Sharing",
     "같은 필터를 이미지의 모든 위치에 옮겨 가며 쓴다 — 고양이가 어디에 있든 같은 필터가 찾고, 파라미터는 이미지 크기와 무관"),
    ("기본 원리", "계층적 특징", "Hierarchical Feature",
     "층이 깊어질수록 윤곽선·색 → 질감 → 눈·귀 → 물체 전체로 점점 추상적인 패턴을 배운다"),

    # ── 핵심 연산·부품: CNN 을 이루는 것들 ──────────────────────────
    ("핵심 연산·부품", "합성곱", "Convolution",
     "필터를 이미지 위에서 한 칸씩 옮기며 같은 자리 숫자끼리 곱해 더하는 가중합 — 가중치 공유가 이렇게 구현된다"),
    ("핵심 연산·부품", "필터/커널", "Filter/Kernel",
     "이미지 위를 훑는 작은 사각형(보통 3×3·5×5). 필터 하나가 패턴 하나를 찾고, 그 값은 사람이 아니라 학습으로 정해진다"),
    ("핵심 연산·부품", "특징 맵", "Feature Map",
     "필터를 모든 위치에 적용한 결과 — '그 패턴이 어디에 있는지'를 담은 2차원 지도. 필터 1개 → 특징 맵 1장"),
    ("핵심 연산·부품", "채널", "Channel",
     "색(RGB 3)처럼 높이·너비 옆에 붙는 세 번째 차원. 필터는 입력과 같은 채널 수를 갖고, 필터 개수가 출력 채널 수가 된다"),
    ("핵심 연산·부품", "Stride", "스트라이드",
     "필터를 한 번에 옮기는 칸 수. 2면 두 칸씩 → 출력 크기·계산량은 줄고, 세밀한 위치 정보는 덜 남는다"),
    ("핵심 연산·부품", "Padding", "패딩",
     "출력이 작아지지 않도록 입력 가장자리에 0을 두르는 것. 3×3 필터에는 Padding 1을 같이 쓰는 경우가 많다"),
    ("핵심 연산·부품", "Pooling", "Max / Average Pooling",
     "특징 맵을 작은 영역으로 나눠 값 하나만 남겨 크기를 줄인다 — Max 는 영역 최댓값(많이 씀), Average 는 평균. 배우는 파라미터 없음, 작은 위치 변화에 둔감"),
    ("핵심 연산·부품", "Flatten & FC", "Flatten & Fully Connected",
     "마지막 특징 맵을 한 줄로 펴서(Flatten) nn.Linear 로 클래스 점수를 낸다 — CNN 앞은 특징 추출, 뒤는 분류"),

    # ── 모델 발전 핵심 기법: 더 깊게 학습시키는 방법 ────────────────
    ("모델 발전 기법", "1×1 합성곱", "1×1 Convolution",
     "높이·너비는 1칸만 보지만 채널은 전부 보는 필터. 3×3·5×5 앞에 두어 채널을 먼저 줄이면 계산량·파라미터가 약 1/10 (GoogLeNet)"),
    ("모델 발전 기법", "Inception 모듈", "Inception Module",
     "같은 입력을 1×1·3×3·5×5·MaxPool 네 갈래로 동시에 처리해 채널 방향으로 이어 붙인다(torch.cat(dim=1)) — 크기가 다른 패턴을 한 층에서 함께 본다"),
    ("모델 발전 기법", "잔차 연결", "Skip / Residual Connection",
     "블록 출력에 입력을 그대로 더한다: out = F(x) + x. F(x)=0 만 배우면 최소한 '항등'이 보장되어 층을 더 쌓아도 나빠지지 않고(퇴화 해결), 기울기도 더하기 길로 앞까지 간다"),
    ("모델 발전 기법", "GAP", "Global Average Pooling",
     "채널마다 특징 맵 전체를 평균 내 값 1개로 줄인다 — (N, C, H, W) → (N, C). Flatten+FC 대신 쓰면 파라미터가 확 줄어 ResNet 등이 마무리로 쓴다"),
]


def print_terms(terms):
    """CNN 핵심 용어를 분류별로 묶어 '용어 (English) — 한 줄 설명' 으로 출력한다."""
    print("\n[CNN 핵심 용어 정리]")
    group = None
    for category, korean, english, one_line in terms:
        if category != group:
            group = category
            print(f"\n ■ {category}")
        print(f"   · {korean} ({english}) — {one_line}")
    print(f"\n  모두 {len(terms)}개 — 기본 원리 4 · 핵심 연산·부품 8 · 모델 발전 기법 4")


print_terms(CNN_TERMS)
