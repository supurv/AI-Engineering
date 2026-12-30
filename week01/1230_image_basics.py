"""12/30 이미지 기초 — 복습문제 (TOPIC 17, 1~4강)

실행: python week01/1230_image_basics.py   (numpy 필요 · 7·8번은 torch 있으면 함께 실행)

[오늘의 핵심 — 이미지는 숫자 배열이다]
  NumPy  배열 모양: (높이, 너비, 채널)   예) 480×640 RGB → (480, 640, 3)   img[세로, 가로]
  Tensor 모양      : (배치, 채널, 높이, 너비)  예) 224×224 RGB 32장 → (32, 3, 224, 224)
  RGB 채널 순서    : [R, G, B] · R=G=B 이면 색이 없는 회색 (0 검정 ~ 255 흰색)

[핵심 명령어 — 배열로 하는 이미지 처리]
  크롭    img[1:5, 2:6]                          행(세로) 먼저, 열(가로) 나중 → 가운데 4×4
  반전    img[:, ::-1]                           열 순서를 거꾸로 (좌우 반전)
  패딩    np.pad(img, ((1, 1), (0, 0)))          위·아래 1줄씩 0 추가 (원본 픽셀 그대로, 비율 유지)
  밝게    np.clip(img.astype(int) + 100, 0, 255) 100 더한 뒤 0~255 밖은 자름 (밝은 영역 차이 사라짐)
  크기 맞추기 640×480 → 정사각형: 패딩은 위·아래 80씩 · 가운데 크롭은 480×480 (가로의 25% 버림)
              비율 유지(패딩/크롭) vs 비율 바뀜(리사이즈) — 정보가 어디 있는지로 고른다

[핵심 명령어 — 노이즈와 필터]
  windows(img)  np.pad(img, 1, mode="edge") → sliding_window_view(padded, (3, 3))  픽셀마다 3×3 영역
  미디언 필터   np.median(windows(img), axis=(2, 3))   정렬 후 가운데 값 → 점 노이즈 제거 (노이즈 적을 때)
  평균 필터     windows(img).mean(axis=(2, 3))         이웃 평균 → 전체 흐림, 점 노이즈는 옅은 얼룩으로 퍼짐
  Sobel        (windows × gx).sum()² + (windows × gy).sum()² 의 제곱근 → 이웃 차이 = 윤곽선
               노이즈도 값이 급히 변하는 곳 → 경계로 잡힘 → 블러 먼저, 그다음 Sobel
  밝기 +c      Sobel 출력 그대로 (모든 픽셀에 같은 값을 더해 차이는 그대로)
  대비 ×k      Sobel 출력 ×k (밝은 곳과 어두운 곳의 차이가 벌어짐)

[핵심 명령어 — Tensor 전처리]
  ToTensor   (H, W, C) 0~255 → (C, H, W) 0~1   채널을 맨 앞으로, 255로 나눔
  Normalize  (x - mean) / std                  mean·std shape (3, 1, 1) → 채널마다 따로
  표준화 되돌리기  restored = standardized * std + mean
  imshow용 모양    image = restored.permute(1, 2, 0)   (C, H, W) → (H, W, C)
  Normalize(mean=(0.5,)*3, std=(0.5,)*3)       0~1 → -1~1
  전처리(모든 이미지 동일): Resize((224, 224)) → ToTensor() → Normalize()   학습·예측 똑같이
  증강(꺼낼 때마다 무작위): RandomHorizontalFlip · RandomRotation · 노이즈 · 밝기 → 노이즈에 강건
  되돌릴 수 있는 것: ToTensor·Normalize (계산) / 없는 것: Resize (줄이면 세부 정보가 사라짐)

[한 줄 구분 — 컴퓨터 비전의 문제]
  이미지 분류: 한 장에 라벨 1개 · 객체 검출: 위치를 네모 상자로 · 이미지 분할: 픽셀마다 클래스(윤곽)
  자세 추정: 관절 위치 · 광학 문자 인식(OCR): 이미지 속 글자 읽기
  이미지 처리(블러·크롭) = 이미지를 받아 이미지를 냄 · 컴퓨터 비전(분할·검출) = 이미지에서 의미를 뽑음
"""

import numpy as np

try:
    import torch
except ImportError:  # PyTorch가 없어도 1~6, 9, 10번은 그대로 실행된다
    torch = None

if torch is not None:
    try:
        from torchvision import transforms
    except ImportError:
        transforms = None
else:
    transforms = None


# ══════════════════════════════════════════════════════════════════
# 1. 배열로 보는 이미지 — NumPy는 (높이, 너비, 채널), Tensor는 (배치, 채널, 높이, 너비)
# ══════════════════════════════════════════════════════════════════
print("1. 배열로 보는 이미지")
rgb = np.zeros((480, 640, 3), dtype=np.uint8)            # 세로 480, 가로 640 RGB 사진
rgb[100, 200] = [0, 0, 255]                              # 세로 100, 가로 200 위치 = 파랑
print("   RGB 배열 모양:", rgb.shape, "= (높이, 너비, 채널)")
print("   img[100, 200] =", rgb[100, 200].tolist(), "→ 세로 100, 가로 200의 파란색 픽셀")

for name, (r, g, b) in {"빨강": (255, 0, 0), "흰색": (255, 255, 255),
                        "검은색": (0, 0, 0), "회색": (128, 128, 128)}.items():
    print(f"   {name} ({r:3d}, {g:3d}, {b:3d}) → R=G=B(회색)인가: {r == g == b}")

if torch is not None:
    batch = torch.zeros(32, 3, 224, 224)                 # 224×224 RGB 사진 32장을 한 Tensor로
    print("   Tensor 모양:", tuple(batch.shape), "= (배치, 채널, 높이, 너비)")
else:
    print("   Tensor 모양: (32, 3, 224, 224) = (배치, 채널, 높이, 너비)  [torch 없음]")
print()


# ══════════════════════════════════════════════════════════════════
# 2. 배열로 하는 이미지 처리 — 크롭 · 반전 · 패딩 · 밝게
# ══════════════════════════════════════════════════════════════════
print("2. 배열로 하는 이미지 처리 (6×8 흑백 이미지)")
img = (np.arange(48).reshape(6, 8) * 5 + 20).astype(np.uint8)

cropped = img[1:5, 2:6]                              # 행 1~4, 열 2~5 → 위아래 1줄·좌우 2줄 자른 4×4
flipped = img[:, ::-1]                               # 열 순서를 거꾸로 = 좌우 반전
padded = np.pad(img, ((1, 1), (0, 0)))               # 위·아래 1줄씩 0 추가 (8×8이 되지만 내용은 그대로)
bright = np.clip(img.astype(int) + 100, 0, 255)      # 100 더한 뒤 0~255로 자름 (uint8 넘침 방지)

print("   원본:", img.shape, "| 첫 행", img[0])
print("   크롭:", cropped.shape, "| 첫 행", cropped[0])
print("   반전:", flipped.shape, "| 첫 행", flipped[0])
print("   패딩:", padded.shape, "| 첫 행", padded[0])
print("   밝게:", bright.shape, "| 마지막 행", bright[-1])
print("   값이 255 인 픽셀:", (img == 255).sum(), "→", (bright == 255).sum(),
      "(155 이상이 모두 255로 — 밝은 영역 안의 차이를 구분할 수 없다)")
print("   ※ 패딩은 원본 픽셀을 그대로 두고 0을 덧붙여 비율 유지 / 리사이즈는 6→8로 늘려 세로로 찌그러진다")
print()


# ══════════════════════════════════════════════════════════════════
# 3. 크기 맞추기 — 640×480 사진을 정사각형으로
# ══════════════════════════════════════════════════════════════════
print("3. 크기 맞추기 (가로 640 × 세로 480)")
h, w = 480, 640
pad = (w - h) // 2                                   # 차이 160 → 위·아래 80씩 붙이면 640×640
square = np.pad(np.zeros((h, w), np.uint8), ((pad, pad), (0, 0)))
cut = (w - h) // 2                                   # 가운데 크롭: 좌우 80씩 잘라 480×480
center = np.zeros((h, w), np.uint8)[:, cut:cut + h]
print("   패딩:", square.shape, "← 위·아래에", pad, "픽셀씩 (짧은 쪽인 세로에 덧붙임)")
print("   가운데 크롭:", center.shape, f"← 가로의 {2 * cut / w:.0%}를 버림 (잘린 정보는 되돌릴 수 없다)")
print("   가로로 긴 제품 사진(양옆이 빈 배경) → 가운데를 정사각형으로 크롭 → 224×224로 줄이기")
print("   ※ 패딩은 비율은 유지되지만 제품이 작아지고, 바로 줄이면 제품이 좌우로 눌린다")
print()


# ══════════════════════════════════════════════════════════════════
# 5. 노이즈와 필터 — 점 노이즈(Salt-and-Pepper)에 미디언 vs 평균
#    (노트북에 4번 문제는 없다: 3번 다음이 5번)
# ══════════════════════════════════════════════════════════════════
def make_image():
    """어두운 배경(60)에 밝은 사각형(190)과 가는 선(230)이 있는 64×64 흑백 이미지."""
    img = np.full((64, 64), 60.0)
    img[14:44, 12:42] = 190.0
    img[52:54, 6:58] = 230.0
    return img


def add_noise(img, ratio, seed=0):
    """픽셀의 일부(ratio)를 0(검은 점) 또는 255(흰 점)로 바꾼다."""
    rng = np.random.default_rng(seed)
    noisy = img.copy()
    mask = rng.random(img.shape)
    noisy[mask < ratio / 2] = 0
    noisy[mask > 1 - ratio / 2] = 255
    return noisy


def windows(img):
    """픽셀마다 그 픽셀을 가운데에 둔 3×3 영역을 꺼낸다 (가장자리는 edge 값으로 채워 크기 유지)."""
    padded = np.pad(img, 1, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3))


def filter_a(img):
    """미디언 필터: 3×3 값을 정렬해 가운데(5번째) 값 → 동떨어진 점 노이즈에 강하다."""
    return np.median(windows(img), axis=(2, 3))


def filter_b(img):
    """평균 필터: 3×3 평균 → 전체가 흐려지고 점 노이즈는 주변 9칸에 옅은 얼룩으로 퍼진다."""
    return windows(img).mean(axis=(2, 3))


print("5. 노이즈와 필터 — Filter A = 미디언, Filter B = 평균")
clean_img = make_image()
for ratio in (0.05, 0.6):
    noisy = add_noise(clean_img, ratio)
    a, b = filter_a(noisy), filter_b(noisy)
    print(f"   노이즈 {ratio:.0%} | A 미디언 오차 {np.abs(a - clean_img).mean():5.2f} | "
          f"B 평균 오차 {np.abs(b - clean_img).mean():5.2f}  (오차 = 원본과의 평균 차이)")
print("   → 5%: 미디언은 노이즈가 1~2개라 정렬하면 양 끝으로 밀려 거의 사라짐 / 평균은 255 하나가 9칸에 퍼져 얼룩")
print("   → 60%: 3×3 안에 노이즈가 5개 이상인 영역이 많아 미디언도 노이즈를 고른다")
print()


# ══════════════════════════════════════════════════════════════════
# 6. 밝기와 대비 그리고 경계 — Sobel 필터
# ══════════════════════════════════════════════════════════════════
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)   # 좌우 차이 (세로 윤곽)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)   # 위아래 차이 (가로 윤곽)


def sobel(img):
    """이웃 픽셀값의 차이(가로·세로)를 합친 크기 — 값이 급하게 변하는 곳(경계)에서 크다."""
    w = windows(img)
    dx = (w * SOBEL_X).sum(axis=(2, 3))
    dy = (w * SOBEL_Y).sum(axis=(2, 3))
    return np.sqrt(dx ** 2 + dy ** 2)


print("6. 밝기·대비와 경계 (Sobel)")
edge_clean = sobel(clean_img)
noisy = add_noise(clean_img, 0.05)
edge_noisy = sobel(noisy)
edge_blur = sobel(filter_b(noisy))                  # 블러 먼저 → 동떨어진 노이즈가 주변과 비슷해짐
flat = edge_clean == 0                              # 원본에서 경계가 아닌 평평한 곳
print(f"   평평한 곳의 가짜 경계(>200): 노이즈만 {int((edge_noisy[flat] > 200).sum())}개 "
      f"→ 블러 후 {int((edge_blur[flat] > 200).sum())}개 (평평한 픽셀 {int(flat.sum())}개)")
print("   → 노이즈도 값이 급히 변하는 곳이라 Sobel이 윤곽선과 구분하지 못한다 → 블러를 먼저")

bright_img = clean_img + 20                          # 최댓값 250: 255를 넘지 않는 밝기 올리기
contrast_img = clean_img * 1.1                       # 최댓값 253: 255를 넘지 않는 대비 높이기
edge_contrast = sobel(contrast_img)
change = np.abs(sobel(bright_img) - edge_clean).max()
scale = (edge_contrast[edge_clean > 0] / edge_clean[edge_clean > 0]).mean()
print(f"   밝기 +20: Sobel 최대 변화 {change:.1f} (모든 픽셀에 같은 값 → 차이는 그대로)")
print(f"   대비 ×1.1: Sobel 평균 ×{scale:.2f} (밝은 곳과 어두운 곳의 차이가 벌어짐 → 경계가 커짐)")
print()


# ══════════════════════════════════════════════════════════════════
# 7. 표준화한 Tensor 되돌리기 — (C, H, W) → imshow용 (H, W, C)
# ══════════════════════════════════════════════════════════════════
print("7. 표준화한 Tensor 되돌리기")
if torch is not None:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # ImageNet 평균 (채널마다 하나)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)    # ImageNet 표준편차 (채널마다 하나)
    scaled = torch.tensor([                                    # 2×2 RGB: 빨강, 흰색 / 검은색, 회색
        [[1.0, 1.0], [0.0, 0.5]],
        [[0.0, 1.0], [0.0, 0.5]],
        [[0.0, 1.0], [0.0, 0.5]],
    ])
    standardized = (scaled - mean) / std

    restored = standardized * std + mean                       # 표준화 거꾸로: × std → + mean
    image = restored.permute(1, 2, 0)                          # (C, H, W) → (H, W, C)

    low, high = standardized.min().item(), standardized.max().item()
    print(f"   표준화한 값의 범위: {low:.2f} ~ {high:.2f}")
    print("   표준화한 회색 픽셀:", [round(v, 2) for v in standardized[:, 1, 1].tolist()])
    print("   되돌린 값이 원래와 같은가:", torch.allclose(restored, scaled, atol=1e-6))
    print("   그림으로 그릴 Shape:", tuple(image.shape))
    print("   왼쪽 위 픽셀:", [round(v, 2) for v in image[0, 0].tolist()])
else:
    print("   torch 없음 — 핵심 두 줄만: restored = standardized * std + mean · image = restored.permute(1, 2, 0)")
    print("   표준화 값 -2.12 ~ 2.64 그대로 imshow 하면 0~1 밖은 잘려 색이 달라진다 (imshow는 실수 이미지를 0~1로 본다)")
    print("   회색(0.5)도 채널마다 mean·std가 달라 표준화 후 [0.07, 0.2, 0.42]로 서로 다르다")
    print("   permute를 빼면 (3, 2, 2)를 (높이 3, 너비 2, 채널 2)로 읽어 그릴 수 없다")
print()


# ══════════════════════════════════════════════════════════════════
# 8. 전처리와 데이터 증강 — 같은 변환이어도 목적이 다르다
# ══════════════════════════════════════════════════════════════════
print("8. 전처리 vs 데이터 증강")
print("   전처리(모든 이미지에 똑같이, 학습·예측 동일): Resize((224, 224)) → ToTensor() → Normalize(mean, std)")
print("   증강(꺼낼 때마다 무작위): 반전·회전·노이즈·밝기 → 노이즈가 있는 입력에도 강건하게")
print("   증강으로 얻기 어려운 것: 사진에 없던 배경 (실내 고양이 100장 → 눈밭 배경은 못 만든다)")
if torch is not None and transforms is not None:
    preprocess = transforms.Compose([                        # 모든 이미지에 같은 순서로
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    augment = transforms.Compose([                           # 꺼낼 때마다 무작위로 다르게
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
    ])
    print("   transforms.Compose로 묶음 →", type(preprocess).__name__, "/", type(augment).__name__)
print()


# ══════════════════════════════════════════════════════════════════
# 9. 컴퓨터 비전의 문제 — 무엇을 출력하는가로 구분
# ══════════════════════════════════════════════════════════════════
print("9. 컴퓨터 비전의 문제")
for task, output in [
    ("이미지 분류", "사진 한 장에 라벨 하나"),
    ("객체 검출", "물체의 위치를 네모 상자로"),
    ("이미지 분할", "픽셀마다 클래스 → 윤곽을 따라 영역을 나눔"),
    ("자세 추정", "사람의 관절 위치"),
    ("광학 문자 인식(OCR)", "이미지 속 글자를 읽음"),
]:
    print(f"   {task}: {output}")
print("   인물 사진 모드: 사람 픽셀 찾기(컴퓨터 비전·분할) → 나머지를 흐리게(이미지 처리·블러)")
print("   주차장 번호판: 번호판 찾기(객체 검출) → 그 영역만 남기기(크롭핑 = 이미지 처리) → 글자 읽기(OCR)")
print()


# ══════════════════════════════════════════════════════════════════
# 10. 모델에 넣기까지 — 640×480 RGB 사진 3단계
#     ① Resize((224, 224)) → ② ToTensor() → ③ Normalize(mean=(0.5,)*3, std=(0.5,)*3)
# ══════════════════════════════════════════════════════════════════
print("10. 모델에 넣기까지 (640×480 RGB → 224×224 → 학습 때와 같은 전처리)")
print(f"   ① Resize: {h}×{w} = {h * w:,} 픽셀 → 224×224 = {224 * 224:,} 픽셀 "
      f"(3채널이면 값 {3 * 224 * 224:,}개) · 줄이면서 사라진 세부 정보는 되돌릴 수 없다")
print("   ② ToTensor: (224, 224, 3) 0~255 → (3, 224, 224) 0~1   채널이 맨 앞으로, 255로 나눔")
print("   ③ Normalize(0.5, 0.5): (x - 0.5) / 0.5 → -1 ~ 1   (②③은 계산이라 거꾸로 되돌릴 수 있다)")
print("   예측할 때도 ①②③을 학습 때와 똑같이 적용 (Normalize를 빼면 0~1이라 모델이 다른 입력을 받는다)")
