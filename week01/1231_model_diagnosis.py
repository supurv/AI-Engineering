"""12/31 모델 진단과 분석 — Topic 18 3강 확인문제

실행: python week01/1231_model_diagnosis.py
      (1·2번은 numpy만 있으면 실행 · 3번은 torch 있으면 더미로 함수 모양 확인
       실제 997장 분석은 Colab 노트북: Oxford Pets + pets_classifier.pth + grad-cam)

[어제(12/30)와의 차이]
  12/30 1230_image_basics.py : 이미지를 배열로 다루는 기초 (크롭·필터·전처리·증강)
  12/31 1231(이 파일)        : 학습해 저장한 분류기(pets_classifier.pth, ResNet18 10품종)를
                               불러와 "어디서 틀리는지 진단"하고 "추론 정확도를 더 올리는" 3도구

[오늘의 핵심 — 진단·분석 도구 3가지]
  Confusion Matrix  행 = 실제 품종, 열 = 예측 품종 · 대각선 = 맞힘, 대각선 밖 = 혼동
                    + classification_report: Precision(열) · Recall(행) · F1(둘의 조화평균)
  Grad-CAM          마지막 합성곱 블록(layer4[-1])의 특징 지도에 예측 클래스의 기울기를 가중합
                    → 모델이 이미지의 "어디를 보고" 그 품종이라고 했는지 히트맵 (128 입력 → 4×4)
  TTA               Test-Time Augmentation — 테스트 이미지도 변형 4가지(원본·좌우 반전·대비↑·대비↓)로
                    예측해 softmax 확률을 평균 → 한 변형의 실수를 다른 변형이 보완

[핵심 명령어 체크리스트 — 순서대로]
  1 저장한 모델 불러오기 (저장 때와 '같은 구조' 먼저 → 가중치 주입)
      classifier = models.resnet18()                                  # 구조만 (weights 없음)
      classifier.fc = nn.Linear(classifier.fc.in_features, 10)        # fc 를 10클래스로 교체
      classifier.load_state_dict(torch.load("pets_classifier.pth", map_location=device))
      classifier.eval()                                               # 평가 모드 (BN 고정)
  2 전처리 (학습 때와 똑같이)
      Resize(128) → CenterCrop(128) → ToTensor() → Normalize(mean, std)
  3 테스트 셋 전체 예측 모으기
      with torch.no_grad():  outputs = classifier(images)
      preds = torch.argmax(outputs, dim=1)                            # 가장 큰 점수의 클래스
  4 Confusion Matrix · 성적표
      cm = confusion_matrix(all_labels, all_preds)
      sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=품종, yticklabels=품종)
      classification_report(all_labels, all_preds, target_names=품종, digits=3, zero_division=0)
  5 오분류 이미지 살펴보기
      wrong_idx = np.where(all_preds != all_labels)[0]
      denormalize(t) = (t * std + mean).clamp(0, 1)   → imshow(denormalize(img).permute(1, 2, 0))
  6 Grad-CAM
      cam = GradCAM(model=classifier, target_layers=[classifier.layer4[-1]])
      grayscale_cam = cam(input_tensor=img[None], targets=[ClassifierOutputTarget(pred)])[0]
      show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)          # 원본 위에 히트맵 겹치기
  7 TTA
      변형 = [원본, torch.flip(x, dims=[3]), clamp(x*1.1, -3, 3), clamp(x * 0.9, -3, 3)]
      torch.stack([softmax(model(t(x)), dim=1) for t in 변형]).mean(dim=0) → argmax

[노트북 실행 숫자 (997장)]
  정확도 0.9147 (해설 재현 0.9178) · 틀린 이미지 82장
  가장 큰 혼동: Bengal → Abyssinian 8장, Abyssinian → Bengal 7장 (둘 다 짧은 털 고양이)
  가장 약한 품종: Abyssinian — Precision 0.830 · Recall 0.796 · F1 0.812
  TTA 없음 0.9178 → TTA 있음 0.9198 (+0.20%p = 997장 중 2장 더 맞힘)

[한 줄 구분]
  증강(Augmentation) = 학습 때, 정답은 그대로 두고 입력만 무작위로 바꿈
  TTA = 예측 때, 같은 이미지를 변형 4개로 넣어 확률을 평균 (학습 증강과 비슷한 변형이어야 효과)
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:      # PyTorch가 없어도 1·2번은 그대로 실행된다
    torch = None

SELECTED_BREEDS = ["Abyssinian", "Bengal", "Persian", "Russian Blue", "Sphynx",
                   "Beagle", "Boxer", "Pomeranian", "Pug", "Samoyed"]
IMG_SIZE = 128
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ══════════════════════════════════════════════════════════════════
# 1. classification_report 읽기 — 실제 해설 표(10품종, 997장)
# ══════════════════════════════════════════════════════════════════
print("1. classification_report 읽기 (노트북 해설 값)")
precision = np.array([0.830, 0.897, 0.970, 0.913, 0.930, 0.866, 0.878, 0.989, 0.959, 0.951])
recall = np.array([0.796, 0.870, 0.960, 0.950, 0.930, 0.970, 0.869, 0.910, 0.940, 0.980])
f1 = np.array([0.812, 0.883, 0.965, 0.931, 0.930, 0.915, 0.873, 0.948, 0.949, 0.966])
support = np.array([98, 100, 100, 100, 100, 100, 99, 100, 100, 100])

print(f"   {'품종':<13} {'Precision':>9} {'Recall':>7} {'F1':>6} {'support':>8}")
for name, p, r, f, s in zip(SELECTED_BREEDS, precision, recall, f1, support):
    print(f"   {name:<13} {p:9.3f} {r:7.3f} {f:6.3f} {s:8d}")
print(f"   총 support {support.sum()}장 | macro F1 {f1.mean():.3f} (클래스 평균) | "
      f"weighted F1 {(f1 * support).sum() / support.sum():.3f} (support 가중)")
worst = int(np.argmin(f1))
print(f"   → 가장 약한 품종: {SELECTED_BREEDS[worst]} (F1 {f1[worst]:.3f}) — 98장 중 20장을 다른 품종으로")
print("   → Precision = 예측한 것 중 맞는 비율(열) · Recall = 실제 중 찾아낸 비율(행)")
print("   → F1 = 2·P·R/(P+R): 둘 다 낮아야 F1 이 낮다 (한쪽만 높으면 F1 이 받쳐 준다)")
print()


# ══════════════════════════════════════════════════════════════════
# 2. TTA — 변형 4개의 확률을 평균 내면 왜 좋아지나 (3클래스 미니 예시)
# ══════════════════════════════════════════════════════════════════
print("2. TTA 확률 평균 (정답 = Abyssinian, 3클래스 가상 확률)")
classes = SELECTED_BREEDS[:3]
# 행 = 변형(원본·좌우 반전·대비↑·대비↓), 열 = 클래스별 softmax 확률
variants = np.array([
    [0.42, 0.40, 0.18],     # 원본
    [0.50, 0.34, 0.16],     # 좌우 반전
    [0.38, 0.45, 0.17],     # 대비 ×1.1 ← 혼자서는 Bengal 로 오답
    [0.47, 0.37, 0.16],     # 대비 ×0.9
])
names = ["원본", "좌우 반전", "대비 ×1.1", "대비 ×0.9"]
for name, p in zip(names, variants):
    print(f"   {name:<8} {p.tolist()} → 예측 {classes[int(p.argmax())]}")
averaged = variants.mean(axis=0)          # torch.stack(probs).mean(dim=0) 과 같은 계산
print(f"   확률 평균 {np.round(averaged, 4).tolist()} → 예측 {classes[int(averaged.argmax())]}")
print("   → 변형마다 조금씩 다른 실수를 하면, 한쪽으로 쏠린 오답이 평균에서 눌린다")
print()


# ══════════════════════════════════════════════════════════════════
# 3. torch 있으면 — 노트북 함수 그대로 + 더미로 모양만 확인
#    (실제 997장·ResNet18 실행은 Oxford Pets 792MB + pets_classifier.pth 가 있어야 한다)
# ══════════════════════════════════════════════════════════════════
if torch is not None:
    from torchvision import models, transforms

    # ── 3 저장한 모델 불러오기 ────────────────────────────────────────
    def load_classifier(path="pets_classifier.pth", num_classes=10, device="cpu"):
        classifier = models.resnet18()                                     # 구조만 (사전 학습 가중치 불필요)
        classifier.fc = nn.Linear(classifier.fc.in_features, num_classes)  # fc: 1000 → 10
        classifier.load_state_dict(torch.load(path, map_location=device))  # 저장한 가중치 주입
        return classifier.to(device).eval()                                # 평가 모드 (BN 평균·분산 고정)

    # ── 2 데이터 준비 — 학습 때와 똑같은 전처리 ───────────────────────
    eval_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),               # 짧은 쪽 128
        transforms.CenterCrop(IMG_SIZE),           # 가운데 128×128
        transforms.ToTensor(),                     # (H,W,C) 0~255 → (C,H,W) 0~1
        transforms.Normalize(MEAN, STD),           # ImageNet mean/std
    ])

    # ── 4 테스트 셋 전체 예측 모으기 ─────────────────────────────────
    def collect_predictions(model, loader, device="cpu"):
        all_preds, all_labels = [], []
        with torch.no_grad():                                  # 추론만 → 기울기 계산 끔
            for images, labels in loader:
                outputs = model(images.to(device))
                preds = torch.argmax(outputs, dim=1)           # 점수가 가장 큰 클래스
                all_preds.extend(preds.cpu().numpy())          # GPU 텐서 → CPU → NumPy
                all_labels.extend(labels.numpy())
        all_preds, all_labels = np.array(all_preds), np.array(all_labels)
        return all_preds, all_labels, (all_preds == all_labels).mean()

    # ── 5 Confusion Matrix · classification_report ───────────────────
    def confusion_table(all_labels, all_preds):
        from sklearn.metrics import confusion_matrix
        return confusion_matrix(all_labels, all_preds)         # 행 = 실제, 열 = 예측
    # 시각화: sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=품종, yticklabels=품종)
    # 성적표: classification_report(all_labels, all_preds, target_names=품종, digits=3, zero_division=0)

    # ── 6 오분류 이미지 — 정규화 되돌리기 ────────────────────────────
    def denormalize(tensor):
        m = torch.tensor(MEAN).view(3, 1, 1)                   # 채널마다 따로
        s = torch.tensor(STD).view(3, 1, 1)
        return (tensor * s + m).clamp(0, 1)                    # imshow → permute(1, 2, 0)

    # ── 7 Grad-CAM (pip install grad-cam) ────────────────────────────
    def make_gradcam(classifier):
        from pytorch_grad_cam import GradCAM
        return GradCAM(model=classifier, target_layers=[classifier.layer4[-1]])
    # cam(input_tensor=img_t.unsqueeze(0), targets=[ClassifierOutputTarget(int(pred))])[0]
    #   → show_cam_on_image(denormalize(img_t).permute(1,2,0).numpy(), grayscale_cam, use_rgb=True)

    # ── 8 TTA — 네 변형의 확률을 평균 ───────────────────────────────
    tta_transforms = [
        lambda x: x,                            # ① 원본
        lambda x: torch.flip(x, dims=[3]),      # ② 좌우 반전 — (배치, 채널, 높이, 너비) 의 너비 축
        lambda x: torch.clamp(x * 1.1, -3, 3),  # ③ 대비 조금 높게 (정규화된 값에 곱함)
        lambda x: torch.clamp(x * 0.9, -3, 3),  # ④ 대비 조금 낮게
    ]

    @torch.no_grad()
    def predict_tta(model, image_batch, transform_list=tta_transforms):
        model.eval()
        probs = [torch.softmax(model(t(image_batch)), dim=1) for t in transform_list]
        return torch.stack(probs).mean(dim=0)   # 변형별 확률 → 평균 (배치, 클래스)

    # ── 더미로 함수 모양만 확인 (실제 ResNet18·997장은 노트북에서) ────
    torch.manual_seed(0)
    dummy = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # (N,3,128,128) → (N,8,64,64)
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),                           # → (N,8)
        nn.Linear(8, 10),                                                # → (N,10) 클래스 점수
    )
    batch = torch.randn(4, 3, IMG_SIZE, IMG_SIZE)                        # 128×128 RGB 4장
    base_prob = torch.softmax(dummy(batch), dim=1)
    tta_prob = predict_tta(dummy, batch)
    print("3. torch 확인 (더미 4장)")
    print("   모델 출력:", tuple(dummy(batch).shape), "→ softmax 확률:", tuple(base_prob.shape))
    print("   predict_tta:", tuple(tta_prob.shape), "| 행 합(확률 합):", [round(float(v), 3) for v in tta_prob.sum(1)])
    print("   TTA 전 예측:", base_prob.argmax(1).tolist(), "→ TTA 후:", tta_prob.argmax(1).tolist())
    std_img = (torch.rand(3, IMG_SIZE, IMG_SIZE) - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    back = denormalize(std_img)
    print(f"   denormalize: {tuple(std_img.shape)} → 범위 {back.min():.2f}~{back.max():.2f} "
          f"→ permute(1,2,0) = {tuple(back.permute(1, 2, 0).shape)}")
else:
    print("3. PyTorch가 없어서 실습은 건너뜁니다. (설치: pip install torch torchvision)")
    print("   ① 불러오기  models.resnet18() → fc = nn.Linear(fc.in_features, 10) → load_state_dict → eval()")
    print("   ② 예측      with torch.no_grad() → torch.argmax(classifier(images), dim=1)")
    print("   ③ 혼동행렬  confusion_matrix(정답, 예측) · sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\")")
    print("   ④ 성적표    classification_report(정답, 예측, target_names=품종) → Precision·Recall·F1 (Abyssinian 0.812 최저)")
    print("   ⑤ 오분류    np.where(all_preds != all_labels)[0] → denormalize(t) = (t*std+mean).clamp(0,1) → permute(1,2,0)")
    print("   ⑥ Grad-CAM  GradCAM(model=classifier, target_layers=[classifier.layer4[-1]]) · ClassifierOutputTarget(예측)")
    print("   ⑦ TTA       [원본, flip(dims=[3]), clamp(x*1.1,-3,3), clamp(x*0.9,-3,3)] → softmax → stack().mean(0)")
    print("   노트북 숫자: 정확도 0.9147(해설 0.9178) · 오분류 82/997 · TTA 0.9178 → 0.9198 (+0.20%p)")
