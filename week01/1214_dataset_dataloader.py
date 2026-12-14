# 12/14 Dataset 과 DataLoader — Fashion-MNIST MLP 분류 — 핵심 명령어부터
# 실행: python week01/1214_dataset_dataloader.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어]
#   1. class MyDataset(Dataset):
#          __len__(self)            전체 샘플 개수를 돌려준다
#          __getitem__(self, idx)   idx 번째 (입력, 라벨) 한 쌍을 돌려준다
#                                   → Dataset 은 '샘플 하나 꺼내는 규칙'만 정한다
#   2. DataLoader(dataset, batch_size=64, shuffle=True)
#                                   샘플을 64개씩 묶어 준다. 학습용은 섞고(shuffle=True),
#                                   테스트용은 섞지 않는다(shuffle=False)
#   3. nn.Flatten()                 (배치, 1, 28, 28) → (배치, 784) 로 펴 준다
#   4. nn.Sequential(...)           층을 순서대로 쌓은 MLP: 784 → 128 → 64 → 10
#                                   마지막 층에는 활성화 함수를 넣지 않는다
#   5. nn.CrossEntropyLoss()        분류 손실. Softmax 계산이 안에 들어 있다
#   6. optimizer.zero_grad() → loss.backward() → optimizer.step()
#                                   기울기 지우고 → 역전파 → 가중치 업데이트 (미니배치마다)
#   7. model.eval() + torch.no_grad()
#                                   추론 모드. 예측 클래스는 outputs.argmax(dim=1)
#
# [한 줄 구분]
#   Dataset    = 문제집 (샘플 하나를 꺼내는 규칙)
#   DataLoader = 문제집에서 64장씩 뽑아 주는 사람 (묶기 + 섞기)


# ── 1. Dataset: 샘플 하나를 꺼내는 규칙 ─────────────────────────
# PyTorch 는 데이터를 '한 번에 다' 쓰지 않는다. 샘플을 하나씩 달라고 요청한다.
# 그 요청에 답하는 클래스가 Dataset 이고, 두 가지만 있으면 된다.
#
#   __len__      : 전체 샘플이 몇 개인가
#   __getitem__  : idx 번째 샘플의 (입력, 라벨) 은 무엇인가
#
# 문제집에 비유하면 __len__ 은 '총 문제 수', __getitem__ 은 'n번 문제를 펴는 일'이다.
# 이미지를 어떻게 읽고 라벨을 어떻게 붙일지는 여기에만 적으면 되고,
# 학습 코드는 데이터가 이미지인지 표인지 몰라도 된다.

try:
    import torch
    from torch import nn, optim
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # PyTorch 가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None

if torch is None:
    print("PyTorch 가 없어서 실험은 건너뜁니다. (설치: pip install torch)")
else:
    torch.manual_seed(0)

    # ── 2. 작은 예제로 묶는 규칙 확인하기 ───────────────────────
    # 입력 3개짜리 샘플 20개를 8개씩 묶어 본다. (숫자는 전부 가짜다)
    class ToyDataset(Dataset):
        """가짜 데이터를 담는 가장 단순한 Dataset."""

        def __init__(self, x, y):
            self.x = x
            self.y = y

        def __len__(self):
            return len(self.x)          # 전체 샘플 개수

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]   # idx 번째 입력과 라벨

    toy_set = ToyDataset(torch.randn(20, 3), torch.randint(0, 2, (20,)))
    toy_loader = DataLoader(toy_set, batch_size=8, shuffle=False)

    print(f"샘플 수: {len(toy_set)}")
    for x_batch, y_batch in toy_loader:
        print(f"  배치 모양: {tuple(x_batch.shape)}, 라벨 모양: {tuple(y_batch.shape)}")

    # 20개를 8개씩 묶으면 8 + 8 + 4 → 미니배치 3개.
    # 마지막 미니배치는 남은 샘플로 만들어서 크기가 더 작을 수 있다.
    print(f"→ 미니배치 수: {len(toy_loader)} "
          f"(= ceil(20 / 8), 마지막 배치는 작아도 된다)\n")


    # ── 3. Fashion-MNIST 는 어떻게 생겼나 ────────────────────────
    # 옷·신발·가방 사진 7만 장(학습 6만 + 테스트 1만). MNIST 와 같은 28×28 흑백.
    # 라벨은 0~9 정수 10개 클래스다.
    CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    print("클래스 10개:", ", ".join(f"{i}={n}" for i, n in enumerate(CLASS_NAMES)))

    # 실제 수업 코드는 이렇게 쓴다 (인터넷에서 7만 장을 내려받는다):
    #   from torchvision import datasets, transforms
    #   train_set = datasets.FashionMNIST(root="./data", train=True,
    #                                     download=True, transform=transforms.ToTensor())
    #   test_set  = datasets.FashionMNIST(root="./data", train=False,
    #                                     download=True, transform=transforms.ToTensor())
    #   train_loader = DataLoader(train_set, batch_size=64, shuffle=True)   # 학습용은 섞음
    #   test_loader  = DataLoader(test_set,  batch_size=64, shuffle=False)  # 테스트는 안 섞음
    #   images.shape → (64, 1, 28, 28) / len(train_loader) → 938, len(test_loader) → 157
    #
    # 이 파일은 내려받기 없이 어디서나 그대로 돌아가도록, 같은 모양의 '가짜 사진'을 쓴다.
    # 클래스마다 정해진 위치에 밝은 네모를 하나 찍어 두면, 모델이 그 위치를 단서로 배운다.
    class FakeImageDataset(Dataset):
        """Fashion-MNIST 대신 쓰는 28×28 가짜 이미지 데이터셋 (다운로드 불필요)."""

        def __init__(self, n, seed=0, noise=1.2):
            g = torch.Generator().manual_seed(seed)
            self.labels = torch.randint(0, 10, (n,), generator=g)
            self.images = torch.randn(n, 1, 28, 28, generator=g) * noise
            for i, label in enumerate(self.labels):
                row = (label // 5) * 14          # 클래스마다 다른 줄
                col = (label % 5) * 5 + 1        # 클래스마다 다른 칸
                self.images[i, 0, row:row + 6, col:col + 6] += 1.0

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.images[idx], self.labels[idx]

    train_set = FakeImageDataset(600, seed=0)
    test_set = FakeImageDataset(200, seed=1)

    torch.manual_seed(0)  # 섞는 순서와 가중치 초깃값을 실행마다 같게 고정
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

    images, labels = next(iter(train_loader))
    print(f"images: {tuple(images.shape)}  labels: {tuple(labels.shape)}")
    print(f"미니배치 수: train {len(train_loader)}, test {len(test_loader)}")
    print("→ 한 장은 (1, 28, 28), 묶으면 (64, 1, 28, 28). 1 epoch = 미니배치를 다 한 번씩\n")


    # ── 4. 모델: 784 → 128 → 64 → 10 ───────────────────────────
    # nn.Flatten() 이 (배치, 1, 28, 28) 을 (배치, 784) 로 펴 준다.
    # 마지막 층(10)에는 활성화 함수를 넣지 않는다 — CrossEntropyLoss 가 Softmax 를 포함한다.
    model = nn.Sequential(
        nn.Flatten(),               # 784칸으로 펴기
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),          # 클래스 10개의 점수(logit)
    )

    outputs = model(images)
    print("모델 출력 모양:", tuple(outputs.shape), "→ 사진 한 장마다 10개 점수")
    print(f"학습 전 손실: {nn.CrossEntropyLoss()(outputs, labels).item():.4f} "
          f"(= ln 10 ≈ 2.303, 10개 중 찍는 수준)\n")


    # ── 5. 손실 함수와 Optimizer ───────────────────────────────
    loss_fn = nn.CrossEntropyLoss()                      # 분류용
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 학습률 0.001


    # ── 6. 학습 루프: 미니배치마다 다섯 단계 ───────────────────
    #   1) zero_grad  지난번 기울기 지우기 (안 지우면 기울기가 쌓인다)
    #   2) forward    예측
    #   3) loss       정답과 비교
    #   4) backward   역전파로 기울기 계산
    #   5) step       기울기 방향으로 가중치 업데이트
    def train_one_epoch(model, loader, optimizer, loss_fn):
        model.train()                    # 학습 모드 (Dropout·BatchNorm 켜짐)
        total_loss = 0.0
        for images, labels in loader:
            outputs = model(images)      # 2. 예측
            loss = loss_fn(outputs, labels)  # 3. 손실
            optimizer.zero_grad()        # 1. 기울기 초기화
            loss.backward()              # 4. 역전파
            optimizer.step()             # 5. 가중치 업데이트
            total_loss += loss.item()
        return total_loss / len(loader)  # 미니배치 손실의 평균


    # ── 7. 정확도: 추론 모드로 재기 ────────────────────────────
    def evaluate(model, loader):
        model.eval()                     # 추론 모드 (Dropout·BatchNorm 꺼짐)
        correct, total = 0, 0
        with torch.no_grad():            # 추론에는 기울기가 필요 없다 (메모리 절약)
            for images, labels in loader:
                predictions = model(images).argmax(dim=1)  # 점수가 가장 높은 클래스
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        return correct / total


    # ── 8. 4 epoch 학습시키며 손실과 정확도 보기 ────────────────
    def pad(text, width):
        """한글이 두 칸을 차지해도 표가 반듯하게 보이도록 칸을 채운다."""
        import unicodedata
        w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
        return text + " " * max(0, width - w)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                          nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(pad("epoch", 8) + pad("학습 손실", 12) + "테스트 정확도")
    print("-" * 40)
    for epoch in range(1, 5):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        accuracy = evaluate(model, test_loader)
        print(pad(str(epoch), 8) + pad(f"{train_loss:.4f}", 12) + f"{accuracy * 100:.2f}%")

    print(f"→ 학습 전 손실은 2.3 근처였는데 지금은 {train_loss:.4f} "
          f"— 미니배치마다 다섯 단계를 반복한 결과다.")
    print("→ 노이즈가 섞인 가짜 데이터라 정확도가 100% 까지 가지 않고 조금씩 오른다 "
          "(실제 Fashion-MNIST 도 88% 정도에서 막힌다).")
    print("→ 똑같은 코드라도 데이터가 어려우면 정확도가 달라진다: "
          "MNIST 97% 안팎 vs Fashion-MNIST 88% 정도\n")

    # 틀린 사진을 모아 보는 것도 같은 흐름이다 (선택 문제):
    #   predictions = model(images).argmax(dim=1)
    #   if predictions[i] != labels[i]: ...   # 예측이 정답과 다른 샘플만 모은다
    # Fashion-MNIST 에서는 Coat↔Pullover, Shirt↔T-shirt/top 처럼 비슷한 윗옷끼리 주로 틀린다.


# ── 확인문제 정리 (TOPIC 13 3강) ───────────────────────────────
# Dataset        __len__ 은 전체 개수, __getitem__ 은 idx 번째 (입력, 라벨). 이 둘이면 충분
# DataLoader     batch_size 개씩 묶는다. 학습은 shuffle=True, 테스트는 False
# 마지막 배치    남은 샘플로 만들어서 batch_size 보다 작을 수 있다 (20 → 8, 8, 4)
# 미니배치 수     ceil(샘플 수 / batch_size). 6만/64 → 938, 1만/64 → 157
# 입력 펴기      nn.Flatten() 으로 (배치, 1, 28, 28) → (배치, 784)
# 출력층         클래스 수만큼(10) 두고 활성화 함수를 넣지 않는다. Softmax 는 손실 안에
# 학습 5단계     zero_grad → forward → loss → backward → step, 미니배치마다 반복
# 정확도         model.eval() + torch.no_grad(), argmax(dim=1) 로 예측 클래스 비교
# epoch          미니배치 전부를 한 번씩 학습하는 단위. 학습 손실이 줄어도 정확도는 따로 본다
