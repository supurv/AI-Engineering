# 12/15 PyTorch 텐서 기초 — 미션 4 Part 1 정리 — 핵심 명령어부터
# 실행: python week01/1215_pytorch_basics.py
#      (PyTorch 필요: pip install torch)
#
# [핵심 명령어]
#   1. torch.arange(0, 12, dtype=torch.float32)   0~11 정수 12개를 float32 1차원 텐서로
#   2. .reshape(3, 4)  /  .view(3, 4)             모양만 (3, 4) 로 바꾼다. 원소는 그대로
#   3. t[2]  /  t[:, -1]  /  t[1:3, 1:4]          세 번째 행 / 마지막 열 / 1~2행·1~3열
#   4. .squeeze()  /  .unsqueeze(-1)              크기 1 인 차원을 없앤다 / 하나 끼워 넣는다
#   5. .long()  /  .float()  /  .dtype            타입 캐스팅 (long 은 소수점 버림) / 타입 확인
#   6. torch.cat((a, b), dim=0)  /  torch.stack((a, b))
#                                                 기존 차원을 따라 잇기 / 새 차원을 만들어 쌓기
#   7. m1 @ m2  /  m1 * m3                        행렬곱 / 원소별 곱 (모양이 같아야 함)
#   8. requires_grad=True → y.backward() → x.grad  autograd 로 기울기 구하기
#   9. F.relu(z)  /  torch.sigmoid(z)  /  F.softmax(logits, dim=0)   활성화 함수
#  10. .to(device)                                device = "cuda" if torch.cuda.is_available() else "cpu"
#
# [한 줄 구분]
#   shape  = 각 차원의 크기       (3, 4) 는 '3행 4열'
#   dtype  = 원소의 타입          float32(실수) / int64(long, 정수) / bool
#   reshape·view = 모양만 바꾼다 (원소 수가 같아야 한다)
#   squeeze·unsqueeze = 크기 1 차원을 지운다 / 넣는다 (원소 수는 그대로)

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # PyTorch 가 없는 컴퓨터에서도 파일이 끝까지 실행되도록
    torch = None

if torch is None:
    print("PyTorch 가 없어서 실험은 건너뜁니다. (설치: pip install torch)")
else:
    torch.manual_seed(42)  # randn 결과를 실행마다 같게 고정


    # ── 1. 텐서 만들기: arange → view ───────────────────────────
    # 넘파이 배열과 거의 같지만, GPU 로 올릴 수 있고 기울기를 자동으로 구한다.
    # arange(0, 12) 는 0부터 11까지 12개. dtype 을 안 적으면 정수(int64)가 된다.
    t1 = torch.arange(0, 12, dtype=torch.float32).view(3, 4)
    # view(3, 4) = 1차원 12개를 3행 4열로 '보는 방식만' 바꾼다. 값은 0, 1, 2 … 순서 그대로.
    print("t1 =\n", t1)
    print(f"shape: {tuple(t1.shape)}, dtype: {t1.dtype}, 원소 수: {t1.numel()}")
    print("→ 0~11 이 행부터 차례로 채워진다. [0,0]=0, [2,3]=11\n")

    # reshape 와 view 는 거의 같은 일을 한다. 차이는 '메모리를 그대로 보는가'.
    #   view    : 메모리 모양만 바꾼다 → 원본이 연속(contiguous)이 아니면 오류
    #   reshape : 안 되면 알아서 복사해서 바꾼다 → 대체로 이걸 쓰면 된다
    print("view 와 reshape 가 같은 값인가:",
          torch.equal(t1, torch.arange(12, dtype=torch.float32).reshape(3, 4)))
    # 크기에 -1 을 하나 두면 "나머지는 알아서" 라는 뜻이다. 12개 → (3, -1) = (3, 4)
    print("reshape(3, -1) →", tuple(torch.arange(12, dtype=torch.float32).reshape(3, -1).shape), "\n")


    # ── 2. 인덱싱과 슬라이싱: 넘파이와 같은 규칙 ────────────────
    t2 = torch.arange(20).reshape(4, 5)
    print("t2 =\n", t2)

    row2 = t2[2]            # 세 번째 행 (인덱스는 0부터) → 1차원 (5,)
    col_last = t2[:, -1]    # ':' 는 모든 행, -1 은 마지막 → 1차원 (5,)
    sub = t2[1:3, 1:4]      # 1~2행, 1~3열 → 2차원 (2, 3). 끝 번호는 포함되지 않는다

    print("row2     :", row2, tuple(row2.shape))
    print("col_last :", col_last, tuple(col_last.shape))
    print("sub      :\n", sub, tuple(sub.shape))
    # 슬라이싱은 복사가 아니라 원본 메모리를 '같이 본다' → 한쪽을 고치면 다른 쪽도 바뀐다.
    # 통째로 떼어내고 싶으면 .clone() 을 쓴다.
    print("→ sub 와 t2 가 같은 메모리를 보는가:",
          sub.untyped_storage().data_ptr() == t2.untyped_storage().data_ptr())
    print("→ 행 하나만 꺼내면 차원이 하나 줄어 (5,) 가 된다. 모양을 유지하려면 t2[2:3]\n")


    # ── 3. 모양 바꾸기: squeeze / unsqueeze / reshape ───────────
    # 크기 1 인 차원은 '자리만 차지하는 상자'다. 배치・채널・길이처럼 의미를 붙이려고
    # 일부러 넣기도 하고(unsqueeze), 모델이 요구하지 않으면 지운다(squeeze).
    t3 = torch.randn(3, 1, 4)
    a = t3.squeeze()           # 크기 1 인 차원을 전부 제거 → (3, 4)
    b = a.unsqueeze(-1)        # 맨 뒤에 크기 1 차원 추가 → (3, 4, 1)
    c = t3.reshape(2, 6)       # 12개를 2행 6열로 재배열 → (2, 6)

    print(f"t3 {tuple(t3.shape)}  → squeeze {tuple(a.shape)}  → unsqueeze(-1) {tuple(b.shape)}")
    print(f"reshape(2, 6) {tuple(c.shape)}")
    print("→ 값은 하나도 안 바뀌고 모양만 바뀐다:", torch.equal(c.flatten(), t3.flatten()))
    print("→ squeeze(dim=0) 처럼 차원을 지정하면 그 차원만 지운다 (크기가 1 이 아니면 그대로)")
    print("→ unsqueeze(0) 은 맨 앞, unsqueeze(-1) 은 맨 뒤\n")


    # ── 4. 타입 캐스팅: long ↔ float ───────────────────────────
    # 모델 가중치는 float32, 분류 라벨은 long(int64) 이어야 한다.
    # CrossEntropyLoss 가 라벨을 long 으로 요구하는 대표적인 예다.
    t4 = torch.tensor([1.7, 2.3, 3.9])
    t4_long = t4.long()        # 실수 → 정수: 반올림이 아니라 소수점 '버림' (1.7 → 1)
    t4_float = t4_long.float() # 정수 → 다시 float32

    print(f"t4       {[round(v, 2) for v in t4.tolist()]}  {t4.dtype}")
    print(f"→ long   {t4_long.tolist()}  {t4_long.dtype}   (반올림 아님, 소수점 버림)")
    print(f"→ float  {t4_float.tolist()}  {t4_float.dtype}\n")


    # ── 5. 이어붙이기: cat vs stack ────────────────────────────
    # cat   : 이미 있는 차원을 따라 이어 붙인다 → 차원 수가 그대로 (2, 3) + (2, 3) = ...
    # stack : 차원을 하나 새로 만들어 쌓는다 → 차원 수가 하나 늘어난다
    a5 = torch.ones(2, 3)
    b5 = torch.zeros(2, 3)

    cat0 = torch.cat((a5, b5), dim=0)   # 위아래로 → (4, 3)
    cat1 = torch.cat((a5, b5), dim=1)   # 옆으로   → (2, 6)
    stacked = torch.stack((a5, b5))     # 새 차원으로 → (2, 2, 3)

    print(f"cat(dim=0) {tuple(cat0.shape)}   cat(dim=1) {tuple(cat1.shape)}   "
          f"stack {tuple(stacked.shape)}")
    print("→ cat 은 이어 붙이기(차원 수 그대로), stack 은 쌓기(차원 +1)")
    print("→ stack 은 '같은 모양끼리만' 쌓을 수 있다: 이미지 64장 (64, 1, 28, 28) 을\n"
          "  배치 2개로 묶으면 stack → (2, 64, 1, 28, 28)\n")


    # ── 6. 행렬곱과 원소곱: 기호가 다르면 계산도 다르다 ─────────
    # @ (또는 torch.mm) : 행렬곱. (2, 3) @ (3, 4) → (2, 4). 안쪽 3 이 맞아야 한다
    # *                 : 원소별 곱. 모양이 같아야 하고 모양은 그대로
    m1 = torch.tensor([[1., 2., 3.],
                       [4., 5., 6.]])
    m2 = torch.ones(3, 4)
    m3 = torch.full((2, 3), 2.)

    mm = m1 @ m2        # 각 행의 합이 4칸에 복사된다 → [6, 6, 6, 6], [15, 15, 15, 15]
    ew = m1 * m3        # 원소마다 2배 → [[2, 4, 6], [8, 10, 12]]

    print("mm (2,3)@(3,4) =\n", mm)
    print("ew (2,3)*(2,3) =\n", ew)
    print("→ nn.Linear 가 하는 일이 바로 x @ W + b 다. @ 안쪽 차원(3)이 맞아야 한다\n")


    # ── 7. autograd: 기울기를 자동으로 구한다 ──────────────────
    # requires_grad=True 를 붙이면 그 텐서에서 이어지는 계산이 '그래프'로 기록된다.
    # y.backward() 한 번이면 연쇄 법칙으로 기울기가 x.grad 에 채워진다.
    #   y = x² + 3x  →  dy/dx = 2x + 3  →  x = 2 이면 7
    x = torch.tensor(2.0, requires_grad=True)
    y = x ** 2 + 3 * x
    y.backward()   # 역전파 (여기서는 스칼라 y 하나라 인자 없이 부른다)

    print(f"y = {y.item()}   dy/dx (x=2) = {x.grad.item()}   (2x+3 = 7)")
    # 같은 식을 손으로: 기울기를 여러 번 구하면 grad 에 '쌓인다' → 다음 계산 전에 zero_()
    y2 = x ** 2 + 3 * x
    y2.backward()
    print(f"→ backward 를 또 부르면 grad 가 더해진다: {x.grad.item()} (= 7 + 7)")
    x.grad.zero_()
    print("→ 학습 루프에서 zero_grad() 를 먼저 부르는 이유가 이것\n")


    # ── 8. 활성화 함수: ReLU / Sigmoid / Softmax ───────────────
    # ReLU    : 음수는 0, 양수는 그대로 → 은닉층의 기본
    # Sigmoid : 0~1 로 눌러 확률처럼 → 이진 분류의 출력
    # Softmax : 여러 점수를 '합이 1 인 확률'로 → 다중 분류의 출력
    z = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    logits = torch.tensor([1.0, 2.0, 3.0])

    relu_out = F.relu(z)
    sig_out = torch.sigmoid(z)
    probs = F.softmax(logits, dim=0)

    print("z       :", z.tolist())
    print("ReLU    :", relu_out.tolist())
    print("Sigmoid :", [round(v, 4) for v in sig_out.tolist()], "→ Sigmoid(0) = 0.5")
    print("Softmax :", [round(v, 4) for v in probs.tolist()], f"→ 합 {probs.sum().item():.4f}")
    print("→ CrossEntropyLoss 안에 Softmax 가 들어 있다. 그래서 모델 출력에는 Softmax 를 붙이지 않고\n"
          "  점수(logit)를 그대로 넣는다\n")


    # ── 9. device: GPU 가 있으면 GPU, 없으면 CPU ───────────────
    # 모델과 데이터가 같은 device 에 있어야 계산된다. 한 줄로 적어 두면 어디서나 돈다.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t9 = torch.randn(2, 2)
    t9_dev = t9.to(device)

    print(f"device: {device}, t9_dev.device: {t9_dev.device}")
    print("→ 미션 5 부터는 model.to(device), data.to(device) 를 습관처럼 붙인다\n")


    # ── 10. (심화 1 맛보기) 손실 함수: 직접 계산 vs 내장 ─────────
    # MSE        : 오차 제곱의 평균. 회귀에서 쓴다
    # CrossEntropy: 분류용. Softmax + 정답 클래스의 -log 를 한 번에 계산한다
    pred = torch.tensor([2.5, 0.0, 2.0])
    target = torch.tensor([3.0, -0.5, 2.0])
    logits2 = torch.tensor([[2.0, 0.5, 0.3],
                            [0.2, 2.5, 0.1]])
    labels = torch.tensor([0, 1])   # 정답 클래스 번호 (원-핫 아님, long)

    mse_manual = torch.mean((pred - target) ** 2)
    mse_builtin = nn.MSELoss()(pred, target)
    ce = nn.CrossEntropyLoss()(logits2, labels)

    print(f"MSE 직접: {mse_manual.item():.4f}   MSE 내장: {mse_builtin.item():.4f}   "
          f"CrossEntropy: {ce.item():.4f}")
    print("→ ((0.5)² + (0.5)² + 0²) / 3 = 1/6 ≈ 0.1667. 내장 함수와 같은 값이 나온다")
    print("→ 라벨은 정수(long), 모델 출력은 logit 그대로 — 이 두 가지가 CrossEntropy 의 규칙\n")


# ── 오늘의 확인문제 정리 (미션 4 Part 1) ───────────────────────
# 텐서 만들기   torch.arange(0, 12, dtype=torch.float32).view(3, 4) → (3, 4) float32
# 모양 바꾸기   view·reshape = 모양만 변경(원소 수 동일), view 는 연속 메모리에서만
# 인덱싱        t[2] 행 하나, t[:, -1] 마지막 열, t[1:3, 1:4] 부분 텐서 (끝 번호 제외)
# squeeze       크기 1 차원 제거 (3,1,4) → (3,4)
# unsqueeze     크기 1 차원 추가, unsqueeze(-1) 은 맨 뒤 → (3,4,1)
# dtype         가중치 float32 / 라벨 long(int64). .long() 은 소수점 버림
# cat 과 stack  cat = 기존 차원을 따라 이어붙임, stack = 새 차원을 만들어 쌓음
# @ 와 *        @ 는 행렬곱((2,3)@(3,4)→(2,4)), * 는 원소별 곱(모양 그대로)
# autograd      requires_grad=True → backward() → x.grad. 쌓이므로 zero_() 로 초기화
# 활성화        ReLU(음수 0) / Sigmoid(0~1) / Softmax(합 1, dim 지정)
# 손실          MSE 직접 계산 = nn.MSELoss, 분류는 logit + long 라벨로 CrossEntropy
