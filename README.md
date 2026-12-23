# resyst-lab

**Coded inference hệ thống hoá thành mã Reed–Solomon tổng quát, giải mã
exact bằng số hữu tỉ**: K query hệ thống, worker parity nhận query mã
hoá lệch nhẹ, K+2E+S worker chịu E worker Byzantine và S straggler.
Lab định nghĩa mô hình tường minh, giải mã Berlekamp–Welch trên Q với
một error locator chung cho mọi đầu ra, đối chiếu oracle liệt kê tập
con, census mọi tập straggler/Byzantine, và đo coding mismatch khi mô
hình phi tuyến — mọi phép tính là `Fraction` exact.

Lấy cảm hứng từ *ReSyst: Model-Agnostic Systematic Coded Inference with
Generalized Reed-Solomon Decoding* (Ramy E. Ali, arXiv:2612.37644, nộp
22/12/2026) — replication cần K(S+2E+1) bản sao, ApproxIFER dùng
2(K+E)+S worker khi E>0, còn mã Berrut là mã Reed–Solomon tổng quát tại
mọi nút phân biệt nên với mẫu số đã biết, dự đoán của mô hình affine
khôi phục exact từ K+2E+S worker (ít hơn K) với một error locator chung
cho mọi đầu ra; ReSyst gửi query hệ thống và query mã hoá lệch nhẹ tới
parity worker khi có ít nhất 2K worker, 12 query + hai lỗi Gaussian thì
24 worker thắng ApproxIFER 28 worker 2,8–27,1 điểm phần trăm, trên
speech locator chỉ góp 3,3 điểm còn mã hoá/tái cấu trúc góp 28,3 điểm.
**Lab này chỉ đọc abstract**, không tái lập hệ thống hay số liệu của tác
giả; mô hình nút/trọng số/decoder dưới đây do lab tự định nghĩa tường
minh.

## Mô hình của lab

- K query hệ thống x₀…x_{K−1} (vector trên Q), dự đoán yᵢ = f(xᵢ) ∈ Q^m.
  Worker hệ thống trả yᵢ trực tiếp. Nút hệ thống tᵢ = i, trọng số kiểu
  Berrut wᵢ = (−1)ⁱ (lựa chọn của lab).
- Worker parity tại nút s (phân biệt với mọi tᵢ) nhận query mã hoá
  x(s) = Σᵢ cᵢ(s)xᵢ với cᵢ(s) = [wᵢ/(s−tᵢ)] / Σₗ[wₗ/(s−tₗ)]. Hệ số
  cộng lại đúng 1, nên với mô hình **affine** dự đoán parity bằng đúng
  Σᵢ cᵢ(s)yᵢ; với mô hình phi tuyến, hiệu số là **coding mismatch**.
- Nhân reply với mẫu số đã biết biến mọi reply thành giá trị của cùng
  một đa thức P bậc < K: hệ thống zᵢ = P(tᵢ) = wᵢyᵢ∏_{l≠i}(tᵢ−tₗ),
  parity z = P(s) = r(s)·D(s)·∏ₗ(s−tₗ) với r(s) = Σᵢcᵢ(s)yᵢ và
  D(s) = Σₗwₗ/(s−tₗ). Vậy các reply là một codeword Reed–Solomon tổng
  quát: K+2E+S reply chịu E lỗi Byzantine + S straggler (xoá).
- **Decoder**: Berlekamp–Welch trên Q — locator Λ monic bậc E dùng chung
  cho cả m đầu ra, Qₒ = Λ·Pₒ bậc < K+E, khử Gauss exact. **Oracle** độc
  lập: thử mọi tập con K reply, nội suy, giữ đa thức khớp ít nhất
  (số reply − E) reply; hai ứng viên khác nhau thì báo mơ hồ.
- Mô hình phi tuyến của lab: affine + ε·g(x), g ∈ {(u·x)², (u·x)³,
  |u·x|} với u = (1, 1/2, 1/3, …). Độ khuếch đại nhiễu của một tập con
  giải mã: maxᵢ Σⱼ|∂yᵢ/∂replyⱼ| exact.

## Phát hiện chính (benchmark 8 bảng, `python3 -m benchmarks.bench`)

- **Tiết kiệm đúng K worker, replication phình nhân**: K=12, E=2, S=8:
  replication 156, scheme 2(K+E)+S là 36, GRS K+2E+S là 24; K=48, E=8,
  S=16: 1.584 so 128 so 80. Hiệu số so với 2(K+E)+S luôn đúng K khi
  E>0 — không hơn, không kém.
- **Ngưỡng sắc tuyệt đối**: census mọi tập straggler/Byzantine tại đúng
  ngưỡng giải mã exact 42/42 (K=4,E=1,S=1), 21/21 (K=3,E=2), 252/252
  (K=5,E=1,S=2 và K=4,E=2,S=1). Bớt một reply (K+2E−1) là mơ hồ thật:
  dựng được hai đa thức P, P′ cùng giải thích reply nhận được với đúng
  E lỗi mỗi phía, oracle báo mơ hồ ở cả ba cấu hình kiểm. Độ lớn lỗi
  Byzantine không quan trọng: 10⁻⁶, 1 hay 10⁶ đều giải mã exact như
  nhau.
- **Mismatch là Θ(δ), không phải Θ(δ²)**: parity lệch δ khỏi nút hệ
  thống t=1, mô hình affine + (1/10)(u·x)²: |mismatch| = 1,77e−1 tại
  δ=1/2, 4,84e−2 tại 1/10, 4,69e−3 tại 1/100, 4,67e−4 tại 1/1000 —
  giảm đúng 10 lần mỗi bậc δ. Muốn mismatch nhỏ 100 lần phải đưa nút
  parity gần hơn 100 lần, và cái giá nằm ở bảng khuếch đại dưới đây.
- **Mismatch tỉ lệ tuyến tính ε và phụ thuộc hình học phi tuyến**: nút
  parity xa s=9/2, ε=1/10: bậc hai 4,26e−1, bậc ba 1,19, kink |u·x|
  3,53e−2; nhưng kink không qua điểm gãy (mọi u·x cùng dấu) cho mismatch
  **đúng 0** — |·| là affine trên miền đó. Mô hình affine mismatch đúng
  0 ở mọi nút.
- **Offset nhỏ chỉ an toàn khi parity thay thế nút song sinh của nó**:
  khuếch đại nhiễu của tập con toàn hệ thống là 1, tập con nặng parity
  (3,4,5,6) là 554,5. Parity tại 1+δ thay worker 1: khuếch đại
  1,222 → 1,020 → 1,002 khi δ = 1/10 → 1/100 → 1/1000 (tiến về 1);
  nhưng parity đứng cạnh nút song sinh 1 và thay worker 3: khuếch đại
  41,2 → 401 → 4.001, tức ~4/δ. Cùng một nút parity gần, dùng sai vai
  trò thì nhiễu reply bị nhân hàng nghìn lần.
- **Một locator chung gãy khi lỗi lệch toạ độ**: cùng một worker làm
  hỏng cả hai toạ độ đầu ra thì locator chung E=1 giải mã exact; hai
  worker khác nhau mỗi người hỏng một toạ độ thì locator chung E=1
  thất bại (phải E=2), trong khi giải mã riêng từng đầu ra với E=1 mỗi
  phía vẫn exact. Giả định ngầm của locator chung là lỗi thuộc về
  worker, không thuộc về toạ độ.
- **Decoder exact giòn trước mismatch**: K=4, E=1, parity lệch 1/100
  (mismatch ~4,7e−3), một lỗi Byzantine trên worker hệ thống: Berlekamp–
  Welch exact **thất bại ở mọi độ lớn lỗi** kể cả lỗi 0 — mismatch khác
  0 nào cũng là một lỗi exact phụ thêm vượt ngân sách E. Decoder robust
  (chọn tập con theo residual bị chặn) định vị được lỗi lớn (10) nhưng
  sai số khôi phục vẫn 4,7e−1, gấp ~100 lần mismatch, vì ngoại suy về
  query bị hỏng qua các nút gần trùng kém điều kiện; lỗi ≤ 1/10 thì nó
  ngừng định vị lỗi luôn. Định vị đúng không cứu được mismatch lớn —
  và ở đây mismatch nhỏ cũng không cứu được điều kiện ngoại suy.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 8 bảng
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact-rational lab for systematic coded inference as a generalized
Reed–Solomon code (inspired by ReSyst, arXiv:2612.37644; abstract only,
no reproduction of the author's system or numbers). K systematic
queries plus Berrut-coefficient parity queries: coefficients sum to 1,
so affine models are exact, and multiplying replies by the known
denominator yields evaluations of one degree-<K polynomial, decoded by
Berlekamp–Welch over Q with one error locator shared across outputs,
checked against a subset-enumeration oracle. Findings: the saving over
2(K+E)+S workers is exactly K; the K+2E+S threshold is sharp (full
census decodes exactly, one reply fewer is provably ambiguous); coding
mismatch is Theta(delta) in the parity offset, not Theta(delta^2); a
near-duplicate parity node is safe only when it replaces its twin
(amplification -> 1) and amplifies reply noise like 1/delta alongside
it; a shared locator breaks when different workers corrupt different
output coordinates; and exact decoding fails under any nonzero
mismatch, while a robust subset decoder that locates a large fault
still recovers with ~100x the mismatch due to extrapolation
conditioning.

## Giấy phép

MIT.
