# omnizpd-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **khi nén token audio-hình ảnh xuống một ngân sách
giữ lại nhỏ, bộ chọn (selector) điều kiện theo truy vấn/ngân sách,
thưởng cuối thưa (sparse final-answer reward) và tự chưng cất
(self-distillation) đóng góp gì — và từng cơ chế gãy ở đâu?**

Lấy cảm hứng từ abstract của *OmniZPD: Token Compression via Policy
Optimization and Self-Distillation for Omni-Modal Reasoning* (Naiming
Liu, Zhiheng Wu, Weixiang Xu, Tong Wang, Bowen Liu, Pengpeng Shao, Ying
Ma, arXiv:2612.36580, nộp 22/12/2026). Lab này chỉ đọc abstract,
**không tái lập** thí nghiệm của tác giả (khẳng định của tác giả: một
selector duy nhất điều kiện theo tỉ lệ nén, backbone đóng băng, thưởng
bị chặn gồm độ đúng + phản hồi tự chưng cất giữ nhất quán suy luận giữa
đầu vào đầy đủ và đã nén; đạt tăng tốc prefill 2,79× và giữ 91,8% độ
chính xác với 20% token audio-hình ảnh). Mọi số dưới đây là của mô hình
tự hình thức hoá trong repo này.

## Mô hình

- Mỗi token mang một tập **bằng chứng** (evidence) có trọng số; giá trị
  giữ lại của một tập token là tổng trọng số bằng chứng được phủ
  (bản sao trùng không cộng thêm; tuỳ chọn cộng giảm dần cho lần phủ
  thứ hai). Kho chuẩn: 12 token, 8 bằng chứng trọng số 8..1, bằng
  chứng nặng nhất có ba token gần trùng.
- Chính sách chọn `k` token: tối ưu census mọi tập con, greedy biên
  (marginal coverage), top-k theo giá trị cá nhân, top-k mù truy vấn
  (một xếp hạng cố định), ngẫu nhiên đều (kỳ vọng siêu bội exact).
- **Truy vấn** đổi trọng số bằng chứng; **chuỗi suy luận** `L` bước cần
  `L` token bằng chứng phân biệt: thưởng cuối = 1 chỉ khi giữ đủ cả
  chuỗi, thưởng chưng cất = tỉ lệ bước còn bằng chứng. Tín hiệu học đo
  bằng advantage từng token `E[R|giữ] − E[R|bỏ]` trên census tập con
  đều. Thêm: thưởng bị chặn `min(cap, final + beta·distill)`, mô hình
  chi phí prefill, nhiễu điểm selector (census 3^9), bổ trợ xuyên
  modality (bonus cặp audio+hình ảnh), chi phí token dị thể (knapsack),
  selector ngưỡng trôi theo truy vấn, census mọi gán token→bằng chứng
  (4^8 = 65.536).

## Phát hiện chính (benchmark 10 bảng, ~8 giây)

- **Top-k theo điểm cá nhân bị bẫy trùng lặp, greedy biên thì không**:
  kho chuẩn `k=3` (giữ 25% token): tối ưu = greedy = 33/36 (91,7% giá
  trị), top-k cá nhân kẹt 26,0 ở mọi `k=3..5` vì đốt chỗ vào ba bản sao
  của bằng chứng nặng nhất; ngẫu nhiên 17,06. Census 65.536 gán
  token→bằng chứng (8 token, 4 bằng chứng): greedy = tối ưu ở **100%**
  gán (mỗi token một bằng chứng thì greedy chọn đúng các bằng chứng
  phân biệt nặng nhất), còn top-k cá nhân thua tối ưu ở 71,7% (`k=2`)
  tới 96,3% (`k=4`) số gán, tỉ lệ tệ nhất 0,40 — xếp hạng token độc lập
  là sai lầm cấu trúc khi có trùng lặp, không phải sai số ước lượng.
- **Điều kiện truy vấn đáng giá hơn điều kiện ngân sách**: 4 truy vấn
  mỗi truy vấn làm một cặp bằng chứng khác nhau thành then chốt,
  `k=2`: tối ưu/greedy theo truy vấn 20,50, top-k theo truy vấn 19,00,
  top-k mù truy vấn 12,50 (61% tối ưu), ngẫu nhiên 7,45. Một xếp hạng
  cố định không thể phục vụ các truy vấn cần bằng chứng khác nhau dù
  ngân sách đúng tuyệt đối.
- **Thưởng cuối thưa gần như không có tín hiệu ở ngân sách nén mạnh;
  chưng cất thì có, và không loãng theo ngân sách**: `n=20`, chuỗi
  `L=4`, giữ `k=4`: thưởng cuối khác 0 ở đúng 1/4.845 tập con
  (0,0002), advantage token cần thiết 0,0010; thưởng chưng cất khác 0
  ở 62,4% tập con, advantage 0,2105 — gấp ~200 lần. Advantage chưng
  cất có dạng đóng `(n−L)/(L(n−1))`, **độc lập với `k`** (kiểm chứng
  exact `k=2..12`); advantage thưởng cuối sụp theo `C(n−L,k−L)/C(n,k)`.
  Khi `k < L` thưởng cuối hằng 0 — advantage đúng 0 cho mọi token,
  policy optimization trên thưởng cuối không học được gì, trong khi
  chưng cất vẫn phân biệt token cần/thừa. Đây là dạng exact của lập
  luận "sparse final-answer rewards fail to supervise intermediate
  thinking" trong abstract.
- **Thưởng bị chặn bão hoà khi trọng số chưng cất quá lớn**: `n=16,
  L=4, k=5`, `cap=1`: `beta ≤ 1` chỉ 0,27% tập con chạm cap (đúng các
  tập hoàn hảo); `beta=2` thì 36,5% tập con chạm cap và không phân
  biệt được với nhau nữa (mọi tập giữ ≥2/4 bước đều bão hoà; ngưỡng
  `beta ≥ cap·L/(L−1) = 4/3`). Bound bảo vệ khỏi thưởng bùng nổ nhưng
  beta quá tay xoá chính tín hiệu dày mà chưng cất tạo ra.
- **Tăng tốc prefill bị chặn bởi phần chi phí không nén được**: mô
  hình `cost(r) = f + (1−f)((1−q)r + q r²)`, `q=1/2`: giữ `r=20%`
  token cho 8,33× nếu `f=0`, 4,81× nếu `f=0,1`, 3,38× nếu `f=0,2`,
  2,60× nếu `f=0,3`; trần tuyệt đối `1/f` dù nén về 0. Con số 2,79× ở
  `r=20%` của tác giả tương ứng `f ≈ 0,27` trong mô hình này — tức
  khoảng một phần tư chi phí prefill nằm ngoài token audio-hình ảnh
  (token văn bản, selector, embedding), và nén sâu hơn 20% mua rất ít
  tốc độ thêm (r=5% chỉ 3,14× ở f=0,3).
- **Bổ trợ xuyên modality phá vỡ bảo đảm greedy**: hai token yếu
  (giá trị 2+2) chỉ có ích cùng nhau với bonus `B`: `B ≤ 6` cặp bổ trợ
  không đáng chọn; `B=8` tối ưu `k=2` là 12 nhưng greedy/top-k đều
  chọn hai token mạnh đơn lẻ được 10; `B=16` tối ưu 20 so 10 — tỉ lệ
  greedy/tối ưu → 0 khi `B` lớn. Coverage thuần là submodular (greedy
  ≥ (1−1/e)·tối ưu, census kiểm chứng) nhưng bằng chứng cần cả audio
  lẫn hình ảnh là supermodular: selector chỉ nhìn biên từng token sẽ
  bỏ đúng cặp then chốt.
- **Ngân sách đếm token ≠ ngân sách chi phí**: token hình ảnh đắt gấp
  3 token audio: knapsack tối ưu theo chi phí 29/33 ở ngân sách 6/8,
  greedy theo mật độ 26/31; top-k đếm `k=2` đạt giá trị 26 nhưng tốn
  chi phí 6 — cùng chi phí đó knapsack đạt 29. Báo cáo "giữ 20% token"
  che giấu chi phí thật khi hai modality có giá khác nhau.
- **Selector ngưỡng không giữ được ngân sách**: điểm cá nhân kho chuẩn
  có hoà 8,8 đúng tại biên `k=3` — không ngưỡng nào giữ đúng 3 token;
  dưới dịch điểm theo truy vấn ±2/±4, số token giữ dao động 1..9 và
  `P(giữ ≠ 3) = 1`. Điều kiện theo tỉ lệ (top-k theo ngân sách yêu cầu)
  giữ đúng ngân sách theo cấu trúc; ngưỡng học ở một tỉ lệ thì không.
- **Nhiễu điểm selector**: census 3^9 nhiễu {−d,0,+d}: `d=1` mất mát
  đúng 0 (khoảng cách điểm hấp thụ), `d=2` kỳ vọng 25,57 so 26,00
  không nhiễu, `d=4` còn 23,18, `d=8` còn 21,94 (tối ưu 30) — nhưng
  ngay cả selector hoàn hảo không nhiễu theo điểm cá nhân cũng chỉ đạt
  26/30: trần của xếp hạng độc lập thấp hơn thiệt hại do nhiễu vừa.

## Chạy

```bash
python3 benchmarks/run.py          # 10 bảng exact, ~8 giây
python3 -m unittest discover -s tests -v   # 24 test
```

Thư viện chuẩn thuần, Python 3.10+.

## English summary

Exact `Fraction` model of query/budget-conditioned audio-visual token
compression, inspired by the OmniZPD abstract (arXiv:2612.36580); the
paper's experiments are not reproduced. Tokens cover weighted evidence
with cross-modal duplication; selectors (optimal census, marginal
greedy, per-token top-k, query-blind top-k, random) are compared across
budgets and query distributions. Findings: per-token top-k is
structurally trapped by duplicates (below optimal in 96.3% of all
65,536 token→evidence assignments at k=4, worst ratio 0.40) while
marginal greedy is optimal in 100% of that census; query conditioning
is worth more than budget conditioning (blind ranking reaches 61% of
optimal); the sparse final-answer reward is nonzero on 1/4,845 subsets
at strong compression with ~200× smaller per-token advantage than the
dense distillation reward, whose advantage `(n−L)/(L(n−1))` is exactly
budget-independent, and final-reward advantage is identically zero when
the budget is smaller than the reasoning chain; bounded rewards
saturate (36.5% of subsets indistinguishable) once the distillation
weight passes `cap·L/(L−1)`; prefill speedup is capped by the
unprunable cost share (2.79× at 20% retention implies ≈27% fixed cost
in this model); cross-modal complementarity breaks the greedy
submodular guarantee without bound; count budgets hide heterogeneous
modality costs; threshold selectors cannot hold a budget under score
shift (P(off-budget)=1 in the census), ratio-conditioned top-k can.

## Giấy phép

MIT — xem `LICENSE`.
