# Phương pháp

## 1. Pipeline

Pipeline auto-labeling offline gồm các bước nối tiếp; mỗi bước nhận kết quả của bước trước qua file và được train hoặc cài đặt độc lập.

| Bước | Thành phần | Câu hỏi giải quyết | Cần train |
|---|---|---|---|
| Detection | CenterPoint (nuScenes), FSD (Waymo) | Frame này có vật nào, ở đâu? | ✓ |
| Tracking | ImmortalTracker | Box nào ở các frame là cùng một vật? | |
| **Track processing** (repo này) | Track linking, shared size, heading-flip voting, position smoothing | Track có bị đứt, box trong track có nhất quán không? | |
| Track extension (CTRL) | Kéo track về quá khứ và tương lai theo vận tốc | Trước và sau đoạn được detect, vật ở đâu? | |
| Refine (CTRL) | Mạng dùng point cloud của cả track | Sửa từng box và chấm lại score | ✓ |
| Empty-box removal (CTRL) | Bỏ box không có điểm LiDAR | | |

Tracker xử lý từng frame theo thứ tự thời gian (online), nên quyết định ở một frame không dùng được thông tin của các frame sau. Track processing chạy sau khi đã có toàn bộ track, nên mỗi box được xét cùng cả quá khứ và tương lai của track. Bước này đặt trước refine vì refine xử lý từng track riêng: một vật bị chia thành hai track vẫn là hai vật sau refine, và box có heading sai 180° ở đầu vào thường được refine giữ nguyên hướng (xem [`offline/notes/03_waymo_tai_lap_ctrl.md`](../offline/notes/03_waymo_tai_lap_ctrl.md)).

## 2. Chuẩn bị

**World frame.** Trên Waymo, box nằm trong vehicle frame của từng frame. Box được đổi sang world frame bằng pose 4×4 của frame đó:

```
p_world = R · p_vehicle + t,      yaw_world = yaw_vehicle + atan2(R[1,0], R[0,0])
```

Mọi phép tính vận tốc và smoothing làm trong world frame; kết quả được đổi ngược về vehicle frame trước khi ghi file. Box của nuScenes đã ở world frame.

**Real box.** Tracker giữ track khi mất detection bằng cách tự dự đoán box. Các box này không có quan sát thật nên không dùng để ước lượng. Một box của tracker là real box nếu:

- nuScenes: score của box không bị tracker hạ (box có detection);
- Waymo: tâm box cách một detection FSD cùng frame dưới 0,3 m. Không dùng threshold score vì detection FSD có score thấp vẫn có thể là vật thật.

Các thao tác shared size, heading-flip voting và position smoothing chỉ áp cho track có ít nhất 3 real box.

## 3. Track linking

Mục tiêu: nối track A (kết thúc) với track B (bắt đầu sau đó) khi hai track là cùng một vật.

**Vận tốc đầu và đuôi track.** Với các real box trong k giây đầu (hoặc cuối) của track, vận tốc là hệ số góc của linear regression giữa vị trí và thời gian, tính bằng least squares:

```
v = Σ (t_i − t̄)(x_i − x̄) / Σ (t_i − t̄)²
```

**Gating.** Cặp (A, B) chỉ được xét khi:

- B bắt đầu sau khi A kết thúc, khoảng trống Δt = t0(B) − t1(A) ≤ 3 s;
- tỉ lệ thể tích median của hai track trong khoảng 0,5–2;
- score trung bình của cả hai track ≥ 0,15.

**Cost.** Dự đoán hai chiều theo constant velocity: từ đuôi A về phía trước, và từ đầu B lùi lại. Cost là sai số nhỏ hơn:

```
cost(A, B) = min( ‖x1(A) + v1(A)·Δt − x0(B)‖ ,  ‖x0(B) − v0(B)·Δt − x1(A)‖ )
```

Cặp được chấp nhận khi cost ≤ d0 + d1·Δt (d0 = 1 m, d1 = 1 m/s), tức sai số cho phép tăng theo khoảng trống.

**Ghép cặp.** Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) trên ma trận cost, mỗi track nối với tối đa một track trước và một track sau. Các cặp được nối thành chuỗi và gộp về ID của track đầu chuỗi. Ở đoạn chồng thời gian, box dự đoán của track trước bị bỏ; nếu hai box cùng frame, giữ box có score cao hơn.

Trên nuScenes, pedestrian không được nối vì người đi theo nhóm dễ bị nối nhầm (link precision 15 đúng / 23 sai trên dev).

## 4. Shared size

Xe là vật cứng nên kích thước không đổi theo thời gian. Mọi box của track (kể cả box dự đoán) nhận median dài, rộng, cao của các real box. Median được chọn thay cho mean vì không bị kéo lệch bởi một vài box có kích thước sai.

## 5. Heading-flip voting

Lỗi phổ biến của detector là box quay ngược 180°: tâm và kích thước đúng nhưng đầu và đuôi xe bị đổi chỗ. Với mỗi real box n, xét các real box khác trong window ±1,5 s:

```
lật box n (yaw_n ← yaw_n + π)   nếu   tỉ lệ box m có cos(yaw_m − yaw_n) < 0   ≥ 0,7
```

Luật chỉ dựa vào đa số trong track, không dựa vào chiều chuyển động. Luật dựa vào chiều chuyển động (lấy hướng vận tốc làm hướng đầu xe) lật nhầm xe đang lùi và làm sai 798 box trên nuScenes dev; luật voting giảm còn 270 box (phân tích: [`offline/notes/02_sua_luat_lat_huong.md`](../offline/notes/02_sua_luat_lat_huong.md)).

## 6. Position smoothing

Vị trí box rung quanh quỹ đạo thật do nhiễu detection. Với mỗi real box tại thời điểm t_n, lấy các real box trong window ±1 s và fit đường thẳng theo thời gian bằng weighted least squares (locally weighted linear regression):

```
min_{a,b}  Σ_i w_i · ‖x_i − (a·(t_i − t_n) + b)‖²
w_i = exp(−(t_i − t_n)² / (2σ²)) · score_i,      σ = 1 s
```

Vị trí mới của box là b, tức giá trị của đường thẳng tại t_n. Trọng số ưu tiên box gần thời điểm đang xét và box có score cao. Độ cao z lấy median trong window. Đường thẳng (bậc 1) đủ mô tả chuyển động của xe trong khoảng 2 s; bậc 2 cho sai số tâm lớn hơn trên nuScenes dev (0,299 m so với 0,289 m).

## 7. Tham số

Tham số được chọn trên 75 scene dev của nuScenes và dùng nguyên cho Waymo; các tham số tính theo số box được đổi sang giây (nuScenes 2 Hz, Waymo 10 Hz).

| Tham số | nuScenes | Waymo | Ý nghĩa |
|---|---|---|---|
| `k` / `k_sec` | 3 box | 1,0 s | Đoạn đầu/đuôi track để ước lượng vận tốc |
| `gap` | 3 s | 3 s | Khoảng trống tối đa giữa hai track được nối |
| `d0`, `d1` | 1 m, 1 m/s | 1 m, 1 m/s | Sai số dự đoán cho phép |
| `min_link_score` | 0,15 | 0,15 | Score tối thiểu của track được nối |
| `flip` window, `flip_vote` | ±3 box, 0,7 | ±1,5 s, 0,7 | Window và threshold của heading-flip voting |
| `sw`, `sdeg`, `ssig` | ±2 box, 1, 1 s | ±1 s, 1, 1 s | Window, bậc và σ của position smoothing |
| `real_dist` | — | 0,3 m | Khoảng cách để xác định real box trên Waymo |

## 8. Code

| Thành phần | nuScenes (`offline/scripts/pipeline.py`) | Waymo (`waymo/ours_waymo.py`) |
|---|---|---|
| Vận tốc | `velocity()` | `velocity()` |
| Track linking | `reassociate()` | `reassociate()` |
| Shared size, heading-flip voting, position smoothing | `smooth()` (`--flip_mode vote`) | `smooth()` |
| World frame và real box | Box đã ở world frame | Đầu script |

Chi phí tính toán gần tuyến tính theo số box. Trên 8 segment Waymo (98.543 box, 2.894 track), toàn bộ bước chạy khoảng 13–15 s trên một nhân CPU (Ryzen 5 5600H); position smoothing chiếm khoảng một nửa thời gian.

## 9. Quan hệ với các phương pháp khác

- **ImmortalTracker, SimpleTrack:** online tracker; cải tiến nằm trong bước association và quản lý vòng đời track. Track processing chạy sau tracker và không thay đổi tracker.
- **CTRL:** dùng ImmortalTracker, track extension và refine bằng mạng học trên point cloud. Track processing chèn vào giữa tracker và track extension; các bước còn lại giữ nguyên.
- **DetZero:** refine theo track bằng các module học riêng cho kích thước (geometry), vị trí (position) và score (confidence). Shared size và position smoothing có mục tiêu tương tự nhưng dùng luật thay cho mạng học, nên không cần dữ liệu train và không phụ thuộc detector.

## 10. Hạn chế

- Giả định chuyển động gần thẳng trong ±1 s; với xe rẽ gắt hoặc phanh mạnh, position smoothing có thể kéo box lệch khỏi quỹ đạo thật.
- Heading-flip voting theo đa số: nếu detector sai hướng liên tục trên một đoạn dài (thường ở vật xa, ít điểm LiDAR), voting giữ hướng sai.
- Shared size giả định vật cứng; chưa xử lý riêng xe có rơ-moóc.
- Track linking chưa áp cho pedestrian.
