# Kết quả

## 1. Thiết lập

**nuScenes.** Detection CenterPoint (bản công bố của tác giả: `cp_val_noflip.json`, không flip TTA; `cp_val_flip.json`, có flip TTA). Tracker ImmortalTracker, repo gốc không sửa, config `configs/nu_configs/immortal.yaml`. Evaluation bằng nuscenes-devkit 1.1.11. 150 scene val được chia xen kẽ theo tên thành 75 scene **dev** (chọn tham số, ablation) và 75 scene **test** (chỉ dùng cho kết quả cuối).

**Waymo Open Dataset.** Tập validation, lớp vehicle. Detection FSD, tracker ImmortalTracker-for-CTRL, refine bằng checkpoint `ctrl_veh_epoch_24.pth` của tác giả CTRL. Evaluation bằng `waymo-open-dataset` 1.6.7: AP/APH (IoU 3D ≥ 0,7) như paper CTRL, và MOTA bằng op tracking chính thức. Track processing được chạy trên 8 segment đầu tiên theo thứ tự tên (`waymo/subset8.txt`, 1.571 frame, 44.497 box GT có điểm LiDAR).

Định nghĩa metric: [`docs/tracking_metrics.md`](docs/tracking_metrics.md).

**Ký hiệu cấu hình.**

| Ký hiệu | Cấu hình |
|---|---|
| B0 | ImmortalTracker gốc |
| B1 | B0 + linear interpolation khoảng trống trong track |
| B2 | B0 + track extension hai chiều kiểu CTRL, không refine |
| R1 | B0 + track linking (mọi class) |
| R1b | B0 + track linking (bỏ pedestrian, score track ≥ 0,15) |
| R2 | R1 + track extension có điều kiện |
| R3 | R1 + shared size, heading flip fix, position smoothing |
| Ours | R1b + R3, luật heading flip theo chiều chuyển động |
| Ours_v2 | Ours với heading-flip voting (`--flip_mode vote`); cấu hình dùng trên Waymo |
| CTRLext | B0 + track extension hai chiều kiểu CTRL |

## 2. Tái lập

### 2.1 ImmortalTracker trên nuScenes val (150 scene)

| Metric | Paper (Table 5) | Không flip (**B0**) | Có flip |
|---|---|---|---|
| AMOTA (%) | 70,2 | **70,5** | 70,5 |
| MOTA (%) | 60,1 | **60,0** | 60,4 |
| IDS | 385 | **383** | 277 |

Bản không flip khớp paper và được chọn làm mốc B0.

| | AMOTP (m) | Recall | MOTAR | TP | FP | FN | FRAG |
|---|---|---|---|---|---|---|---|
| Không flip (B0) | 0,525 | 0,745 | 0,804 | 82.381 | 15.065 | 19.133 | 425 |
| Có flip | 0,510 | 0,728 | 0,825 | 81.219 | 12.934 | 20.401 | 355 |

AMOTA theo class:

| | bus | car | pedestrian | motorcycle | truck | bicycle | trailer |
|---|---|---|---|---|---|---|---|
| Không flip (B0) | 0,875 | 0,830 | 0,795 | 0,684 | 0,690 | 0,564 | 0,497 |
| Có flip | 0,871 | 0,840 | 0,802 | 0,703 | 0,694 | 0,522 | 0,504 |

### 2.2 CTRL trên Waymo validation

Kết quả công bố của tác giả, 202 segment:

| Kết quả | L1 AP / APH | L2 AP / APH | Paper |
|---|---|---|---|
| FSD | 82,79 / 82,31 | 75,13 / 74,69 | Table 4: 74,9 / 74,4 |
| CTRL, Track TTA | 88,47 / 87,48 | 82,28 / 81,31 | Table 1: 82,3 / 81,3 |

Chạy lại toàn bộ pipeline CTRL bằng checkpoint của tác giả trên 8 segment:

| Giai đoạn | Số box | L1 AP / APH | L2 AP / APH |
|---|---|---|---|
| FSD (file của tác giả) | 58.232 | 83,57 / 83,06 | 76,91 / 76,42 |
| ImmortalTracker-for-CTRL | 98.543 | 82,92 / 82,41 | 76,37 / 75,88 |
| + track extension | 123.943 | 82,96 / 82,45 | 76,42 / 75,93 |
| + refine, không TTA | 123.825 | 87,36 / 86,66 | 82,63 / 81,92 |
| + empty-box removal | 93.351 | 88,04 / 87,33 | 83,25 / 82,53 |
| + refine, Track TTA | 123.825 | 88,35 / 87,25 | 83,71 / 82,65 |
| + empty-box removal | 93.443 | **89,01 / 87,94** | **84,33 / 83,29** |
| Kết quả công bố của tác giả, cùng 8 segment | 93.589 | 89,15 / 88,06 | 84,51 / 83,46 |

Bản chạy lại thấp hơn kết quả công bố 0,17 APH L2. So từng box với kết quả công bố: 98% box ghép được, IoU 3D median 0,965, lệch tâm median 2,5 cm, 98,7% box thuộc đúng track tương ứng. Chi tiết: [`offline/notes/03_waymo_tai_lap_ctrl.md`](offline/notes/03_waymo_tai_lap_ctrl.md).

## 3. Kết quả chính

### 3.1 Waymo (vehicle, 8 segment)

Hai cấu hình dùng cùng detection, tracker, track extension, checkpoint refine và empty-box removal; cấu hình thứ hai thêm track processing (Ours_v2) sau tracker. Tham số giữ nguyên từ nuScenes. Không dùng TTA.

| Giai đoạn (L2 AP / APH) | CTRL | CTRL + track processing | Δ APH |
|---|---|---|---|
| Sau tracker | 76,37 / 75,88 | 77,30 / 76,82 | +0,94 |
| Sau track extension | 76,42 / 75,93 | 77,36 / 76,88 | +0,95 |
| Sau refine | 82,63 / 81,92 | 83,38 / 82,74 | +0,82 |
| Sau empty-box removal | 83,25 / 82,53 | **84,06 / 83,42** | **+0,89** |

L1 sau empty-box removal: CTRL 88,04 / 87,33, CTRL + track processing 88,80 / 88,14. Để đối chiếu, CTRL với Track TTA đạt 83,29 APH L2 khi chạy lại và 83,46 theo kết quả công bố.

Metric tracking của Waymo (LEVEL_2):

| Cấu hình | MOTA ↑ | MOTP ↓ | Miss | ID switch | False positive |
|---|---|---|---|---|---|
| CTRL, sau tracker | 65,71 | 0,1555 | 11.110 | 20 | 4.126 |
| CTRL + track processing, sau tracker | 66,56 | 0,1518 | 10.924 | 16 | 3.940 |
| CTRL, sau empty-box removal | 74,76 | 0,1396 | 7.765 | 13 | 3.454 |
| CTRL + track processing, sau empty-box removal | **75,92** | 0,1405 | 7.406 | 13 | 3.295 |
| CTRL, Track TTA (chạy lại) | 76,73 | 0,1399 | 7.181 | 13 | 3.162 |

- Track linking chỉ nối 3 cặp trên 8 segment; phần tăng điểm chủ yếu đến từ shared size, heading-flip voting (1.719 box được lật) và position smoothing (1.474 track).
- So từng box GT sau refine: 874 box CTRL sai được sửa đúng, 363 box CTRL đúng bị làm sai. Nhóm được sửa nhiều nhất là box refine cho kết quả sai dù track đầu vào sạch (405) và box đầu vào ngược hướng (228); nhiều box được sửa có IoU sát threshold 0,7.
- ID switch chỉ 13–20 trên 44.497 box GT ở mọi cấu hình; chênh lệch MOTA đến từ miss và false positive.

### 3.2 nuScenes (75 scene test)

| Cấu hình | AMOTA | AMOTP (m) | MOTA | Recall | IDS | FRAG | FP | FN | Heading error > 90° | 1 − IoU kích thước |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0,685 | 0,546 | 0,590 | 0,744 | 214 | 246 | 8.843 | 8.815 | 7,44% | 0,204 |
| B0 + refine, chỉ đổi score | 0,690 | 0,553 | 0,604 | 0,750 | 167 | 251 | 7.852 | 9.485 | 8,19% | 0,204 |
| B0 + refine | 0,691 | 0,553 | 0,604 | 0,750 | 167 | 250 | 7.851 | 9.485 | 8,19% | 0,204 |
| **Ours** | **0,691** | **0,515** | 0,596 | 0,747 | 183 | **168** | 8.598 | 8.916 | **6,44%** | **0,193** |
| Ours + refine | 0,691 | 0,536 | 0,604 | 0,738 | 147 | 170 | 7.393 | 9.856 | 6,46% | 0,191 |
| CTRLext | 0,651 | 0,531 | 0,538 | 0,687 | 199 | 209 | 8.711 | 10.324 | 7,45% | 0,204 |
| CTRLext + refine | 0,679 | 0,542 | 0,590 | 0,718 | 159 | 225 | 7.836 | 10.261 | 7,80% | 0,201 |

Refine là bản rút gọn train trên 75 scene dev, seed 0 ([`docs/refine.md`](docs/refine.md)). Heading error và kích thước được đo bằng `offline/scripts/check_yaw_size.py` trên box score ≥ 0,3 ghép với GT trong 2 m; nuScenes evaluator không chấm hai đại lượng này.

AMOTA theo class:

| | car | pedestrian | truck | bus | trailer | motorcycle | bicycle |
|---|---|---|---|---|---|---|---|
| B0 | 0,827 | 0,759 | 0,677 | 0,873 | 0,495 | 0,670 | 0,492 |
| B0 + refine | 0,827 | 0,763 | 0,674 | 0,877 | 0,486 | 0,692 | 0,514 |
| Ours | 0,830 | 0,757 | 0,683 | 0,878 | 0,508 | 0,687 | 0,493 |
| Ours + refine | 0,821 | 0,760 | 0,678 | 0,881 | 0,482 | 0,712 | 0,506 |
| CTRLext | 0,815 | 0,742 | 0,672 | 0,864 | 0,490 | 0,578 | 0,397 |
| CTRLext + refine | 0,814 | 0,751 | 0,670 | 0,869 | 0,479 | 0,680 | 0,488 |

Heading error > 90° theo class với luật heading-flip voting:

| | car | truck | trailer | bus | motorcycle | bicycle | pedestrian | Tổng |
|---|---|---|---|---|---|---|---|---|
| Ours | 4,66% | 4,11% | 22,0% | 0,90% | 3,44% | 14,1% | 9,88% | 6,44% |
| Ours_v2 | **4,06%** | **2,81%** | **18,9%** | 1,13% | 4,40% | 14,2% | 9,83% | **≈5,9%** |

- Ours đạt cùng AMOTA với B0 + refine mà không cần train, đồng thời box chính xác hơn: AMOTP giảm 0,031 m, heading error 7,44% → 6,44%, sai số kích thước 0,204 → 0,193; FRAG giảm 32%, IDS giảm 14%.
- Chênh AMOTA +0,006 là nhỏ so với dao động giữa các scene và chưa được kiểm định thống kê.
- Refine rút gọn tăng AMOTA chủ yếu nhờ chấm lại score (chỉ đổi score đã đạt 0,690); phần chỉnh box không cải thiện AMOTP và heading error.
- Track extension hai chiều làm giảm 0,034 AMOTA: box extension nằm ngoài hai đầu đời vật, nơi nuScenes không có GT, nên bị tính là false positive có score cao. Refine bù lại 0,028 nhưng vẫn thấp hơn B0.
- Với recall của CenterPoint, AMOTA tối đa đạt được khoảng 0,86, nên các bước sau tracker chỉ thay đổi được một phần nhỏ.

## 4. Ablation trên nuScenes (75 scene dev)

### 4.1 nuScenes metric

| Cấu hình | AMOTA | AMOTP | MOTA | Recall | IDS | FRAG | FP | FN | TID | LGD |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0,730 | 0,520 | 0,637 | 0,770 | 211 | 197 | 6.842 | 9.346 | 0,318 | 0,465 |
| B1 | 0,730 | 0,512 | 0,634 | 0,762 | 188 | 188 | 6.802 | 9.450 | 0,333 | 0,487 |
| B2 | 0,630 | 0,483 | 0,520 | 0,667 | 127 | 160 | 7.357 | 13.173 | 0,281 | 0,453 |

- B1 không đổi AMOTA vì evaluator đã tự linear interpolation khoảng trống trong track.
- B2 giảm 0,100 AMOTA: khi không có refine, phần lớn box extension là false positive. Ở một số frame B2 vượt giới hạn 500 box mỗi sample; 305 box score thấp nhất bị bỏ theo quy định của nuScenes.

### 4.2 Metric không phụ thuộc threshold

Đo trên toàn bộ track, không lọc score và không interpolation (`offline/scripts/measure_tracking.py`). GT dev: 3.224 vật, 47.815 box.

| Cấu hình | Recall | FN đầu | FN giữa | FN cuối | ID switch | Box trùng | Box xa mọi vật | Sai số tâm (m) |
|---|---|---|---|---|---|---|---|---|
| B0 | 0,953 | 753 | 784 | 362 | 786 | 8.690 | 198.630 | 0,306 |
| B1 | 0,962 | 677 | 461 | 321 | 674 | 11.128 | 295.043 | 0,314 |
| B2 | 0,963 | 473 | 663 | 270 | 742 | 14.996 | 482.732 | 0,316 |
| R1 | 0,953 | 755 | 784 | 362 | 741 | 8.672 | 198.405 | 0,306 |
| R2 | 0,956 | 630 | 765 | 352 | 741 | 8.685 | 199.730 | 0,308 |
| R3 | 0,955 | 775 | 706 | 329 | 709 | 8.719 | 198.333 | **0,289** |

### 4.3 Track linking

786 ID switch của B0 (không lọc threshold, `offline/scripts/diag_switch.py`) gồm 106 lần do track đứt rồi xuất hiện lại với ID mới, 616 lần do track của vật bị che nhận nhầm box của vật bên cạnh trong bán kính 2 m, và 64 lần khác. Track linking xử lý loại thứ nhất: R1 giảm từ 106 xuống 54. Loại thứ hai phần lớn không được tính vào IDS chính thức vì evaluator tự interpolation.

Link precision, đối chiếu GT (`offline/scripts/link_precision.py`):

| Cấu hình | Số lần nối | Có track nhiễu | Nối đúng | Nối sai | Precision |
|---|---|---|---|---|---|
| R1 (mọi class) | 5.422 | 5.353 | 38 | 31 | 55% |
| R1b (bỏ pedestrian, score ≥ 0,15) | 992 | 965 | 20 | 7 | 74% |

Pedestrian chiếm 15 lần nối đúng và 23 lần nối sai, do người đi theo nhóm dễ bị nối sang người bên cạnh. Trường hợp một vật bị chia thành hai track hiếm trên nuScenes, nên tác động của track linking lên metric nhỏ.

Heading gate (`--max_dyaw`) và velocity gate (`--max_dv`) cho track linking loại bỏ cặp đúng nhiều hơn cặp sai trên khoảng 25 cặp kiểm tra được với GT, nên không được dùng.

### 4.4 Track extension khi không có refine

Track extension cho mọi track có ≥ 2 real box, tối đa 2 s mỗi phía (104.554 box), đối chiếu GT (`offline/scripts/analyze_ext.py`): khoảng 1% box extension trùng vật thật; với track có score trung bình 0,7 là 13%. nuScenes loại khỏi GT các vật không có điểm LiDAR, và detector thường mất dấu đầu, cuối track đúng lúc vật không còn điểm LiDAR, nên box extension ở đó bị tính là false positive. Số điểm LiDAR trong box extension không phân biệt được box đúng và box sai (kiểm tra trên scene-0103, scene-0916, `offline/scripts/lidar_check_mini.py`). Track extension vì vậy không được dùng khi không có refine.

### 4.5 Shared size, heading flip và position smoothing

| Cấu hình | Sai số tâm (m) | Heading error > 90° | 1 − IoU kích thước |
|---|---|---|---|
| R1 | 0,306 | 7,7% | 0,204 |
| R3 | 0,289 | 6,5% | 0,195 |

Chọn tham số position smoothing trên dev: window ±2 box, bậc 1 cho sai số tâm 0,289 m; ±3 box, bậc 2 cho 0,299 m; ±3 box, bậc 1, σ 1,5 s cho 0,297 m.

So sánh hai luật heading flip trên cùng box trước và sau smoothing (`offline/scripts/diag_smooth.py`):

| | Heading flip trước | Luật theo chiều chuyển động | Heading-flip voting | Sửa đúng / làm sai (chiều chuyển động) | Sửa đúng / làm sai (voting) |
|---|---|---|---|---|---|
| Xe chạy tiến (44.700 box) | 8,67% | 7,08% | **6,78%** | 1.509 / 798 | 1.114 / **270** |
| Xe đang lùi (283 box) | 25,8% | 27,6% | **22,6%** | 18 / 23 | 14 / **5** |

Smoothing không làm xấu các trường hợp khó: xe rẽ gắt (> 20°/s) sai số tâm 0,454 → 0,357 m; sai số kích thước trailer 0,229 → 0,218, bus 0,187 → 0,174. Phân tích: [`offline/notes/02_sua_luat_lat_huong.md`](offline/notes/02_sua_luat_lat_huong.md).

## 5. Hạn chế

- Kết quả Waymo mới có trên 8/202 segment và lớp vehicle; chưa kiểm định thống kê.
- Chưa có ablation tách đóng góp của từng thao tác trên Waymo.
- Trên nuScenes, AMOTA được báo cáo cho Ours; Ours_v2 chỉ khác ở luật heading flip, là đại lượng nuScenes evaluator không chấm.
- Chưa so sánh với Track TTA khi áp cùng track processing.
