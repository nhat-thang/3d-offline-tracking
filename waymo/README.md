# Waymo: tái lập CTRL và track processing

Thư mục này chứa các script tái lập pipeline CTRL trên Waymo Open Dataset (validation, vehicle), chạy track processing trên cùng đầu vào, evaluation và visualization. Kết quả: [`RESULTS.md`](../RESULTS.md), mục 2.2 và 3.1; phân tích chi tiết: [`offline/notes/03_waymo_tai_lap_ctrl.md`](../offline/notes/03_waymo_tai_lap_ctrl.md); định nghĩa metric: [`docs/tracking_metrics.md`](../docs/tracking_metrics.md), mục 8.

Dữ liệu Waymo Open Dataset được dùng theo license phi thương mại. Dữ liệu, file kết quả, ảnh và video nằm trong `data/` và `offline/results/`, không có trong repo. Các bước chạy trong Docker qua các file `tools/waymo_*.bat`, từ thư mục gốc của repo.

## Môi trường

| Image | Dockerfile | Dùng cho |
|---|---|---|
| `waymo_eval` | `Dockerfile.eval` | Đọc/ghi file `.bin`, chấm AP/APH, tải dữ liệu (gsutil, gdown) |
| `ctrl_env` | `Dockerfile.ctrl` | Code CTRL (tusen-ai/SST) và ImmortalTracker-for-CTRL: torch 1.8.1 + CUDA 11.1, mmcv-full 1.3.9, mmdet 2.14, spconv, torch-scatter, TorchEx |
| `ctrl_env2` | `Dockerfile.ctrl2` | `ctrl_env` + file proto Waymo, nvitop, matplotlib 3.3.4 |

## Thứ tự chạy

| Bước | File | Việc |
|---|---|---|
| 0 | `tools/waymo_0_tao_moi_truong.bat` | Dựng image `waymo_eval` |
| 1 | `tools/waymo_1_tai_ctrl.bat` → `tai_ctrl.sh` | Tải kết quả FSD, kết quả CTRL, checkpoint, `poses.pkl` của tác giả |
| 2 | `tools/waymo_2_dang_nhap_gcloud.bat` | Đăng nhập Google Cloud để tải Waymo (cần đăng ký Waymo Open Dataset trước) |
| 3 | `tools/waymo_3_tai_gt.bat` → `tai_gt.sh` | Tải GT `lidar_box` của 202 chuỗi validation |
| 4 | `tools/waymo_4_cham_ctrl.bat` → `eval_det.py` | Bước A: chấm kết quả của tác giả trên 202 chuỗi |
| 5 | `tools/waymo_5_tai_lidar.bat` → `tai_lidar_subset.sh` | Tải LiDAR các chuỗi trong `subset8.txt` |
| 6 | `tools/waymo_6_chuyen_diem.bat` → `v2_to_kitti_points.py` | Chuyển điểm LiDAR sang định dạng của mmdet3d |
| 7 | `tools/waymo_7_tao_moi_truong_ctrl.bat` | Dựng image `ctrl_env` |
| 8 | `tools/waymo_8_chuan_bi_tracker.bat` → `prep_immortal.py` | Chuẩn bị timestamp, pose, detection cho ImmortalTracker |
| 9 | `tools/waymo_9_bo_sung_moi_truong.bat` | Dựng image `ctrl_env2` |
| 10 | `tools/waymo_10_chay_ctrl.bat` → `run_ctrl.sh` | Bước B: tracker → track extension → point cropping → refine không TTA → refine Track TTA → empty-box removal (GPU) |
| 10b | `tools/waymo_10b_tta_xoa_rong.bat` | Chỉ chạy refine Track TTA và empty-box removal |
| 11 | `tools/waymo_11_cham_subset.bat` → `eval_subset.sh` | Chấm mọi kết quả trên các chuỗi trong `subset8.txt` |
| 12 | `tools/waymo_12_so_box.bat` → `compare_boxes.py` | So từng box của bản chạy lại với kết quả chính thức |
| 13 | `tools/waymo_13_ban_cai_tien.bat` → `run_ours_refine.sh`, `eval_ours.sh` | Bước C: đưa kết quả track processing qua track extension, point cropping, refine CTRL, empty-box removal; evaluation cả hai cấu hình ở từng giai đoạn |
| 14 | `tools/waymo_14_cham_tracking.bat` → `eval_track.sh`, `eval_track.py` | Metric tracking của Waymo (MOTA, MOTP, miss, ID switch, false positive) cho CTRL và CTRL + track processing |
| 15 | `tools/waymo_15_tai_camera.bat` → `tai_camera_cases.sh` | Tải ảnh camera và camera calibration cho các segment dùng trong video |

## Track processing

`ours.bin` dùng ở bước 13 được tạo bằng `ours_waymo.py` (cần numpy, scipy, pandas và file proto Waymo). Box của tracker và FSD được xuất sang `.npz` trước:

```
python waymo/export_boxes_npz.py --contexts waymo/subset8.txt --gt_dir data/waymo/v2/validation/lidar_box \
    --src fsd=data/waymo/ctrl_release/fsd_base_vehicle_val.bin \
    --src ctrl_tracker=data/waymo/ctrl_work/mot_results/waymo/validation/immortal_fsd/bin/pred_merged.bin \
    --src ctrl_extend=data/waymo/ctrl_work/mot_results/waymo/validation/immortal_fsd/bin/pred_merged_extend.bin \
    --src ctrl_refine=data/waymo/ctrl_work/ctrl_noTTA_wo_empty_right.bin \
    --out offline/results/waymo/subset8/npz
python waymo/ours_waymo.py --npz offline/results/waymo/subset8/npz --poses data/waymo/kitti_format/poses.pkl \
    --out data/waymo/ctrl_work/ours/ours.bin --name ours
```

## Phân tích lỗi và visualization

Các script dưới đây chỉ cần numpy, scipy, matplotlib (video cần thêm ffmpeg).

```
python waymo/analyze_ctrl_errors.py --npz offline/results/waymo/subset8/npz --out offline/results/waymo/subset8/loi_ctrl [--compare ours_refine]
python waymo/viz_ctrl_cases.py --npz offline/results/waymo/subset8/npz --cases offline/results/waymo/subset8/loi_ctrl/cac_ca.json \
    --kitti data/waymo/kitti_format --out offline/results/waymo/subset8/loi_ctrl/anh [--compare ours_refine]
```

Kết quả xem tại `offline/results/waymo/subset8/loi_ctrl/anh/index.html`.

| Script | Chức năng |
|---|---|
| `analyze_ctrl_errors.py` | Gán nguyên nhân cho từng box GT mà CTRL sai, so sánh với cấu hình khác |
| `find_events.py` | Tìm các đoạn thời gian CTRL sai và track processing đúng (và ngược lại) theo từng xe GT |
| `video_scene.py` | Video toàn segment cho một cấu hình: 3 camera trước, 2 camera bên, BEV LiDAR |
| `video_cam_bev.py`, `video_ctrl_vs_ours.py` | Video so sánh hai cấu hình trên các trường hợp cụ thể |

## File khác

| File | Việc |
|---|---|
| `boxgeo.py` | IoU 3D, đọc `.npz`, đọc điểm LiDAR |
| `eval_det.py`, `eval_track.py` | Evaluation AP/APH và MOTA bằng code chính thức của `waymo-open-dataset` |
| `compare_boxes.py` | So từng box giữa hai file kết quả (không cần GT) |
| `ctrl_test.py` | Gọi `tools/test.py` của SST với cấu hình chỉnh trong bộ nhớ (batch, Track TTA, file track đầu vào) |
| `make_ctx2ts.py` | Tạo `context2timestamp.pkl` cho bước track extension |
| `inspect_bin.py` | Xem nhanh một file `.bin` |
| `subset8.txt` | 8 chuỗi validation đầu tiên theo thứ tự tên |
