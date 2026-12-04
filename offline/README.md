# offline/: track processing và phân tích trên nuScenes

Đầu vào là kết quả tracking của ImmortalTracker (`baseline_B0/results.json`, tạo bằng `repro/`). Các lệnh chạy từ thư mục gốc của repo. 150 scene val được chia thành 75 scene dev và 75 scene test theo `split_dev_test.json`.

```bash
python offline/scripts/pipeline.py R3 test --tag Ours_v2 --skip_cls pedestrian --min_link_score 0.15 --flip_mode vote
bash offline/run_eval.sh Ours_v2 test
```

## Track processing và evaluation

| Script | Chức năng |
|---|---|
| `scripts/common.py` | Đọc và ghi `results.json` theo track, chia dev/test |
| `scripts/pipeline.py` | Track processing: track linking (`R1`), track extension có điều kiện (`R2`), shared size, heading flip fix và position smoothing (`R3`) |
| `scripts/baselines.py` | B1 (linear interpolation), B2 (track extension hai chiều kiểu CTRL) |
| `scripts/eval_split.py`, `run_eval.sh`, `run_dev_eval.sh` | Evaluation bằng nuscenes-devkit trên dev hoặc test |
| `scripts/measure_tracking.py` | Metric không phụ thuộc threshold: recall, miss đầu/giữa/cuối track, ID switch, box trùng, sai số tâm |

## Phân tích

| Script | Chức năng |
|---|---|
| `scripts/analyze_b0.py` | Phân bố lỗi của B0 tại threshold của evaluator |
| `scripts/diag_switch.py` | Phân loại nguyên nhân ID switch |
| `scripts/link_precision.py` | Link precision của track linking, đối chiếu GT |
| `scripts/analyze_ext.py` | Tỉ lệ box extension trùng vật thật |
| `scripts/check_yaw_size.py` | Sai số heading và kích thước so với GT |
| `scripts/diag_smooth.py` | Số box được sửa đúng và bị làm sai bởi smoothing: heading flip (tách xe đang lùi), rẽ gắt, kích thước trailer/bus |
| `scripts/metric_experiments.py`, `scripts/run_metric_experiments.sh` | Thí nghiệm cách evaluator penalize từng loại lỗi |
| `scripts/check_lidar_coords.py` | Kiểm tra phép đổi tọa độ LiDAR bằng `num_lidar_pts` |
| `scripts/lidar_check_mini.py`, `scripts/find_cases_mini.py` | Phân tích trên 2 scene có LiDAR của nuScenes mini |

## Visualization

| Script | Đầu ra |
|---|---|
| `scripts/viz_b0.py`, `scripts/viz_ctrl_cases.py` | Trang HTML BEV có điểm LiDAR và GT |
| `scripts/render_video.py`, `scripts/render_ctrl_cases.py` | Video 6 camera + LiDAR BEV (cần nuScenes mini) |
| `scripts/render_compare.py` | Video so sánh hai cấu hình trên cùng scene, màu theo track ID |

## Refine rút gọn

`refine/` gồm tạo dữ liệu, model, train, dự đoán, áp kết quả và evaluation cho refine rút gọn trên LiDAR keyframe; mô tả trong [`docs/refine.md`](../docs/refine.md). LiDAR keyframe của tập val được tải bằng `download_val_lidar_resume.sh` (danh sách file: `val_lidar_files.txt`).

## Phân tích chi tiết

[`notes/`](notes/): phân tích lỗi của B0, luật heading flip, tái lập CTRL trên Waymo. Kết quả chạy được ghi vào `offline/results/`, không có trong repo.
