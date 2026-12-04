# B0: ImmortalTracker trên nuScenes val (150 scene)

Kết quả tái lập ImmortalTracker, dùng làm mốc so sánh cho các bước sau tracker.

| Metric | Paper (Table 5) | B0 |
|---|---|---|
| AMOTA (%) | 70,2 | 70,5 |
| MOTA (%) | 60,1 | 60,0 |
| IDS | 385 | 383 |

Metric khác: AMOTP 0,525 · Recall 0,745 · MOTAR 0,804 · TP 82.381 · FP 15.065 · FN 19.133 · FRAG 425 · MT 4.474 · ML 1.589 · FAF 52,4 · TID 0,38 s · LGD 0,57 s.

**Thiết lập.** Repo gốc không sửa, config `configs/nu_configs/immortal.yaml`; detection CenterPoint không flip (`detections/cp_val_noflip.json`); nuscenes-devkit 1.1.11 với `pandas<2`; metadata `data/nuscenes_valslim`.

| File | Nội dung |
|---|---|
| `metrics_summary.json` | Toàn bộ metric, kể cả theo class |
| `eval_log.txt` | Log của evaluator |
| `detection_md5.txt` | md5 của file detection |
| `ImmortalTracker_COMMIT.txt` | Commit của repo gốc |
| `results.json` | Kết quả tracking theo định dạng submission của nuScenes (khoảng 270 MB, không có trong repo; tạo lại bằng `repro/run_rest.sh`) |

Kết quả với detection có flip (AMOTA 70,5 / MOTA 60,4 / IDS 277) được ghi trong [`RESULTS.md`](../RESULTS.md).
