# Hướng dẫn chạy trên nuScenes

Hướng dẫn cho Waymo: [`waymo/README.md`](../waymo/README.md).

## 1. Dữ liệu

Các thư mục sau không có trong repo và cần chuẩn bị trước:

| Thư mục | Nội dung | Nguồn |
|---|---|---|
| `ImmortalTracker/` | Repo gốc, commit ghi trong `ImmortalTracker_COMMIT.txt` | [ImmortalTracker](https://github.com/ImmortalTracker/ImmortalTracker) |
| `data/nuscenes/` | nuScenes v1.0-trainval: metadata và maps | [nuscenes.org](https://www.nuscenes.org) |
| `data/nuscenes_valslim/` | Metadata rút gọn cho 150 scene val | `repro/make_val_slim.py`, chạy lần lượt các step `small`, `sample_data`, `ego_pose`, `sample_annotation`, `instance` |
| `detections/` | `cp_val_noflip.json`, `cp_val_flip.json`: detection CenterPoint trên val | Bản công bố của tác giả CenterPoint |

`nuscenes_valslim` giữ nguyên mọi bản ghi của 150 scene val (sample, sample_annotation, keyframe sample_data, ego_pose), nên kết quả evaluation không đổi so với metadata đầy đủ.

Refine rút gọn cần thêm LiDAR keyframe của tập val (6.019 file, khoảng 4 GB): `bash offline/download_val_lidar_resume.sh`.

## 2. Môi trường

Tracking và track processing chỉ cần CPU. Môi trường chạy trong Docker:

```bash
docker run -it --rm -v <thư mục repo>:/repro -w /repro python:3.10 bash
bash repro/setup_env.sh && source ~/imm_env/bin/activate && pip install ijson
```

`setup_env.sh` cài các phiên bản sau để code gốc chạy được mà không phải sửa:

| Vấn đề | Cách xử lý |
|---|---|
| Code gốc gọi `yaml.load(f)` không truyền Loader, lỗi với PyYAML ≥ 6 | Shim `_yamlshim.py` và `zz_yamlshim.pth` trong site-packages |
| motmetrics 1.1.3 dùng `collections.Iterable`, không còn trên Python 3.10 | Đổi thành `collections.abc.Iterable` |
| nuscenes-devkit 1.1.11 lỗi khi gộp scene với pandas 2.x | Cài `pandas<2` |

Refine rút gọn train trên GPU trong image `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` (`tools/train_refine.bat`).

## 3. Tái lập ImmortalTracker (B0)

```bash
cd /repro/ImmortalTracker
bash preparedata/nuscenes/nu_convert_detection.sh ../detections/cp_val_noflip.json cp
cd /repro
PROC=$(nproc) bash repro/run_rest.sh immortal_noflip
```

`run_rest.sh` chạy tracking cho 7 class theo từng đợt, ghép kết quả và chạy evaluation. Với 12 nhân CPU, tracking mất 30–40 phút và evaluation khoảng 1 giờ. Script bỏ qua các scene đã xong, nên có thể chạy lại sau khi bị ngắt; trước đó cần đổi tên các file `.npz` ghi dở:

```bash
python - <<'P'
import glob, numpy as np, os
for f in glob.glob('ImmortalTracker/mot_results/nuscenes/validation_2hz/*/summary/*/*.npz'):
    try: np.load(f, allow_pickle=True)['ids']
    except Exception: print('broken:', f); os.rename(f, f + '.broken')
P
```

Chỉ chạy lại evaluation:

```bash
OUT=ImmortalTracker/mot_results/nuscenes/validation_2hz/<tên>/results
python -m nuscenes.eval.tracking.evaluate $OUT/results.json --output_dir $OUT --eval_set val \
  --dataroot data/nuscenes_valslim --version v1.0-trainval
python repro/compare_paper.py $OUT/metrics_summary.json
```

Kết quả dùng làm mốc B0 được lưu trong [`baseline_B0/`](../baseline_B0/).

## 4. Track processing

Đầu vào là `baseline_B0/results.json` (kết quả của bước 3). 150 scene val được chia xen kẽ theo tên thành 75 scene **dev** (chọn tham số) và 75 scene **test** (báo cáo), danh sách trong `offline/split_dev_test.json`.

```bash
# Track linking + shared size + heading-flip voting + position smoothing
python offline/scripts/pipeline.py R3 test --tag Ours_v2 --skip_cls pedestrian --min_link_score 0.15 --flip_mode vote

# Evaluation bằng nuscenes-devkit trên phần test
bash offline/run_eval.sh Ours_v2 test

# Metric không phụ thuộc threshold: recall, miss đầu/giữa/cuối track, ID switch, sai số tâm
python offline/scripts/measure_tracking.py offline/results/Ours_v2/results_test.json test Ours_v2
```

Kết quả ghi vào `offline/results/<tag>/`. Các script khác trong `offline/` được liệt kê ở [`offline/README.md`](../offline/README.md).
