# Track processing cho offline 3D multi-object tracking

Repo này dựng lại pipeline auto-labeling offline của [CTRL](https://github.com/tusen-ai/SST) (detection → tracking → track extension → refine) trên nuScenes và Waymo Open Dataset, và bổ sung một bước **track processing** giữa tracker và refine. Bước này xử lý cả track theo luật, không cần train: nối các track bị đứt, dùng chung kích thước cho cả track, sửa heading flip 180° bằng voting và làm mượt vị trí. Với cùng detection, tracker và checkpoint refine của CTRL, bước bổ sung tăng vehicle APH (LEVEL_2) trên Waymo từ 82,53 lên 83,42 và MOTA từ 74,76 lên 75,92.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart LR
    DS("<b>Datasets</b><br/>nuScenes · 150 scenes<br/>Waymo · 8 segments")
    DET("<b>Detection</b><br/>CenterPoint · FSD")
    TRK("<b>Tracking</b><br/>ImmortalTracker")
    OURS("<b>Track processing</b><br/><i>ours · no training</i><br/><br/>Track linking<br/>Shared size<br/>Heading-flip voting<br/>Position smoothing")
    CTRL("<b>CTRL steps</b><br/><br/>Track extension<br/>Point cropping<br/>Refine<br/>Empty-box removal")
    EVAL("<b>Evaluation</b><br/>AMOTA · AP/APH · MOTA")
    VIS("<b>Visualization</b><br/>BEV + 5-camera videos")
    ERR("<b>Error analysis</b><br/>per-box, CTRL vs ours")

    DS --> DET --> TRK --> OURS --> CTRL --> EVAL
    TRK -. "CTRL baseline" .-> CTRL
    CTRL --> VIS
    EVAL --> ERR

    classDef box fill:#FFFFFF,stroke:#94A3B8,stroke-width:1.5px,color:#0F172A
    classDef ours fill:#EFF6FF,stroke:#2563EB,stroke-width:3px,color:#1E3A8A
    classDef side fill:#F8FAFC,stroke:#94A3B8,stroke-width:1.5px,color:#334155
    class DS,DET,TRK,CTRL,EVAL box
    class OURS ours
    class VIS,ERR side
    linkStyle 5 stroke:#EA580C,stroke-width:2px,color:#EA580C
```

Khối xanh là phần cải tiến so với paper. CTRL baseline đi thẳng từ tracker sang các bước của CTRL (mũi tên đứt nét), nên chênh lệch điểm giữa hai bản đến từ khối xanh.

## Điểm chính

- **Không cần train, không cần point cloud.** Bước track processing chỉ dùng box, score và pose; chạy trên CPU, khoảng 1,7 s cho một segment Waymo 20 s.
- **Gắn vào pipeline có sẵn.** Đầu vào và đầu ra cùng định dạng với tracker, nên các bước sau của CTRL chạy tiếp mà không sửa code.
- **Tham số chuyển được giữa hai dataset.** Tham số chọn trên 75 scene dev của nuScenes, dùng nguyên cho Waymo (chỉ đổi đơn vị từ số box sang giây).
- **Tái lập có kiểm chứng.** ImmortalTracker khớp paper trên nuScenes val; CTRL khớp paper trên Waymo validation (202 segment).

## Kết quả chính

**Waymo Open Dataset**, validation, vehicle, 8 segment. Cùng detection FSD, cùng tracker và checkpoint refine của CTRL, không TTA.

| Phương pháp | L1 APH | L2 AP | L2 APH | MOTA (L2) |
|---|---|---|---|---|
| CTRL (chạy lại) | 87,33 | 83,25 | 82,53 | 74,76 |
| CTRL + track processing | **88,14** | **84,06** | **83,42** | **75,92** |

**nuScenes**, 75 scene test (nửa của tập val, không dùng để chọn tham số). Detection CenterPoint, tracker ImmortalTracker.

| Phương pháp | Cần train | AMOTA ↑ | AMOTP (m) ↓ | IDS ↓ | FRAG ↓ | Heading error > 90° ↓ |
|---|---|---|---|---|---|---|
| ImmortalTracker (B0) | | 0,685 | 0,546 | 214 | 246 | 7,44% |
| B0 + refine rút gọn | ✓ | **0,691** | 0,553 | **167** | 250 | 8,19% |
| B0 + track processing | | **0,691** | **0,515** | 183 | **168** | **6,44%** |

Hàng cuối dùng luật heading flip theo chiều chuyển động. Luật voting (dùng trong bảng Waymo) giảm heading error > 90° trên nuScenes xuống khoảng 5,9%.

Tái lập so với paper:

| Kết quả | Dataset | Metric | Paper | Repo |
|---|---|---|---|---|
| ImmortalTracker | nuScenes val, 150 scene | AMOTA / MOTA / IDS | 70,2 / 60,1 / 385 | 70,5 / 60,0 / 383 |
| CTRL, Track TTA | Waymo val, 202 segment | vehicle L2 AP / APH | 82,3 / 81,3 | 82,28 / 81,31 |

Bảng đầy đủ, ablation và phân tích lỗi: [`RESULTS.md`](RESULTS.md).

## Phương pháp

Bước track processing nhận toàn bộ track của một scene sau tracker. Box được đổi sang world frame bằng pose của từng frame. Chỉ **real box** (box trùng một detection cùng frame) được dùng để ước lượng; box do tracker tự dự đoán khi mất detection chỉ được cập nhật theo.

| Thao tác | Lỗi xử lý | Cách làm |
|---|---|---|
| Track linking | Một vật bị chia thành nhiều track | Dự đoán hai chiều theo constant velocity, cost là sai số dự đoán nhỏ hơn; ghép một-một bằng Hungarian algorithm |
| Shared size | Kích thước dao động giữa các frame | Mọi box của track nhận median dài, rộng, cao của các real box |
| Heading-flip voting | Box quay ngược 180° | Lật box nếu ≥ 70% real box trong window ±1,5 s ngược hướng với nó |
| Position smoothing | Vị trí rung do nhiễu detection | Locally weighted linear regression trong window ±1 s, trọng số Gaussian theo thời gian × score |

Mô tả chi tiết, công thức và vị trí trong code: [`docs/method.md`](docs/method.md).

## Cấu trúc repo

```
.
├── repro/          tái lập ImmortalTracker trên nuScenes val
├── baseline_B0/    metric và log của bản tái lập (mốc B0)
├── offline/        track processing, refine rút gọn và các script phân tích trên nuScenes
├── waymo/          tái lập CTRL, track processing, evaluation và visualization trên Waymo
├── tools/          script chạy từng bước trong Docker (Windows)
├── docs/           phương pháp, metric, hướng dẫn chạy, phân tích
└── RESULTS.md      kết quả đầy đủ
```

## Bắt đầu

- **nuScenes:** tái lập ImmortalTracker và chạy track processing, xem [`docs/getting_started.md`](docs/getting_started.md).
- **Waymo:** tái lập CTRL, chạy track processing và chấm điểm, xem [`waymo/README.md`](waymo/README.md).

Chạy nhanh track processing trên kết quả tracker đã có:

```bash
# nuScenes: đầu vào là results.json của ImmortalTracker
python offline/scripts/pipeline.py R3 test --tag Ours_v2 --skip_cls pedestrian --min_link_score 0.15 --flip_mode vote
bash offline/run_eval.sh Ours_v2 test

# Waymo: đầu vào là box của tracker và FSD đã xuất ra .npz
python waymo/ours_waymo.py --npz <thư mục npz> --poses data/waymo/kitti_format/poses.pkl --out <file .bin>
```

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/method.md`](docs/method.md) | Pipeline và bước track processing: thuật toán, tham số, code |
| [`docs/so_sanh_ctrl.md`](docs/so_sanh_ctrl.md) | So sánh với các bước của CTRL |
| [`docs/tracking_metrics.md`](docs/tracking_metrics.md) | Metric của nuScenes (AMOTA, MOTA…) và Waymo (AP/APH, MOTA): định nghĩa, cách evaluator tính, thí nghiệm |
| [`docs/getting_started.md`](docs/getting_started.md) | Môi trường, dữ liệu, các lệnh chạy trên nuScenes |
| [`docs/refine.md`](docs/refine.md) | Refine rút gọn trên LiDAR keyframe của nuScenes |
| [`offline/notes/`](offline/notes/) | Phân tích: lỗi của B0, luật heading flip, tái lập CTRL trên Waymo |

## Acknowledgement

Repo sử dụng code và kết quả công bố của [ImmortalTracker](https://github.com/ImmortalTracker/ImmortalTracker), [CTRL và FSD](https://github.com/tusen-ai/SST), [CenterPoint](https://github.com/tianweiy/CenterPoint), cùng [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit) và [waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset) để chấm điểm.

| Paper | arXiv |
|---|---|
| Immortal Tracker: Tracklet Never Dies | 2111.13672 |
| Once Detected, Never Lost: Surpassing Human Performance in Offline LiDAR based 3D Object Detection (CTRL) | 2304.12315 |
| DetZero: Rethinking Offboard 3D Object Detection with Long-term Sequential Point Clouds | 2306.06023 |

## Dữ liệu và license

nuScenes và Waymo Open Dataset chỉ được dùng cho mục đích phi thương mại theo license của từng dataset. Repo chỉ chứa code và metric tổng hợp; không chứa dữ liệu, file kết quả, checkpoint hay video.
