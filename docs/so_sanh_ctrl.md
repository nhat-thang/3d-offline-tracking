# So sánh với CTRL

CTRL (arXiv 2304.12315) là pipeline auto-labeling offline trên Waymo, dùng làm baseline trong repo. Tài liệu này đối chiếu các bước của CTRL với cấu hình có thêm track processing.

## 1. Các bước

| Bước | CTRL | CTRL + track processing |
|---|---|---|
| Detection | FSD, nhiều frame LiDAR | Giữ nguyên |
| Tracking | ImmortalTracker-for-CTRL | Giữ nguyên |
| Track processing | Không có | Track linking, shared size, heading-flip voting, position smoothing |
| Track extension | Kéo dài track theo vận tốc: track dài hơn 100 frame kéo tới hết chuỗi, track ngắn hơn kéo thêm 20 frame | Giữ nguyên |
| Refine | Mạng trên point cloud của cả track; sửa box, loại box extension sai, chấm lại score | Giữ nguyên checkpoint của tác giả |
| Empty-box removal | Bỏ box không có điểm LiDAR | Giữ nguyên |
| Track TTA | Lấy median kết quả refine qua các phép biến đổi track | Không dùng trong so sánh |

Hai cấu hình dùng cùng file detection, cùng tracker và cùng checkpoint refine, nên chênh lệch điểm đến từ bước track processing.

## 2. Lỗi mà mỗi bên xử lý

| Lỗi | CTRL | Track processing |
|---|---|---|
| Vật bị che, tracker mất detection | ImmortalTracker giữ track bằng box dự đoán | Không xử lý thêm |
| Một vật bị chia thành nhiều track | Không xử lý | Track linking |
| Thiếu box ở đầu và cuối đời vật | Track extension, refine lọc lại | Không xử lý |
| Kích thước dao động giữa các frame | Refine sửa từng box | Shared size theo cả track |
| Box quay ngược 180° | Refine không sửa được khi box đầu vào đã ngược; Track TTA giảm một phần | Heading-flip voting |
| Vị trí rung do nhiễu | Refine sửa từng box dựa trên point cloud | Position smoothing theo thời gian |
| Score sai, track nhiễu | Refine chấm lại score | Không xử lý |

Refine dự đoán phần chỉnh cho từng box từ box đầu vào và điểm LiDAR quanh box. Mạng không ép một kích thước chung cho cả track và không có cơ chế voting hướng giữa các frame. Trên 8 segment Waymo, 982 box sai của CTRL sau refine có box đầu vào ngược hướng; track processing sửa đúng 228 box trong nhóm này (phân tích: [`offline/notes/03_waymo_tai_lap_ctrl.md`](../offline/notes/03_waymo_tai_lap_ctrl.md)).

## 3. Yêu cầu

| | CTRL | Track processing |
|---|---|---|
| Dữ liệu train | Cần (label của Waymo) | Không cần |
| GPU | Cần cho refine | Không cần |
| Point cloud | Cần | Không cần; chỉ dùng box, score, pose |
| Đổi detector | Nên train lại refine | Dùng ngay, tham số giữ nguyên |
| Lấy lại vật detector bỏ sót hoàn toàn | Một phần, qua track extension và refine | Không |
