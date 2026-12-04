# Luật heading flip trong bước smoothing

Mục tiêu: kiểm tra các tình huống mà track linking và smoothing có thể làm sai, và chỉ sửa những lỗi được xác nhận trên dữ liệu.

## Các tình huống được kiểm tra

| Tình huống | Rủi ro |
|---|---|
| Xe đang lùi | Luật lấy chiều chuyển động làm hướng đầu xe sẽ lật nhầm |
| Xe rẽ gắt | Position smoothing có thể trễ so với quỹ đạo thật |
| Trailer, bus | Không hoàn toàn là vật cứng, median kích thước có thể sai |
| Track linking | Nối nhầm hai vật khác nhau (link precision 74%) |

## Phương pháp

`offline/scripts/diag_smooth.py` ghép box của B0 với GT trên 75 scene dev (cùng class, tâm < 2 m), rồi so cùng một box trước và sau smoothing:

- heading flip: số box đúng hướng bị lật sai và số box sai hướng được sửa đúng; xe đang lùi được tách riêng (GT có vận tốc > 0,5 m/s ngược hướng đầu xe);
- xe rẽ gắt (GT đổi hướng > 20°/s): sai số tâm;
- trailer, bus: sai số kích thước (1 − IoU thể tích).

## Kết quả với luật theo chiều chuyển động

| | Trước smoothing | Sau smoothing |
|---|---|---|
| Heading flip, xe chạy tiến | 8,67% | 7,08% (sửa đúng 1.509, làm sai 798) |
| Heading flip, xe đang lùi (283 box) | 25,8% | 27,6% (sửa đúng 18, làm sai 23) |
| Sai số tâm khi rẽ gắt (377 box) | 0,454 m | 0,357 m |
| Sai số kích thước trailer | 0,229 | 0,218 |
| Sai số kích thước bus | 0,187 | 0,174 |

Chỉ lỗi heading flip được xác nhận. Luật cũ lấy chiều chuyển động làm hướng đầu xe khi tốc độ lớn hơn 1 m/s, nên với xe đang lùi số box bị lật sai nhiều hơn số box được sửa, và với xe chạy tiến vẫn làm sai 798 box. Rẽ gắt, trailer và bus đều tốt hơn sau smoothing nên được giữ nguyên.

## Heading-flip voting

Luật mới (`--flip_mode vote --flip_vote 0.7` trong `smooth()` của `offline/scripts/pipeline.py`) chỉ lật một box khi ít nhất 70% real box còn lại trong window ±3 box ngược hướng với nó, và không dùng chiều chuyển động. Luật cũ vẫn là mặc định để các kết quả trước đó tái lập được.

| | Luật theo chiều chuyển động | Heading-flip voting |
|---|---|---|
| Heading flip, xe chạy tiến | 7,08% (làm sai 798) | **6,78%** (làm sai **270**) |
| Heading flip, xe đang lùi | 27,6% (làm sai 23) | **22,6%** (làm sai **5**) |

Trên 75 scene test, tỉ lệ box heading error > 90° giảm từ 6,44% xuống khoảng 5,9% (car 4,66% → 4,06%, truck 4,11% → 2,81%, trailer 22,0% → 18,9%). Bus và motorcycle tăng nhẹ trên số box nhỏ (887 và 523 box). Cấu hình này (Ours_v2) được dùng cho Waymo.

## Track linking gate

Heading gate (`--max_dyaw`) và velocity gate (`--max_dv`) được thử cho track linking và đo bằng `offline/scripts/link_precision.py`. Trên dev chỉ khoảng 25 cặp nối kiểm tra được với GT, và cả hai gate loại bỏ cặp đúng nhiều hơn cặp sai, nên được tắt mặc định.

## Hạn chế

Bước smoothing chỉ sửa lỗi lật 180°; box lệch góc 20–45° chưa được xử lý. Cần đo thêm sai số góc trung bình trong `check_yaw_size.py` trước khi bổ sung smoothing cho góc.
