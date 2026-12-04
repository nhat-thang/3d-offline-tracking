# Phân tích lỗi của B0 trên nuScenes val

Mục tiêu: xác định loại lỗi chiếm phần lớn trong kết quả của ImmortalTracker (B0), để chọn bước xử lý sau tracker có tiềm năng cải thiện lớn nhất.

## Phương pháp

`offline/scripts/analyze_b0.py analyze` mô phỏng lại cách nuScenes evaluator tính lỗi: score của box được thay bằng score trung bình của cả track; mỗi class dùng threshold cho MOTA cao nhất; ghép box với GT theo khoảng cách tâm ≤ 2 m và giữ cặp ghép của frame trước nếu còn trong 2 m. Kết quả mô phỏng khớp chính xác với evaluator: IDS 383, FRAG 425, FN 19.133.

## Phân bố false negative

| Loại miss | Số box | Tỉ lệ | Bước xử lý liên quan |
|---|---|---|---|
| Vật không được ghép ở frame nào (1.547 vật) | 14.432 | 75% | Chấm lại score theo track |
| Đầu đời vật, trước lần ghép đầu tiên | 2.706 | 14% | Backward track extension |
| Cuối đời vật, sau lần ghép cuối cùng | 1.044 | 5% | Forward track extension |
| Giữa track (425 khoảng trống, tương ứng FRAG) | 951 | 5% | Lấp khoảng trống (evaluator đã tự interpolation) |

- IDS 383 xảy ra ở 326 vật (car 120, pedestrian 237).
- Trong 1.547 vật không được ghép, 1.371 vật thực tế có track bám theo (11.216 box GT) nhưng score trung bình của track thấp hơn threshold nên cả track bị loại.
- Nếu bỏ các box dự đoán khi bị che (score × 0,01) khỏi trung bình, chỉ 369 track trong số đó vượt threshold. Phần lớn các track này có detection score thấp thật.

## Kết luận

Phần lớn lỗi của B0 nằm ở score của track, không nằm ở track linking hay khoảng trống trong track. Trên nuScenes, chấm lại score theo track là hướng có tiềm năng lớn nhất; track extension đứng thứ hai; track linking và lấp khoảng trống có tác động nhỏ lên metric. Kết quả của refine rút gọn (tăng AMOTA chủ yếu nhờ chấm lại score, [`RESULTS.md`](../../RESULTS.md), mục 3.2) phù hợp với phân tích này.
