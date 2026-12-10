# Results/benchmark_v4 – so sánh 10 họ thuật toán (bước 1 của quy trình v4)

Thư mục này chứa giao thức và kết quả đã chốt của lần so sánh mô hình dùng để chọn hai mô hình triển khai.
`Code/train_models.py` (bước 2) đọc các tệp ở đây, kiểm tra checksum rồi mới dựng và huấn luyện mô hình.

## Nguồn gốc

- Chạy ngày 08/12/2026 bằng `thu_nghiem_v4.py` (thư mục đối chiếu của trưởng nhóm), Python 3.12.10,
  scikit-learn 1.9.1, imbalanced-learn 0.14.2, dữ liệu SHA-256 `1b62c845…`.
- Code trong `Code/benchmark_v4.py`, `Code/benchmark_prep.py`, `Code/benchmark_deploy_check.py` là bản chuyển
  nguyên của code đó; chỉ đổi đường dẫn, tên module và tham số dòng lệnh. `Code/benchmark_v3_reference.py` là bản
  sao không sửa của lưới v3 cũ, dùng làm mốc so sánh.
- `GIAO_THUC.md` là giao thức chốt trước khi chạy (SHA-256 `6a73f94f8c152cf4…`, ghi trong `ket_luan.json`); không sửa.
- Lượt chạy bị ngắt hai lần và chạy tiếp từ điểm dừng (`nhat_ky/`). Vì vậy trường `info.minutes` trong
  `ket_luan.json` chỉ là thời gian của lượt chạy tiếp cuối (2,6 phút), không phải tổng thời gian (khoảng 1,5 giờ).

## Sai lệch so với giao thức (ghi lại, không giấu)

1. Bài đa lớp: vài cấu hình AdaBoost báo lỗi "worse than random" khi fit. Cấu hình lỗi nhận điểm NaN (xếp cuối)
   thay vì làm dừng cả lượt chạy; số lần lỗi ghi ở cột `n_fit_failed`. Bài nhị phân chạy với `error_score='raise'`
   và không có lỗi nào.
2. Biến thể triển khai nhị phân (SVM + hiệu chuẩn sigmoid + ngưỡng F2) được đo **sau khi** thấy kết quả benchmark,
   theo luật ghi trong `benchmark_deploy_check.py` trước khi đo: trong hai biến thể có nhãn khớp xác suất
   (ngưỡng 0,5; ngưỡng F2), triển khai biến thể có F2 nested trung bình cao hơn.

## Tệp

| Tệp | Nội dung |
|---|---|
| `ket_luan.json` | Ứng viên thắng, tham số cuối, so với quy trình v3, ablation De Ritis |
| `nested_rows_*.csv`, `nested_summary_*.csv` | Điểm từng fold ngoài và tổng hợp (SD mẫu, ddof=1), p hiệu chỉnh so với ứng viên thắng |
| `flat_*.csv`, `flat_grid_*.csv` | CV 5 fold × 5 lần lặp trên toàn train để chọn tham số cuối |
| `ablation_deritis_*` | Thử thêm tỉ số AST/ALT cho 3 họ đứng đầu |
| `kiem_pipeline_trien_khai_binary.*` | Nested CV của đúng pipeline nhị phân triển khai |
| `nhat_ky/` | Nhật ký các lượt chạy và lần huấn luyện cuối (`train_models_v4.log`) |

## Kiểm tra tái lập

- `Code/benchmark_deploy_check.py` chạy lại từ `Code/` cho hai tệp `kiem_pipeline_trien_khai_binary.*` giống từng byte.
- Chạy lại toàn bộ: `python -X utf8 Code/benchmark_v4.py --output-dir <thư mục khác>` rồi so với các tệp ở đây.
