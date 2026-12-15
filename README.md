# HCV Atlas – Phân loại bệnh viêm gan C từ chỉ số xét nghiệm máu

Đồ án kết thúc học phần **Học máy (DA06)** · Nhóm 03 · Trường Đại học Công Thương TP. Hồ Chí Minh (HUIT) · Lớp 15DHKHDL04 · Tháng 12/2026

Giảng viên hướng dẫn: ThS. Nguyễn Thị Huyền Trang

> Ứng dụng phục vụ học tập. Kết quả là dự đoán nhãn của bộ dữ liệu nghiên cứu, **không dùng để chẩn đoán bệnh**.

## Bài toán

Từ 12 đặc trưng (tuổi, giới tính và 10 chỉ số xét nghiệm máu: ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT), nhóm giải hai bài toán phân lớp có giám sát:

| Bài toán | Nhãn | Độ đo chính | Lý do |
|---|---|---|---|
| Nhị phân | Người hiến máu khỏe / Cần chú ý | F2 | Ưu tiên không bỏ sót người bệnh (Recall nặng gấp đôi Precision) |
| Năm lớp | Hiến máu, Nghi ngờ, Viêm gan, Xơ hóa, Xơ gan | Macro-F1 | Mỗi lớp nặng như nhau, lớp hiếm không bị lấn át |

Chỉ dùng các thuật toán học máy cổ điển của scikit-learn, không dùng học sâu.

## Dữ liệu

Bộ **HCV data** của UCI Machine Learning Repository (Lichtinghagen, Klawonn, Hoffmann; giấy phép CC BY 4.0): 615 người, 533 người hiến máu khỏe (86,7%) và 82 người thuộc bốn nhóm còn lại; 31 ô thiếu.
Nguồn: <https://archive.ics.uci.edu/dataset/571/hcv+data>. Tệp `Data/HepatitisCdata.csv` được kiểm mã băm SHA-256 mỗi khi nạp.

## Phương pháp

- **Chia dữ liệu:** 80% huấn luyện (492 người), 20% kiểm tra (123 người), phân tầng, `random_state = 42`, chia riêng cho từng bài toán.
- **Tiền xử lý trong Pipeline** (chỉ học trên phần train của từng fold, không rò rỉ dữ liệu): điền thiếu bằng trung vị; biến đổi Yeo-Johnson hoặc chuẩn hóa; trọng số lớp `balanced` để xử lý mất cân bằng (so sánh thêm với nhân bản ngẫu nhiên, SMOTE, SMOTENC).
- **Mười thuật toán:** Logistic Regression, Decision Tree, Gaussian Naive Bayes, KNN, SVM, Random Forest, Bagging, AdaBoost, Gradient Boosting, Soft Voting.
- **Chọn mô hình bằng kiểm định chéo lồng nhau:** vòng ngoài 5 phần × 2 lần lặp để chấm điểm, vòng trong 5 phần để chọn tham số; 580 cấu hình mỗi bài toán; tập kiểm tra không tham gia chọn mô hình.
- **Kiểm định thống kê:** Friedman, kiểm định t có hiệu chỉnh Nadeau–Bengio, quy tắc 1-SE, khoảng tin cậy Clopper–Pearson.

## Kết quả

| Bài toán | Mô hình triển khai | Kiểm định chéo lồng nhau (train) | Tập kiểm tra (123 người) |
|---|---|---|---|
| Nhị phân | SVM (RBF, C = 0,1, γ = 0,03, balanced) + hiệu chuẩn sigmoid + ngưỡng F2 = 0,151 | F2 = 0,918 (SVM chưa hiệu chuẩn: 0,904) | Recall 100% (16/16), Precision 88,89%, F1 94,12%, ROC-AUC 1,000 |
| Năm lớp | Random Forest (300 cây, balanced) | Macro-F1 = 0,633 | Accuracy 95,12%, Macro-F1 60,00% |

Hạn chế:
- Tập kiểm tra chỉ có 16 người cần chú ý; khoảng tin cậy 95% của Recall là 79,4%–100%.
- Lớp "Nghi ngờ" chỉ có 7 người.
- Chưa kiểm tra trên dữ liệu độc lập.

## Ứng dụng HCV Atlas

Bản chạy trực tuyến: <https://hcv-atlas-nhom03.streamlit.app> (Streamlit Community Cloud, Python 3.12).

Ứng dụng Streamlit (`App/app.py`) chỉ **nạp hai mô hình đã lưu** để dự đoán, không huấn luyện lại. Khi nạp, ứng dụng kiểm mã băm của từng tệp mô hình và phiên bản thư viện. App có thanh bên với sáu trang (Trang chủ, Dự đoán, Xử lý file CSV, So sánh mô hình, Mô hình & dữ liệu, Hướng dẫn); các trang chính:

1. **Dự đoán:** nhập 12 chỉ số hoặc bấm thử nhanh hồ sơ mẫu A, B, C (dữ liệu giả lập). App hiện nhận định nhị phân, nhóm gần nhất trong 5 nhóm và xác suất từng nhóm, rồi so từng chỉ số với người hiến máu khỏe.
2. **Xử lý file CSV:** dự đoán hàng loạt tối đa 1000 hồ sơ và tải kết quả về. App nhận cả tệp gốc của bộ dữ liệu, kèm cảnh báo khi trùng dữ liệu huấn luyện.
3. **So sánh mô hình:** SVM và Random Forest đặt cạnh nhau, kèm bốn độ đo trên tập kiểm tra.
4. **Mô hình & dữ liệu:** độ đo trên tập kiểm tra, so sánh mười thuật toán, khám phá dữ liệu, cách từng thuật toán tính ra kết quả.

Khung giao diện nhiều trang dựa trên bài của thành viên Nguyễn Thanh Quốc Hưng.

## Chạy trên máy

Yêu cầu **Python 3.12**. Mô hình được lưu bằng scikit-learn 1.9.1, và ứng dụng từ chối nạp nếu khác Python hoặc scikit-learn ở mức major.minor.

```bash
python -m pip install -r requirements.txt
streamlit run App/app.py
```

Trên Windows có thể dùng các tệp `.bat`, chạy theo thứ tự:

| Tệp | Việc |
|---|---|
| `00_Cai_Dat_Moi_Truong.bat` | Cài môi trường và kiểm tra |
| `0_Kiem_Tra_Va_Nghiem_Thu.bat` | Chạy toàn bộ kiểm thử và notebook |
| `1_Chay_Huan_Luyen_Mo_Hinh.bat` | Huấn luyện lại mô hình |
| `2_Kiem_Thu_Nap_Mo_Hinh.bat` | Kiểm thử nạp mô hình |
| `3_Khoi_Chay_Web_App.bat` | Mở ứng dụng |

Kiểm tra toàn bộ dự án (kiểm thử phần mềm, chạy lại notebook, đối chiếu khóa code):

```bash
python -X utf8 Code/check_project.py --full
```

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `App/` | Ứng dụng Streamlit (`app.py`, `workbench.py`, `styles.css`) |
| `Code/` | Notebook chính `01_Do_an_Hoc_May_DA06_Hepatitis_C.ipynb`, huấn luyện (`train_models.py`, `benchmark_v4.py`), kiểm thử, `check_project.py`, khóa code `code_lock.json` |
| `Data/` | Bộ dữ liệu HCV (UCI) |
| `Models/` | Hai Pipeline đã huấn luyện (`.pkl`) và `model_metadata.json` |
| `Results/` | Kết quả dạng JSON/CSV: dự đoán trên tập kiểm tra, kiểm định chéo lồng nhau, so sánh mô hình, nhật ký kiểm thử |
| `Figures/` | Hình do notebook vẽ và ảnh chụp ứng dụng |
| `.streamlit/` | Cấu hình giao diện Streamlit |

## Nhóm thực hiện

| Thành viên | Phần phụ trách |
|---|---|
| Đào Phú Toàn (nhóm trưởng) | Mở đầu, kết luận, so sánh mười thuật toán, ghép dự án |
| Nguyễn Trọng Nghĩa | Khám phá dữ liệu |
| Phan Chí Hải | Tiền xử lý, xử lý mất cân bằng |
| Lâm Thị Minh Châu | Lý thuyết thuật toán, mô hình cơ sở, tinh chỉnh tham số |
| Đào Lê Quang | Đánh giá trên tập kiểm tra |
| Nguyễn Thanh Quốc Hưng | Lưu mô hình, ứng dụng, demo |

## Trích dẫn dữ liệu

Lichtinghagen, R., Klawonn, F., & Hoffmann, G. (2020). *HCV data* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5D612>
