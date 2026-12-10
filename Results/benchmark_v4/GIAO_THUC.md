# Giao thức thử nghiệm nhiều mô hình (v4), chốt trước khi chạy

Ngày chốt: 08/12/2026. Tài liệu nội bộ của trưởng nhóm, không gửi thành viên.
Script `thu_nghiem_v4.py` ghi SHA-256 của file này vào kết quả. Nếu file bị sửa sau khi chạy thì mã băm sẽ lệch.

## 1. Mục tiêu

Tìm mô hình phù hợp nhất cho hai bài toán bằng số liệu chạy thật:
- **nhị phân:** Blood Donor so với mọi nhóm còn lại, kể cả nhóm nghi ngờ;
- **5 lớp:** Blood Donor, Suspect, Hepatitis, Fibrosis, Cirrhosis.

So sánh công bằng 10 họ thuật toán học máy cổ điển (không học sâu) với quy trình đang dùng trong bản chính (gọi là v3).

## 2. Dữ liệu

- Chỉ dùng tập train của cách chia hiện tại (`Ky_thuat/Results/split_indices.json`): nhị phân 492 dòng (66 dương), 5 lớp 492 dòng.
- Tập test (123 dòng mỗi bài) không được nạp trong thử nghiệm này.
- Test chỉ được dùng một lần, sau khi trưởng nhóm duyệt mô hình được chọn.
- Tập test đã được xem ở các phiên bản trước, nên kết quả test sau này chỉ mang tính mô tả. Ước lượng chính là nested CV.

## 3. Ứng viên

**Tiền xử lý.** Mọi bước tiền xử lý đều fit bên trong từng fold, không dùng dữ liệu của fold kiểm tra.
- Mọi mô hình: điền trung vị.
- LR, GNB, KNN, SVM, Voting: thử thêm hai cách biến đổi.
  - `std`: StandardScaler.
  - `yj`: Yeo-Johnson rồi chuẩn hoá.
  - Lý do thử `yj`: ALP, ALT, AST, BIL, CREA, GGT lệch phải rất mạnh (độ lệch 4–16 trên train).
- Mô hình cây: chỉ điền trung vị.

**Mất cân bằng lớp.**
- `class_weight`: LR, SVM, DT, RF, và Bagging/AdaBoost qua cây gốc.
- Prior đều: GNB.
- RandomOverSampler trong pipeline: KNN, GB.

| # | Họ | Nguồn trong môn | Lưới tham số (số cấu hình) |
|---|---|---|---|
| 1 | Gaussian Naive Bayes | Buổi 6 | var_smoothing × priors × biến đổi (16) |
| 2 | Logistic Regression | Buổi 4 | C 0,001–100 (9 mức) × class_weight × biến đổi (36) |
| 3 | K-Nearest Neighbors | Buổi 5 | k 1–31 (9 mức) × weights × oversampling × biến đổi (72) |
| 4 | Decision Tree | Buổi 6 | max_depth (7) × min_samples_leaf (4) × criterion × class_weight (112) |
| 5 | SVM | Buổi 5 | RBF: C 0,03–100 (8) × gamma (6); tuyến tính: C (5); × class_weight × biến đổi (212) |
| 6 | Bagging (cây) | Buổi 4, tr. 37–42 | max_samples × min_samples_leaf × class_weight (8) |
| 7 | Random Forest | Buổi 4, tr. 42–45 | max_features × min_samples_leaf × max_depth × class_weight (36) |
| 8 | AdaBoost | Boosting, Buổi 4 tr. 46–47. Bản thân AdaBoost nằm ngoài slide | n_estimators × learning_rate × độ sâu cây gốc × class_weight (54) |
| 9 | Gradient Boosting | Buổi 4, tr. 48–55 | n_estimators × learning_rate × max_depth × subsample × oversampling (32) |
| 10 | Soft Voting (LR + SVM + RF) | Quy tắc kết hợp, Buổi 4 tr. 37 | Tham số cố định, chỉ đổi cách biến đổi (2) |

Ở Soft Voting, xác suất của SVM lấy bằng `CalibratedClassifierCV(SVC, ensemble=False)` vì `SVC(probability=True)` đã bị đánh dấu ngừng hỗ trợ từ scikit-learn 1.9.

Các dòng sau chỉ để tham chiếu, không phải ứng viên:
- Dummy đoán lớp đông nhất.
- Dummy luôn đoán dương (chỉ ở bài nhị phân).
- **Quy trình v3:** lưới và pipeline lấy y nguyên từ `train_models.py`.
- **Quy trình v4:** chọn họ thuật toán ngay trong vòng CV trong.

## 4. Cách đánh giá

**Nested CV**
- Vòng ngoài: RepeatedStratifiedKFold, 5 fold × 2 lần lặp = 10 fold, seed 20261208.
- Vòng trong: StratifiedKFold 5 fold, seed 42 + số thứ tự fold, tìm tham số bằng GridSearchCV.

**Độ đo chính**
- Nhị phân: F2, lớp dương là có bệnh hoặc nghi ngờ.
- 5 lớp: Macro-F1.

**Độ đo phụ**
- Nhị phân: Recall, Precision, F1, Specificity, Balanced accuracy, ROC-AUC, PR-AUC, Brier.
- 5 lớp: Balanced accuracy, Accuracy, Weighted-F1, Recall từng lớp.

**Ngưỡng quyết định.** Ở bài nhị phân, mỗi họ có thêm biến thể "ngưỡng tối ưu F2" dùng `TunedThresholdClassifierCV`, CV 5 fold bên trong phần train của vòng ngoài.

**Kiểm định thống kê**
- t-test có hiệu chỉnh Nadeau–Bengio trên 10 cặp fold (bậc tự do 9), so từng ứng viên với ứng viên đứng đầu.
- p ≥ 0,05 nghĩa là không khác biệt có ý nghĩa.
- Báo thêm độ đo gộp (pooled) theo từng lần lặp.

## 5. Quy tắc chọn

1. **Mô hình thắng** là ứng viên có trung bình nested CV của độ đo chính cao nhất.
   - Nhị phân: 20 ứng viên, tức 10 họ × {ngưỡng mặc định, ngưỡng tối ưu F2}.
   - 5 lớp: 10 họ.
2. **Hoà** (chênh dưới 0,001): chọn ứng viên có SD nhỏ hơn. Nếu vẫn hoà, chọn mô hình đơn giản hơn theo thứ tự GNB < LR < KNN < DT < SVM < Bagging < RF < AdaBoost < GB < Voting.
3. **Siêu tham số cuối** của họ thắng là cấu hình có trung bình cao nhất trong CV lặp 5 fold × 5 lần trên toàn bộ train. Nếu biến thể ngưỡng tối ưu thắng, ngưỡng được chọn bằng `TunedThresholdClassifierCV` (5 fold) trên toàn bộ train.
4. **Báo cáo trung thực.** Liệt kê mọi ứng viên không khác biệt có ý nghĩa với mô hình thắng. Không được viết "tốt hơn" khi p ≥ 0,05.
5. **Thử nghiệm phụ với tỉ số De Ritis (AST/ALT).**
   - Chạy cho 3 họ đứng đầu, nested CV trên cùng các fold.
   - Chỉ đưa tỉ số này vào mô hình cuối khi nó cải thiện họ thắng một cách có ý nghĩa (p < 0,05).
6. **Duyệt trước khi dùng.** Mô hình thắng chưa được đưa vào đồ án cho tới khi trưởng nhóm duyệt. Sau khi duyệt mới chạy test, và chỉ chạy một lần.

## 6. Giới hạn đã biết trước

- Train chỉ có 492 dòng. Lớp Suspect có 6 dòng, nên Macro-F1 dao động mạnh giữa các fold.
- Con số nested của mô hình thắng hơi lạc quan vì nó là giá trị lớn nhất trong nhiều ứng viên. Dòng "Quy trình v4" là ước lượng ít thiên lệch hơn cho toàn bộ quy trình chọn.
- Không có dữ liệu kiểm định ngoài.
