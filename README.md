# Thực nghiệm phân loại lỗ hổng Smart Contract

## Chạy trong VS Code (Python 3.11 trở lên)
1. Giải nén ZIP, mở thư mục SmartBugs_Research trong VS Code.
2. Terminal: `python -m venv .venv`
3. Windows PowerShell: ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt`
4. Chạy: `.\.venv\Scripts\python.exe main.py`
Linux/macOS: dùng `.venv/bin/python` thay cho đường dẫn Windows.

## Thiết kế thực nghiệm
Chỉ dùng SmartBugs Curated được cung cấp. Đọc nhãn từ vulnerabilities.json; bỏ comment, token hóa Solidity; chuẩn hóa khoảng trắng; phát hiện trùng chính xác theo SHA-256 chuỗi token. Hai file có cùng mã đã chuẩn hóa nhưng nhãn khác nhau bị loại. Lớp short_addresses chỉ có 1 mẫu bị loại khỏi thực nghiệm 3-fold. Tổng 140 mẫu, 9 lớp. Không dùng tên file, đường dẫn hoặc nhãn làm đặc trưng. TF-IDF unigram/bigram được fit riêng trên mỗi fold huấn luyện. So sánh majority, Logistic Regression và Linear SVC (class_weight balanced). StratifiedKFold 3 folds, seed 42. Kết quả gộp dự đoán ngoài fold; không có tập test độc lập. Model joblib được fit lại trên toàn bộ 140 mẫu sau đánh giá, chỉ tải file model đáng tin cậy.

## Kết quả
- Majority: accuracy 36.43%, macro F1 5.93%, weighted F1 19.45%.
- Logistic Regression: accuracy 77.14%, macro F1 54.40%, weighted F1 75.49%.
- Linear SVC: accuracy 74.29%, macro F1 50.49%, weighted F1 72.47%.

## Tệp đầu ra
results/ chứa thống kê, dự đoán từng file, báo cáo từng lớp, ma trận nhầm lẫn, mô hình và biểu đồ PNG. confusion_matrix.png là của SVC; ma trận Logistic Regression cũng có CSV và PNG.
