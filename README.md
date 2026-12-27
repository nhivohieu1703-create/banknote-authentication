# Giai đoạn 4 — Banknote Authentication

Ứng dụng Streamlit sử dụng **nguyên model SVM** từ Stage3_Handover.zip (models/svm.joblib được sao chép thành models/best_model.joblib). Pipeline gồm StandardScaler và SVC(C=50, gamma='scale', kernel='rbf', probability=True). Không huấn luyện lại hoặc chuẩn hóa lần thứ hai.

## Cách chạy trên Windows
1. Giải nén ZIP, mở thư mục giải nén (chứa streamlit_app, models, data, results) bằng VS Code.
2. Mở Terminal và dùng Python 3.11 hoặc 3.12:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r streamlit_app\requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app\app.py
```

Nếu dùng macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r streamlit_app/requirements.txt
.venv/bin/python -m streamlit run streamlit_app/app.py
```

Mở địa chỉ Local URL hiện trong Terminal. Không chạy app.py trực tiếp bằng nút Run Python File. Khi không dùng nữa, Ctrl+C trong Terminal.

## Demo
- Tab 1: Dùng giá trị mặc định, nhấn Dự đoán. Để thử nhãn giả, lấy một dòng class=1 từ data/banknote_authentication.csv.
- Tab 2: Tải sample_input.csv, upload lại để xem 6 bản ghi, sau đó tải predictions.csv. Cột xác suất xuất theo dạng 0–1. Cột class nếu có không được dùng làm đầu vào.
- Tab 3: Bảng 12 mô hình (10 mô hình đơn lẻ và 2 ensemble) từ Stage 3, biểu đồ so sánh F1 và ROC của SVM trên test.
- Nhãn quy ước class 0 = thật, class 1 = giả theo bản mô tả dataset: https://huggingface.co/datasets/farish07/banknote-authentication-dataset ; cần đồng nhất với cách nhóm đặt tên nhãn trong báo cáo. Dataset gốc: https://archive.ics.uci.edu/dataset/267/banknote+authentication.

## Kiểm thử
Từ thư mục gốc, chạy `python streamlit_app/test_app.py` bằng Python trong môi trường ảo đã cài thư viện. Kiểm tra split 405 test, metrics, xác suất, CSV, dữ liệu lỗi và hai dự đoán nhập tay. Không retrain. Ảnh ROC được tạo lại từ model gốc và split Giai đoạn 3.

## Ghép Code Folder cuối
Thư mục này đã có data, models, results và streamlit_app. Bổ sung notebook 01_eda_preprocess.ipynb, 02_baseline_10models.ipynb, 03_tuning_ensemble.ipynb của các bạn, cùng CSV/ảnh EDA và baseline chưa bàn giao, vào Code Folder chung. Những phần báo cáo, slide, poster, paper, Readme.docx thông tin nhóm vẫn nộp theo đề.
