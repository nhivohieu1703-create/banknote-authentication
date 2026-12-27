from io import BytesIO
import pandas as pd
import streamlit as st
from predict import ROOT, FEATURES, load_model, predict_frame

st.set_page_config(page_title="Banknote Authentication", page_icon="💵", layout="wide")
st.title("Banknote Authentication")
st.caption("Phân loại tiền thật / giả bằng SVM · Machine Learning – Giai đoạn 4")
st.info("Nhập 4 đặc trưng số đã trích xuất từ ảnh bằng Wavelet Transform. Đây là demo học thuật, không phải thiết bị xác thực tiền thực tế.")

@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def get_results():
    return pd.read_csv(ROOT / "results" / "single_vs_ensemble_comparison.csv")

try:
    model = get_model()
    metrics = get_results()
except Exception as exc:
    st.error(f"Không tải được model hoặc kết quả: {exc}")
    st.stop()

manual, batch, performance = st.tabs(["Dự đoán một mẫu", "Dự đoán CSV", "Hiệu suất mô hình"])
with manual:
    st.subheader("Nhập đặc trưng tờ tiền")
    st.caption("Giá trị gốc, chưa chuẩn hóa; pipeline sẽ tự xử lý StandardScaler.")
    with st.form("manual"):
        a, b = st.columns(2)
        variance = a.number_input("Variance", value=3.62160, format="%.5f")
        skew = b.number_input("Skewness", value=8.66610, format="%.5f")
        curtosis = a.number_input("Curtosis", value=-2.80730, format="%.5f")
        entropy = b.number_input("Entropy", value=-0.44699, format="%.5f")
        submit = st.form_submit_button("Dự đoán", type="primary")
    if submit:
        try:
            pred = predict_frame(model, pd.DataFrame([[variance, skew, curtosis, entropy]], columns=FEATURES)).iloc[0]
            if pred.predicted_class == 0:
                st.success("Kết quả dự đoán: TIỀN THẬT (class 0)")
            else:
                st.warning("Kết quả dự đoán: TIỀN GIẢ (class 1)")
            c1,c2,c3 = st.columns(3)
            c1.metric("Xác suất nhãn dự đoán", f"{pred.prediction_probability:.2%}")
            c2.metric("Tiền thật", f"{pred.probability_genuine:.2%}")
            c3.metric("Tiền giả", f"{pred.probability_fake:.2%}")
            st.caption("Xác suất do SVC predict_proba ước lượng; không phải mức đảm bảo xác thực.")
        except ValueError as exc:
            st.error(str(exc))

with batch:
    st.subheader("Dự đoán hàng loạt từ CSV")
    st.caption("Cột bắt buộc: variance, skew, curtosis, entropy. Chấp nhận skewness và kurtosis thay thế; cột class nếu có chỉ được giữ lại, không đưa vào model.")
    st.download_button("Tải CSV mẫu", (ROOT / "data" / "sample_input.csv").read_bytes(), "sample_input.csv", "text/csv")
    uploaded = st.file_uploader("Chọn file CSV", type=["csv"])
    if uploaded is not None:
        try:
            frame = pd.read_csv(BytesIO(uploaded.getvalue()))
            result = predict_frame(model, frame)
            a,b,c = st.columns(3)
            a.metric("Số mẫu", len(result))
            b.metric("Dự đoán thật", int((result.predicted_class == 0).sum()))
            c.metric("Dự đoán giả", int((result.predicted_class == 1).sum()))
            st.dataframe(result, hide_index=True)
            st.download_button("Tải kết quả CSV", result.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f"CSV không hợp lệ: {exc}")

with performance:
    st.subheader("Kết quả Giai đoạn 3")
    st.caption("Tập kiểm tra 405 mẫu sau khi loại trùng; split 70/30, random_state = 42. SVM được chọn theo CV F1 và kết quả Giai đoạn 3; nhiều mô hình đồng hạng trên tập test.")
    svm = metrics.loc[metrics.Model == "SVM"].iloc[0]
    a,b,c,d = st.columns(4)
    a.metric("Accuracy", f"{svm.Accuracy:.2%}")
    b.metric("Precision", f"{svm.Precision:.2%}")
    c.metric("Recall", f"{svm.Recall:.2%}")
    d.metric("F1-score", f'{svm["F1-score"]:.2%}')
    display = metrics.copy()
    for col in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]:
        display[col] = display[col].map(lambda x: f"{x:.2f}")
    display["Prediction_Time_s"] = display["Prediction_Time_s"].map(lambda x: f"{x:.4f}")
    st.dataframe(display, hide_index=True)
    st.image(str(ROOT / "results" / "figures" / "single_vs_ensemble_f1.png"), caption="So sánh mô hình đơn lẻ và ensemble (kết quả gốc Giai đoạn 3).")
    roc = ROOT / "results" / "figures" / "svm_test_roc.png"
    if roc.exists():
        st.image(str(roc), caption="ROC của model SVM bàn giao trên tập test tái lập đúng split Giai đoạn 3.")
