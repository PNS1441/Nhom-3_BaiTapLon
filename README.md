# 🚀 Dự án Khai phá Dữ liệu: Phân tích và Dự báo xu hướng giá Cardano (ADA)

**Nhóm thực hiện:** Nhóm 3 (Bùi Thiên Phú, Phạm Ngọc Sơn, Nguyễn Văn Phước, Vũ Xuân Khang)  
**Giảng viên hướng dẫn:** ThS. Lê Thị Thùy Trang  

---

## 📖 1. Giới thiệu dự án (Dự án làm gì?)
Dự án này là một hệ thống **Khai phá dữ liệu tài chính**, tập trung vào Phân tích, Gom cụm các trạng thái và Dự báo xu hướng giá của đồng tiền mã hóa **Cardano (ADA)**.

Thị trường Crypto nổi tiếng với sự biến động cực kỳ dữ dội và ẩn chứa nhiều rủi ro thao túng. Thay vì chỉ phân tích kỹ thuật đơn thuần, dự án áp dụng các kỹ thuật Khoa học dữ liệu (Data Mining & Machine Learning) để:
- Bóc tách các quy luật vận hành ngầm của giá và khối lượng giao dịch.
- Phân chia thị trường thành các giai đoạn chu kỳ rõ ràng.
- Dự báo xu hướng giá ngắn hạn (Tăng/Giảm).
- Rà quét và cảnh báo các điểm biến động bất thường (Pump & Dump do "cá mập" thao túng).

---

## ⚙️ 2. Hệ thống hoạt động như thế nào?
Quy trình xây dựng hệ thống tuân theo chuẩn **CRISP-DM**, chạy hoàn toàn tự động qua các bước:

* **B1. Tiền xử lý & Trích xuất đặc trưng (Feature Engineering):** Dữ liệu thô OHLCV (~3000 ngày) từ Kaggle được làm sạch. Hệ thống tự động tính toán các đặc trưng tài chính bản chất như *Log Return* (Lợi tức), *Rolling Volatility* (Độ biến động trượt), *Momentum* (Động lượng) để giúp mô hình hiểu được dòng tiền.
* **B2. Khai phá luật kết hợp (Association Rules - Apriori):** Phân tích mối liên hệ nhân quả. Ví dụ: *Khi Volatility tăng cao thì xác suất giá Close giảm là bao nhiêu?*
* **B3. Gom cụm thị trường (Clustering - K-Means):** Thuật toán sẽ tự động quét qua 3000 ngày và nhóm chúng lại thành **3 Pha (Regimes)**: Tích lũy (Đi ngang) - Bùng nổ (Thị trường Bò) - Suy thoái (Thị trường Gấu).
* **B4. Mô hình hóa Kênh dự báo (Modeling):**
  * **ARIMA (Hồi quy chuỗi thời gian):** Dự đoán chính xác mức giá định lượng của những ngày tiếp theo.
  * **Random Forest (Phân lớp):** Nhận diện xu hướng Tăng/Giảm (Up/Down) giúp nhà đầu tư ra quyết định Mua/Bán.
* **B5. Cơ chế Cảnh báo Bất thường (Anomaly Detection):** Tích hợp thuật toán **Isolation Forest** hoạt động như một rada rà quét, tự động đánh dấu (highlight) các phiên giao dịch có sự can thiệp biến động bất thường, bảo vệ rủi ro thanh khoản.

---

## 📊 3. Kết quả đạt được
Hệ thống đã chạy thành công và đưa ra các báo cáo đo lường thực tế ấn tượng:
- **Khai phá quy luật sâu sắc:** Tìm ra được hàng loạt tập luật tin cậy biểu diễn tâm lý hành vi đám đông (FOMO/Panic Sell).
- **Gom cụm chuẩn xác:** K-Means phân rạch ròi 3 trạng thái thị trường với điểm Silhouette Score khá (0.463), biểu diễn 3 cụm trực quan trên đồ thị phân tán không gian nhiều chiều.
- **Sức mạnh dự báo:** 
  - Mô hình Random Forest xử lý chênh lệch lớp (imbalanced data) tốt, mang lại chỉ số F1-Score cao trong việc dự đoán xu hướng ngày hôm sau.
  - Mô hình ARIMA vượt qua được phép vi bằng Baseline (Dự báo ngây thơ) với sai số RMSE thấp.
- **Giá trị thực tiễn (Cảnh báo thao túng):** Phân hệ Isolation Forest đã vẽ thành công biểu đồ Radar, bóc trần chính xác các khoảng thời gian bị "Bơm xả", đưa ra **5 Insight hành động cực kỳ thực tế** để ứng dụng ngay trong Trading.

---

## 🛠️ 4. Cấu trúc mã nguồn & Hướng dẫn chạy (Run Pipeline)

**Cấu trúc thư mục thuật toán (`/src/` và `/scripts/`):**
- `/src/mining/`: Chứa mã nguồn Gom cụm (K-Means), Luật kết hợp (Apriori), Phát hiện dị thường (Isolation Forest).
- `/src/models/`: Chứa mã nguồn Huấn luyện mô hình (Random Forest, ARIMA).
- `/scripts/generate_eda.py`: Dựng các biểu đồ phân tích khám phá (EDA).
- `/scripts/run_pipeline.py`: File chạy toàn bộ luồng quy trình Data Mining tự động từ A-Z.

**Cách khởi chạy trên Terminal/VSCode:**
1. Cài đặt các thư viện lõi: 
   ```bash
   pip install -r requirements.txt
   ```
2. Sinh các biểu đồ phân tích cơ bản (EDA):
   ```bash
   python scripts/generate_eda.py
   ```
3. Chạy Toàn bộ Hệ Thống Trí Tuệ Nhân Tạo (Từ tiền xử lý đến dự báo & đưa ra Insight):
   ```bash
   python scripts/run_pipeline.py
   ```
*(Lưu ý: Mọi kết quả bảng biểu (logs) sẽ hiển thị trên Terminal, các biểu đồ tự động lưu vào `/outputs/figures/`)*
