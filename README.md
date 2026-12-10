# Tomato Disease Detection Web Application

Web application để phát hiện bệnh trên lá cà chua sử dụng Deep Learning.

## Features

- 🔍 Phát hiện nhiều loại bệnh cà chua bằng ảnh, batch, webcam và AR
- 🤖 Hỗ trợ 8 model architectures (VGG19, ResNet50, MobileNetV2, v.v.)
- 🎨 5 preprocessing pipelines khác nhau
- 💬 Chatbot hỗ trợ câu hỏi về bệnh cà chua
- 📊 Admin dashboard quản lý feedback
- 🚀 LRU cache tự động quản lý memory
- 💳 **Thanh toán trực tuyến VNPay & MoMo** ⭐ NEW
- 🛒 Hệ thống shop và giỏ hàng
- 🎮 Mini games (Quiz, Memory, Farm RPG)
- 👤 Quản lý tài khoản và membership tiers
- 🌱 Quản lý mùa vụ, lịch chăm sóc, chi phí và dự đoán năng suất
- 🛍️ Đánh giá, hỏi đáp, mua lại, gợi ý sản phẩm theo bệnh và báo có hàng
- 👥 Cộng đồng, messenger, wiki, video tutorials, live streams và bản đồ dịch bệnh

## Setup

### 1. Clone repository

```bash
git clone <repo-url>
cd web_tomato_1
```

### 2. Tạo virtual environment

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Cấu hình environment variables

```bash
copy .env.example .env
# Edit .env với thông tin của bạn
```

### 5. Chuẩn bị data

Đảm bảo các folder sau tồn tại:
- `data/` - Chat dataset và sample features
- `model/` - Pre-trained models
- `static/images/tomato_samples/` - Positive samples
- `static/images/not_tomato_samples/` - Negative samples

### 6. Build sample features

```bash
python tomato/build_sample_features.py
```

### 7. Run application

```bash
python tomato/app.py
```

App sẽ chạy tại: http://localhost:5000

## Project Structure

```
web_tomato/
├── tomato/app.py               # Main Flask application
├── tomato/utils.py             # Utility functions
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── data/                      # Datasets
│   ├── users.jsonl, commerce.sqlite3
│   ├── crops.jsonl, care_schedules.jsonl
│   └── reviews.jsonl, product_questions.jsonl
├── model/                     # Pre-trained models
│   ├── avg_hsv/
│   ├── median_cmyk/
│   └── ...
├── static/                    # Static assets
│   ├── css/
│   ├── images/
│   ├── uploaded/
│   └── feedback/
├── templates/                 # HTML templates
│   ├── index.html
│   ├── result.html
│   ├── chat.html
│   └── ...
├── tools/                     # Utility scripts
└── logs/                      # Application logs
```

## API Endpoints

### Public
- `GET /` - Home page
- `POST /predict` - Dự đoán bệnh từ ảnh
- `GET /chat` - Chatbot interface
- `POST /api/chat` - Chatbot API
- `POST /feedback` - Submit feedback
- `GET /shop` - Shop page
- `GET /cart` - Shopping cart
- `POST /api/order/submit` - Submit order
- `POST /api/payment/create` - Create payment transaction
- `GET /payment/vnpay/callback` - VNPay callback
- `GET /payment/vnpay/ipn` - Nhận kết quả giao dịch từ máy chủ VNPay
- `GET /payment/momo/callback` - MoMo callback
- `POST /payment/momo/ipn` - MoMo IPN

### Admin
- `GET /admin/feedback` - Xem feedback images
- `POST /admin/feedback_action` - Xử lý feedback
- `GET /api/cache_stats` - Xem cache statistics
- `POST /api/clear_cache` - Clear model cache

## Payment Integration

Hệ thống hỗ trợ 3 phương thức thanh toán:
- 💵 **COD (Cash on Delivery)**: Thanh toán khi nhận hàng
- 💳 **VNPay**: Thẻ ATM, Visa, Mastercard, QR Code
- 🎀 **MoMo**: Ví điện tử MoMo

**Xem hướng dẫn chi tiết tại:** [PAYMENT_SETUP.md](PAYMENT_SETUP.md)

## Configuration

Environment variables (xem `.env.example`):
- `SECRET_KEY` - Flask secret key
- `MAX_LOADED_MODELS` - Số model tối đa trong cache
- `MIN_MODEL_CONF` - Threshold confidence
- `LOG_LEVEL` - Logging level

### Nhãn mô hình và tác vụ nền

- Đặt file `<tên model>.labels.json` cạnh từng tệp `.keras` hoặc `.h5`. Dùng danh sách nhãn theo thứ tự đầu ra của mô hình, hoặc ánh xạ tên lớp sang chỉ số bắt đầu từ 0. Các kết quả dùng danh sách dự phòng được đánh dấu là nhãn tạm. Đặt `REQUIRE_MODEL_LABELS=True` để yêu cầu file nhãn khi triển khai.
- Lịch chăm sóc nhận thời điểm ISO 8601, lưu dưới dạng UTC và dùng giờ Việt Nam cho ngày nhắc. Chạy `flask --app tomato/app.py send-care-reminders` từ tác vụ định kỳ của máy chủ để tạo thông báo khi trình duyệt đang đóng.
- Chạy `flask --app tomato/app.py expire-checkouts` định kỳ để giải phóng hàng của đơn online đã hết hạn và đủ điều kiện hủy. Giao dịch đã khởi tạo mà chưa có kết quả cuối sẽ được đánh dấu để đối soát.

## Troubleshooting

### Import Error: No module named 'PIL'
```bash
pip install Pillow
```

### Model not loading
Check logs tại `logs/app.log` và `logs/error.log`

### Out of Memory
Giảm `MAX_LOADED_MODELS` trong `.env`

## License

MIT License

---

## 🔍 Cơ chế Similarity Check

### Tổng quan

Hệ thống sử dụng **bộ lọc thông minh** để phát hiện ảnh "không phải lá cà chua" **TRƯỚC KHI** đưa vào các model dự đoán bệnh.

### Kiến trúc

```
Ảnh đầu vào
    ↓
┌─────────────────────────────────────────────┐
│ SIMILARITY CHECK (Pre-filtering)            │
│ • Sử dụng MobileNetV2 làm feature extractor │
│ • Tính 2 loại features:                     │
│   1. Histogram (màu sắc)                    │
│   2. Deep embeddings (MobileNetV2)          │
│ • So sánh với positive & negative samples   │
└─────────────────────────────────────────────┘
    ↓
  Quyết định: OK / WARNING / REJECTED
    ↓
┌─────────────────────────────────────────────┐
│ MODEL PREDICTION                            │
│ Chọn 1 trong 8 models + 5 pipelines        │
│ Output: 10 classes (9 nhóm bệnh hoặc sâu hại, 1 nhóm lá khỏe)        │
└─────────────────────────────────────────────┘
```

### Vai trò của MobileNetV2

**TẤT CẢ MODELS** đều được bảo vệ bởi **cùng 1 bộ lọc similarity check** sử dụng MobileNetV2:

| Model dự đoán | Có similarity check? |
|---------------|---------------------|
| VGG19, VGG16, ResNet50 | ✅ CÓ (MobileNetV2) |
| MobileNetV2 | ✅ CÓ (MobileNetV2) |
| InceptionV3, DenseNet, Xception, CNN | ✅ CÓ (MobileNetV2) |

### Tại sao dùng MobileNetV2 cho similarity?

- ✅ **Nhẹ & Nhanh** - Chỉ 3.5M params, ~200ms
- ✅ **Pre-trained ImageNet** - Biết 1000 classes
- ✅ **Embeddings chất lượng cao** - Phân biệt tốt objects
- ✅ **Không cần retrain** - Dùng ngay weights có sẵn

### Cơ chế tính toán

```python
# 1. Trích xuất features
hist = cv2.calcHist(img, [0,1,2], None, [8,8,8], [0,256]*3)
embedding = mobilenet_v2.predict(img)  # (1280,) normalized

# 2. So sánh với samples
pos_sim = 0.5 * hist_sim + 0.5 * deep_sim  # positive samples
neg_sim = 0.5 * hist_sim + 0.5 * deep_sim  # negative samples

# 3. Quyết định
if neg_sim >= 0.75 and pos_sim < 0.60:
    return "REJECTED - Not tomato"
elif pos_sim < 0.40 and confidence < 0.85:
    return "WARNING - Possibly not tomato"
else:
    return "OK - Continue prediction"
```

### Ví dụ thực tế

**Ảnh con chó 🐕:**
- pos_sim = 0.35 (< 0.60) → Không giống lá cà chua
- neg_sim = 0.87 (≥ 0.75) → Giống "không phải lá"
- Kết quả: **REJECTED** ❌

**Lá cà chua khỏe 🍃:**
- pos_sim = 0.92 (≥ 0.60) → Giống lá cà chua
- neg_sim = 0.15 (< 0.75) → Không giống "không phải lá"
- Kết quả: **APPROVED** ✅ → Dự đoán: "Tomato_healthy" (95%)

### Cấu hình ngưỡng

Trong file `.env`:
```env
POS_SIM_THRESH=0.60  # Ngưỡng tối thiểu cho lá cà chua
NEG_SIM_THRESH=0.75  # Ngưỡng từ chối
```

**Điều chỉnh:**
- Hệ thống từ chối quá nhiều lá thật → Giảm `POS_SIM_THRESH=0.50`
- Hệ thống chấp nhận nhiều ảnh sai → Tăng `POS_SIM_THRESH=0.70`

### FAQ

**Q: Tại sao không train models với class "Not_Tomato"?**  
A: "Not tomato" là tập vô hạn (động vật, người, đồ vật...). Similarity check nhanh, chính xác, không cần retrain.

**Q: Làm sao cải thiện độ chính xác?**  
A: 
1. Thêm nhiều ảnh vào `tomato_samples/` và `not_tomato_samples/`
2. Click "Rebuild Sample Features" trong admin panel
3. Điều chỉnh ngưỡng trong `.env`
