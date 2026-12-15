# Phân loại bình luận tiếng Việt với hai mô hình AI

Ứng dụng cung cấp hai mô hình mã nguồn mở để bạn nhập cùng một bình luận và xem nhận định riêng của từng mô hình. Cả hai chạy cục bộ trên máy:

- **Qwen3-4B-ViHSD** (`vominhmanh/qwen3-4b-vihsd`): phân tích ngữ cảnh và trả về nhãn, giải thích cùng bằng chứng.
- **ViSoBERT-v2** (`nd-khoa/vihsd-uit-visobert-v2`): phân loại theo ba lớp CLEAN, OFFENSIVE, HATE và trả về xác suất lớp.

Hai mô hình được tải từ Hugging Face và lưu trong cache cục bộ; nội dung nhập vào không được gửi tới dịch vụ AI bên ngoài. ViSoBERT-v2 được chọn thay cho PhoBERT vì có nhãn đầu ra và tài liệu rõ ràng; model này có giấy phép MIT.

## Cài đặt và khởi động

- Python 3.10 trở lên.
- RAM 16 GB khuyến nghị.
- Khoảng 10 GB dung lượng trống để tải Qwen3-4B và ViSoBERT-v2.
- Qwen dùng NVIDIA GPU với lượng tử hóa 4-bit nếu CUDA khả dụng; nếu không, model tự chạy CPU (có thể chậm).
- Cài CUDA-enabled PyTorch và bitsandbytes theo `requirements.txt`; cần NVIDIA GPU có khoảng 4 GB VRAM trở lên để thử chế độ 4-bit.
- Trên RTX 4060 Laptop GPU của máy thử, Qwen mất khoảng 44 giây ở lần chạy đầu và 12 giây ở lần tiếp theo; tốc độ thực tế thay đổi theo GPU/CPU và tình trạng máy.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Khởi động server:

```powershell
npm start
```

Mở `http://127.0.0.1:3000`. Model được tải tự động từ Hugging Face khi cần thiết, lần đầu có thể mất một lúc.

## Chạy từng mô hình riêng

1. Mở `http://127.0.0.1:3000/qwen.html`, nhập bình luận và bấm **Phân tích bằng Qwen** để xem kết quả riêng của Qwen.
2. Mở `http://127.0.0.1:3000/visobert.html`, nhập cùng bình luận và bấm **Phân loại và kiểm tra ngữ cảnh**. Kết quả gốc ViSoBERT được hiển thị riêng. Nếu ViSoBERT dự đoán CLEAN, ứng dụng tự gọi Qwen để kiểm tra ngữ cảnh; đây là bước đối chiếu bổ sung, không thay thế hay gộp vào nhãn gốc ViSoBERT.
3. So sánh nhãn gốc của hai mô hình, không dùng kết quả đối chiếu Qwen trên trang ViSoBERT thay cho kết quả riêng của ViSoBERT. Có thể mở hai trang ở hai tab và nhập cùng một nội dung.

Lưu ý: hiện tại Qwen được gọi tự động cho dự đoán CLEAN của ViSoBERT; giao diện chưa có nút tắt bước đối chiếu này.

## So sánh tỷ lệ phân loại đúng

Chưa có tỷ lệ thành công chung được đo cho hai mô hình trong dự án. Không thể suy ra tỷ lệ phân loại đúng từ một vài câu thử nghiệm hoặc từ phần trăm độ tin cậy của ViSoBERT. Muốn so sánh công bằng, hãy dùng cùng một tập bình luận tiếng Việt đã được gán nhãn đúng bởi con người:

| Mô hình | Số câu kiểm thử | Số câu phân loại đúng | Tỷ lệ đúng |
|---|---:|---:|---:|
| Qwen3-4B-ViHSD | Chưa đo | Chưa đo | Chưa đo |
| ViSoBERT-v2 | Chưa đo | Chưa đo | Chưa đo |

Tính cho từng mô hình:

```text
Tỷ lệ phân loại đúng (%) = số câu có nhãn dự đoán trùng nhãn chuẩn / tổng số câu kiểm thử × 100
```

Cho mỗi câu trong tập kiểm thử, chạy riêng từng model và ghi lại nhãn gốc dự đoán cùng nhãn chuẩn. Dùng cùng tập câu và cùng cách quy đổi nhãn khi tính cho cả hai. Nên có đủ câu an toàn, khiếm nhã/xúc phạm và lăng mạ; nếu dữ liệu lệch nhiều về một lớp, hãy báo thêm precision, recall và F1 cho lớp xúc phạm thay vì chỉ dựa vào độ chính xác tổng thể. Không đưa kết quả Qwen đối chiếu tự động vào điểm của ViSoBERT.

### Bộ câu thử có sẵn

Tệp [`test_comments_vi.csv`](./test_comments_vi.csv) có 36 câu tổng hợp, chia đều 12 câu cho mỗi nhãn `CLEAN`, `OFFENSIVE` và `HATE`. Bộ câu có ví dụ dùng emoji/ký hiệu theo nghĩa đen, dùng để mỉa mai hoặc hạ thấp, cách nói gián tiếp, cùng các câu đối chứng có từ/ký hiệu tương tự nhưng ngữ cảnh trung tính. Cột `reason` giải thích nhãn chuẩn để tiện rà soát.

Đây là bộ khởi đầu để thử nghiệm, không bảo đảm bao quát mọi tiếng lóng hoặc đại diện cho bình luận thực tế. Hãy xem lại nhãn chuẩn và bổ sung các câu mới trước khi dùng để báo cáo tỷ lệ đúng chính thức. Chạy từng câu qua mỗi trang riêng, ghi lại dự đoán của từng model rồi áp dụng công thức phía trên.

### Chạy tự động trên file CSV

Giữ server đang chạy trong một terminal, rồi mở terminal thứ hai tại thư mục dự án và chạy:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py test_comments_vi.csv
```

Chương trình gọi trực tiếp API từng model độc lập trên cùng các câu, in tỷ lệ đúng tổng thể/theo từng nhãn, thời gian trung bình, trung vị, nhanh nhất/chậm nhất và thời gian trung bình từ câu thứ hai trở đi; thời gian từng câu được lưu vào `evaluation_results.csv`. Thời gian đo là từ lúc gửi request tới khi nhận kết quả, nên lần đầu có thể gồm thời gian nạp model nếu model chưa được tải vào bộ nhớ. Kết quả Qwen tự động đối chiếu trên trang ViSoBERT không được tính thay cho dự đoán gốc của ViSoBERT. Có thể chọn file kết quả khác bằng `--output`, ví dụ:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py test_comments_vi.csv --output ket_qua.csv
```

Mỗi câu được gửi tới cả hai model; lần đầu tải model và chạy đủ 36 câu có thể mất vài phút, đặc biệt với Qwen. Nếu một lần gọi API lỗi, lỗi được ghi vào file kết quả và tính là chưa phân loại đúng trong tỷ lệ tổng thể. CSV đầu vào cần có các cột `text` và `label`; `id` là tùy chọn. Nhãn chuẩn hỗ trợ: `CLEAN`, `OFFENSIVE`, `HATE`.

Kết quả chạy trên bộ 36 câu tổng hợp đi kèm:

| Mô hình | CLEAN | OFFENSIVE | HATE | Tổng |
|---|---:|---:|---:|---:|
| Qwen3-4B-ViHSD | 12/12 (100%) | 9/12 (75%) | 11/12 (91.67%) | 32/36 (88.89%) |
| ViSoBERT-v2 | 12/12 (100%) | 2/12 (16.67%) | 5/12 (41.67%) | 19/36 (52.78%) |

Trong lần chạy đo hiệu suất trên máy phát triển, Qwen trung bình mất 3.03 giây/câu (3.02 giây từ câu thứ hai); ViSoBERT trung bình mất 0.08 giây/câu (0.03 giây từ câu thứ hai). Qwen đã được tải trước khi chạy; request đầu tiên của ViSoBERT mất 1.74 giây do nạp model, nên thời gian thực tế thay đổi tùy model đã được khởi động chưa và cấu hình máy.

Đây chỉ là kết quả trên tập nhỏ do dự án tự tạo, nhãn OFFENSIVE/HATE có thể phụ thuộc cách diễn giải; không đại diện cho tỷ lệ chính xác hoặc hiệu suất trên mọi máy và mọi bình luận thực tế. Hãy xem chi tiết dự đoán và thời gian từng câu trong `evaluation_results.csv`, đồng thời rà soát các dòng sai trước khi kết luận.

## Kiểm thử

```powershell
npm test
```

## Giới hạn

Đây là hai mô hình đã được huấn luyện/tinh chỉnh trên bộ dữ liệu kiểm duyệt, không phải mô hình đã được huấn luyện trên mọi câu tiếng Việt. Với ViSoBERT, ứng dụng chỉ diễn giải `44` thành `tự tử` khi cấu trúc câu cho thấy lời đề nghị hướng tới người nghe; mã số và câu thảo luận trung tính được giữ nguyên. Vì checkpoint ViSoBERT vẫn có thể gắn CLEAN cho câu đã giải nghĩa, ứng dụng giữ nhãn gốc riêng và hiển thị cảnh báo ngữ cảnh có giải thích; Qwen cũng được hướng dẫn nhận biết cách viết này và phân biệt với thảo luận trung tính. Các dự đoán CLEAN khác trên trang ViSoBERT tiếp tục được Qwen kiểm tra lần hai. Bước kiểm tra này có thể chậm; nếu Qwen lỗi, cảnh báo ngữ cảnh đã nhận diện vẫn được giữ, nếu có. Nhãn ViHSD không trùng hoàn toàn với “an toàn/khiếm nhã/lăng mạ”. Qwen thử lại một lần nếu đầu ra không đúng cấu trúc; nếu vẫn không hợp lệ, ứng dụng báo lỗi thay vì đoán nhãn. Kết quả không thay thế đánh giá của con người.

## Mã nguồn và model

- Qwen3-4B-ViHSD: https://huggingface.co/vominhmanh/qwen3-4b-vihsd (model card ghi giấy phép Apache-2.0, dữ liệu ViHSD-explainable).
- ViSoBERT-v2: https://huggingface.co/nd-khoa/vihsd-uit-visobert-v2 (MIT; nhãn và đánh giá được mô tả trong model card).
