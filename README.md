# Phát hiện khẩu trang trong ảnh

Giải nén và mở Terminal trong thư mục chứa app.py. Dùng Python 3.11 hoặc 3.12, nên tạo môi trường ảo riêng.

## Chạy ngay trên CPU

    python -m pip install -r requirements.txt
    python app.py

Mở http://127.0.0.1:8501 trên cùng máy. Chọn ảnh, nhấn **Phân tích ảnh**. M (xanh) là with_mask, N (đỏ) là without_mask. Số cạnh nhãn là điểm mô hình. Chọn **Tải ảnh kết quả** để lưu. Ctrl+C để dừng. Có thể dùng ảnh trong samples. Trọng số best.pt đã kèm theo. Ứng dụng chỉ lắng nghe trên máy cục bộ. Không dùng để ra quyết định về cá nhân.

## Tái lập thí nghiệm

Tải [MaskFaceDataset.zip](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view?usp=sharing) vào thư mục này, giữ nguyên ZIP. MD5 của bản đã dùng là 64b8f1d3036f3445557a8619f0400f6e. Chạy trong một bản sao của dự án để giữ nguyên trọng số và kết quả gốc.

    python prepare.py MaskFaceDataset.zip
    python model.py > train.log
    python evaluate.py

Muốn đánh giá trọng số kèm sẵn thì bỏ qua lệnh thứ hai. Tập train/val/test lưu trong split.json, tọa độ xyxy theo ảnh cache cạnh dài 384 px, 0 = with_mask, 1 = without_mask. Mỗi dòng train.log gồm epoch, loss train, loss val và giây. Sai số có thể thay đổi theo thư viện, phần cứng và phép tính song song.

val.json và test.json chứa các dòng [mã ảnh, danh sách nhãn, danh sách dự đoán]. Dự đoán gồm [x1,y1,x2,y2,lớp,điểm] từ ngưỡng 0,03. metrics.json chứa ngưỡng được chọn và kết quả hai lớp. AP tính theo 101 mức recall với phép ghép tham lam theo điểm, giới hạn 100 hộp/ảnh. Chỉ so sánh trực tiếp với phép đo cùng quy trình.

Ảnh thử lấy từ tập test, chưa dùng để cập nhật trọng số. Ảnh ngoài bộ dữ liệu có thể khác đáng kể. Mô hình không có lớp đeo sai hoặc lớp chưa xác định.

Chạy thêm `python examples.py` để tạo lại ba cặp ảnh minh họa sau đánh giá. Lệnh `python smoke.py` khởi động máy chủ tạm thời và đối chiếu ba ảnh trả về với kết quả mẫu, cần cổng 8501 còn trống. Mô hình chọn epoch 37/40. Phiên bản thử nghiệm dùng Python 3.12, PyTorch 2.8.0 CPU, OpenCV 4.12.0, NumPy 2.3.5. Tệp requirements dùng NumPy 2.2.6 để phù hợp ràng buộc cài đặt OpenCV qua pip.
