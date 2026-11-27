# BasicCNN_With-CIFAR-10
# Triển khai mạng CNN cơ bản trên CIFAR-10

## Tổng quan

Mạng Convolutional Neural Network (CNN) cơ bản được xây dựng và triển khai bằng PyTorch trên bộ dữ liệu CIFAR-10 nhằm thực hiện bài toán phân loại hình ảnh thành 10 lớp đối tượng.

Mô hình được xây dựng từ đầu (training from scratch), không sử dụng mô hình pretrained. Kiến trúc mạng sử dụng các lớp Convolutional, ReLU, Pooling và Fully Connected, giúp mô hình học và trích xuất các đặc trưng hình ảnh để thực hiện phân loại.

Quá trình triển khai được thực hiện trên Google Colab, sử dụng Python và PyTorch, bao gồm các bước chuẩn bị dữ liệu, xây dựng mô hình, huấn luyện, đánh giá hiệu suất và thử nghiệm dự đoán trên hình ảnh đầu vào.

## Bộ dữ liệu CIFAR-10

CIFAR-10 là bộ dữ liệu hình ảnh được sử dụng phổ biến trong các bài toán Machine Learning và Deep Learning, đặc biệt là bài toán phân loại hình ảnh.

Bộ dữ liệu bao gồm 60.000 ảnh màu RGB với kích thước 32 × 32 pixel, được chia thành 10 lớp đối tượng.

| Tập dữ liệu | Số lượng ảnh |
|---|---:|
| Training | 50.000 |
| Testing | 10.000 |
| Tổng cộng | 60.000 |

10 lớp đối tượng của CIFAR-10 bao gồm:

| STT | Class | STT | Class |
|---|---|---|---|
| 1 | airplane | 6 | frog |
| 2 | automobile | 7 | horse |
| 3 | bird | 8 | ship |
| 4 | cat | 9 | truck |
| 5 | deer | 10 | - |

Các ảnh trong bộ dữ liệu có kích thước nhỏ, chứa nhiều biến thể về góc nhìn, màu sắc, nền và hình dạng, tạo ra thách thức cho quá trình học và phân loại của mô hình.

## Tiền xử lý dữ liệu

Trước khi đưa dữ liệu vào mô hình CNN, bộ dữ liệu được xử lý nhằm đảm bảo các ảnh có định dạng phù hợp với quá trình huấn luyện.

Các bước tiền xử lý bao gồm:

- **Chuyển đổi Tensor:** Chuyển ảnh từ định dạng PIL hoặc NumPy sang Tensor để sử dụng trong PyTorch.
- **Normalization:** Chuẩn hóa giá trị pixel của ảnh nhằm hỗ trợ quá trình tối ưu mô hình và ổn định quá trình huấn luyện.
- **Data Augmentation (nếu được sử dụng):** Áp dụng các phép biến đổi ngẫu nhiên trên tập Training nhằm tăng sự đa dạng của dữ liệu và hỗ trợ khả năng tổng quát hóa.

Dữ liệu sau khi tiền xử lý được tổ chức thành các Batch thông qua DataLoader, giúp quá trình huấn luyện diễn ra hiệu quả hơn.

## Kiến trúc mạng CNN cơ bản

Mô hình CNN được xây dựng thủ công bằng PyTorch với các lớp Convolutional nhằm trích xuất đặc trưng từ hình ảnh, kết hợp với các lớp Pooling để giảm kích thước không gian của Feature Map.

Sau khi đặc trưng được trích xuất qua các tầng CNN, dữ liệu được chuyển sang các lớp Fully Connected để thực hiện phân loại thành 10 lớp đối tượng của CIFAR-10.

Luồng xử lý tổng quát của mô hình:

**Input Image → Convolution → ReLU → Pooling → Feature Extraction → Flatten → Fully Connected → Output**

Các thành phần chính của mạng:

- **Convolution Layer:** Trích xuất các đặc trưng hình ảnh như cạnh, hình dạng, cấu trúc và các đặc trưng phức tạp hơn qua từng tầng.
- **ReLU:** Hàm kích hoạt phi tuyến giúp mô hình học các biểu diễn đặc trưng phi tuyến.
- **Pooling:** Giảm kích thước Feature Map, giảm lượng tính toán và hỗ trợ mô hình giữ lại những đặc trưng quan trọng.
- **Flatten:** Chuyển Feature Map từ dạng tensor nhiều chiều thành vector.
- **Fully Connected:** Kết hợp các đặc trưng đã trích xuất để đưa ra kết quả phân loại.
- **Output Layer:** Xuất ra 10 giá trị tương ứng với 10 lớp của CIFAR-10.

## Cấu hình huấn luyện

Mô hình CNN được huấn luyện bằng cách sử dụng hàm mất mát CrossEntropyLoss và thuật toán tối ưu hóa Adam nhằm cập nhật trọng số của mạng dựa trên sai số dự đoán.

| Tham số | Giá trị |
|---|---|
| Kiến trúc | Basic CNN |
| Framework | PyTorch |
| Dataset | CIFAR-10 |
| Image Size | 32 × 32 |
| Input Channels | 3 (RGB) |
| Output Classes | 10 |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | ... |
| Batch Size | ... |
| Số Epoch | 10 |
| Phần cứng | Google Colab GPU (nếu sử dụng) |

Quá trình huấn luyện được thực hiện qua 10 Epoch. Trong mỗi Epoch, mô hình tiếp nhận các Batch dữ liệu, thực hiện Forward Propagation, tính Loss, Backpropagation và cập nhật trọng số thông qua Optimizer.

## Kết quả huấn luyện

Sau 10 Epoch huấn luyện, mô hình ghi nhận kết quả Training Accuracy và Loss như sau:

| Epoch | Training Loss | Training Accuracy |
|---:|---:|---:|
| 1 | 1.5510 | 43.14% |
| 2 | 1.1591 | 58.98% |
| 3 | 0.9813 | 66.00% |
| 4 | 0.8758 | 69.85% |
| 5 | 0.7903 | 72.66% |
| 6 | 0.7328 | 74.47% |
| 7 | 0.6720 | 76.74% |
| 8 | 0.6261 | 78.01% |
| 9 | 0.5848 | 79.56% |
| 10 | 0.5413 | 81.01% |

Qua 10 Epoch, Training Accuracy tăng từ 43.14% ở Epoch 1 lên 81.01% ở Epoch 10. Đồng thời, Training Loss giảm từ 1.5510 xuống 0.5413, cho thấy mô hình đang dần học được các đặc trưng từ dữ liệu và cải thiện khả năng dự đoán trên tập huấn luyện.

### Training Accuracy

Biểu đồ thể hiện sự thay đổi độ chính xác của mô hình trên tập Training qua các Epoch.

<p align="center">
  <img src="images/cnn_cifar10_accuracy.png" width="800">
</p>

### Training Loss

Biểu đồ thể hiện sự thay đổi giá trị Loss trong quá trình huấn luyện, phản ánh mức độ sai lệch giữa dự đoán của mô hình và nhãn thực tế.

<p align="center">
  <img src="images/cnn_cifar10_loss.png" width="800">
</p>

## Kết quả đánh giá trên tập Test

Sau khi hoàn tất quá trình huấn luyện, mô hình được đánh giá trên tập Test gồm 10.000 ảnh nhằm đo lường khả năng phân loại trên dữ liệu chưa được sử dụng để cập nhật trọng số.

Các chỉ số đánh giá tổng thể thu được như sau:

| Chỉ số | Kết quả |
|---|---:|
| Test Accuracy | 77.00% |
| Macro Precision | 77.00% |
| Macro Recall | 77.00% |
| Macro F1-score | 77.00% |
| Weighted Precision | 77.00% |
| Weighted Recall | 77.00% |
| Weighted F1-score | 77.00% |
| Test Samples | 10.000 |

Mô hình đạt Accuracy 77.00% trên tập Test. Macro F1-score và Weighted F1-score đều đạt 77.00%, cho thấy hiệu suất tổng thể của mô hình trên 10 lớp đối tượng ở mức tương đối đồng đều về các chỉ số đánh giá tổng hợp.

### Confusion Matrix

Confusion Matrix được sử dụng để đánh giá khả năng phân loại của mô hình đối với từng lớp trong CIFAR-10. Ma trận giúp xác định các lớp được phân loại chính xác và những cặp lớp mà mô hình thường nhầm lẫn với nhau.

<p align="center">
  <img src="images/cnn_cifar10_confusion_matrix.png" width="800">
</p>

### Đánh giá theo từng lớp

Mô hình được đánh giá chi tiết trên 10 lớp đối tượng thông qua Precision, Recall và F1-score.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| airplane | 0.81 | 0.79 | 0.80 | 1,000 |
| automobile | 0.88 | 0.88 | 0.88 | 1,000 |
| bird | 0.68 | 0.65 | 0.66 | 1,000 |
| cat | 0.57 | 0.66 | 0.61 | 1,000 |
| deer | 0.77 | 0.68 | 0.72 | 1,000 |
| dog | 0.69 | 0.63 | 0.66 | 1,000 |
| frog | 0.78 | 0.86 | 0.82 | 1,000 |
| horse | 0.84 | 0.77 | 0.80 | 1,000 |
| ship | 0.80 | 0.92 | 0.86 | 1,000 |
| truck | 0.85 | 0.84 | 0.85 | 1,000 |
| **Accuracy** | | | **0.77** | **10,000** |
| **Macro Average** | **0.77** | **0.77** | **0.77** | **10,000** |
| **Weighted Average** | **0.77** | **0.77** | **0.77** | **10,000** |

## Nhận xét và phân tích kết quả

### Khả năng học của mô hình

Qua 10 Epoch huấn luyện, Training Accuracy tăng từ 43.14% lên 81.01%, đồng thời Training Loss giảm từ 1.5510 xuống 0.5413.

Điều này cho thấy mô hình CNN đã học được các đặc trưng từ dữ liệu CIFAR-10 và cải thiện khả năng phân loại qua từng Epoch. Các tầng Convolutional giúp mô hình dần trích xuất những đặc trưng hình ảnh từ đơn giản đến phức tạp hơn, phục vụ quá trình nhận diện các lớp đối tượng.

### Hiệu suất phân loại tổng thể

Mô hình đạt Test Accuracy 77.00%, Macro F1-score 77.00% và Weighted F1-score 77.00%.

Kết quả cho thấy mô hình có khả năng phân loại tương đối tốt trên bộ dữ liệu CIFAR-10. Tuy nhiên, hiệu suất phân loại vẫn khác nhau giữa các lớp đối tượng, phản ánh sự khác biệt về đặc trưng hình ảnh và mức độ khó của từng lớp.

### Phân tích các lớp phân loại tốt

Một số lớp đạt F1-score cao:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| automobile | 0.88 | 0.88 | 0.88 |
| ship | 0.80 | 0.92 | 0.86 |
| truck | 0.85 | 0.84 | 0.85 |
| frog | 0.78 | 0.86 | 0.82 |
| airplane | 0.81 | 0.79 | 0.80 |
| horse | 0.84 | 0.77 | 0.80 |

Trong đó, lớp automobile đạt F1-score 0.88, lớp ship đạt 0.86 và lớp truck đạt 0.85. Lớp ship có Recall 0.92, cho thấy mô hình nhận diện được phần lớn các mẫu thuộc lớp này trong tập Test.

Các kết quả này cho thấy mô hình có khả năng nhận diện tương đối tốt một số đối tượng có đặc trưng hình ảnh nổi bật hoặc có cấu trúc đặc trưng dễ khai thác thông qua các tầng Convolutional.

### Phân tích các lớp phân loại còn hạn chế

Một số lớp có F1-score thấp hơn:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| cat | 0.57 | 0.66 | 0.61 |
| bird | 0.68 | 0.65 | 0.66 |
| dog | 0.69 | 0.63 | 0.66 |
| deer | 0.77 | 0.68 | 0.72 |

Trong đó, lớp cat đạt F1-score 0.61, thấp nhất trong 10 lớp của mô hình. Điều này có thể liên quan đến sự đa dạng về hình dạng, màu sắc, tư thế, nền và góc nhìn của các đối tượng trong ảnh.

Ngoài ra, một số lớp như cat, dog, bird và deer có thể chứa những đặc trưng hình ảnh tương đồng hoặc khó phân biệt khi hình ảnh có kích thước nhỏ, dẫn đến các trường hợp dự đoán nhầm.

### Hướng cải thiện

Để nâng cao hiệu suất mô hình trong các thử nghiệm tiếp theo, có thể xem xét:

- Tăng số Epoch huấn luyện và theo dõi hiệu suất trên tập Validation.
- Áp dụng Data Augmentation phù hợp nhằm tăng sự đa dạng của dữ liệu.
- Điều chỉnh Learning Rate, Batch Size và các siêu tham số khác.
- Tăng độ sâu hoặc số lượng Channel của mô hình CNN.
- Áp dụng các kỹ thuật Regularization như Dropout hoặc Weight Decay.
- Thử nghiệm các kiến trúc CNN hiện đại hơn nhằm cải thiện khả năng trích xuất đặc trưng.

## Kết luận

Việc triển khai mạng CNN cơ bản trên bộ dữ liệu CIFAR-10 đã hoàn thành quá trình xây dựng mô hình, huấn luyện và đánh giá hiệu suất trên tập Test.

Mô hình đạt Training Accuracy 81.01% sau 10 Epoch và Test Accuracy 77.00%, với Macro F1-score 77.00%. Kết quả cho thấy mạng CNN cơ bản có khả năng học các đặc trưng hình ảnh và thực hiện phân loại 10 lớp đối tượng của CIFAR-10 tương đối hiệu quả.

Thông qua thực nghiệm, các thành phần của mạng CNN như Convolution, ReLU, Pooling và Fully Connected được vận dụng trong quá trình xây dựng mô hình phân loại ảnh. Đồng thời, các chỉ số đánh giá giúp phân tích hiệu suất và xác định những lớp đối tượng mà mô hình còn gặp khó khăn.

Mô hình CNN cơ bản đóng vai trò là mô hình nền tảng để tiếp tục nghiên cứu, triển khai và so sánh với các kiến trúc Deep Learning hiện đại hơn, chẳng hạn như Vision Transformer trên bộ dữ liệu CIFAR-100.
