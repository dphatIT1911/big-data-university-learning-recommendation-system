# University Learning Recommendation System

**Hệ thống gợi ý tài nguyên học tập cá nhân hóa trong môi trường đại học**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache_Spark-E25A1C?logo=apachespark&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-FF3621?logo=databricks&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaRank-228B22)

## 1. Tổng quan dự án

Dự án xây dựng hệ thống gợi ý tài nguyên học tập cá nhân hóa trong môi trường đại học, khai thác dữ liệu lịch sử tương tác giữa sinh viên và tài nguyên học tập trên nền tảng trực tuyến.

Hệ thống sử dụng dữ liệu phản hồi ẩn (Implicit Feedback), hành vi cá nhân, đặc trưng thời gian, tín hiệu lọc cộng tác và siêu dữ liệu học liệu để dự đoán và xếp hạng danh sách Top-K tài nguyên mà sinh viên có khả năng tương tác trong tương lai.

Phương pháp đề xuất sử dụng kiến trúc gợi ý lai nhiều giai đoạn kết hợp LightGBM LambdaRank, được phát triển và tối ưu thông qua quá trình thực nghiệm có kiểm soát.

## 2. Mục tiêu nghiên cứu

- Xử lý dữ liệu tương tác học tập quy mô lớn với hơn 10 triệu bản ghi dữ liệu gốc.
- Khai thác toàn bộ lịch sử tương tác hợp lệ của sinh viên.
- Xây dựng và so sánh các phương pháp gợi ý từ cơ bản đến nâng cao.
- Kết hợp đặc trưng hành vi, thời gian, cộng tác và metadata.
- Tối ưu chất lượng gợi ý bằng Learning to Rank.
- Kiểm soát rò rỉ dữ liệu theo thời gian.
- Đánh giá mô hình trên tập kiểm tra độc lập (Sealed Test).

## 3. Dữ liệu sử dụng

### Open University Learning Analytics Dataset (OULAD)

| Thông tin | Quy mô dữ liệu gốc |
|---|---:|
| Hồ sơ sinh viên theo học phần | 32.593 |
| Học phần | 7 |
| Lần mở học phần | 22 |
| Tài nguyên VLE | 6.364 |
| Bản ghi tương tác | 10.655.280 |
| Bảng dữ liệu | 7 |

Các bảng dữ liệu:

- `courses`: Thông tin học phần.
- `studentInfo`: Thông tin sinh viên.
- `studentRegistration`: Lịch sử đăng ký học phần.
- `assessments`: Thông tin bài đánh giá.
- `studentAssessment`: Kết quả đánh giá.
- `vle`: Siêu dữ liệu tài nguyên học tập.
- `studentVle`: Lịch sử tương tác sinh viên – tài nguyên.

### MOOCCube

Được sử dụng trong các thực nghiệm khảo sát khả năng mở rộng phương pháp sang bộ dữ liệu giáo dục khác. Kết quả khảo sát không được gộp vào kết quả đánh giá cuối cùng trên OULAD.

## 4. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Raw Educational Data] --> B[Data Engineering]
    B --> C[History-Based Dataset]
    C --> D[Temporal Data Split]
    D --> E[Candidate Generation]
    E --> F[Feature Engineering]
    F --> G[LightGBM LambdaRank]
    G --> H[Repeat + Novel]
    G --> I[Novel Recommendation]
    H --> J[Top-K Evaluation]
    I --> J
```

Hệ thống được xây dựng theo các giai đoạn chính:

| Giai đoạn | Chức năng |
|---|---|
| Data Engineering | Làm sạch và chuẩn hóa dữ liệu |
| History-Based Dataset | Xây dựng lịch sử tương tác hợp lệ |
| Candidate Generation | Tạo tập tài nguyên ứng viên |
| Feature Engineering | Xây dựng đặc trưng hành vi, cộng tác, thời gian và metadata |
| Learning to Rank | Học cách xếp hạng tài nguyên |
| Top-K Recommendation | Sinh danh sách tài nguyên đề xuất |
| Evaluation | Đánh giá và so sánh hiệu quả mô hình |

## 5. Các phương pháp được nghiên cứu

| Phương pháp | Mô tả |
|---|---|
| Random | Gợi ý ngẫu nhiên |
| Popularity | Gợi ý theo độ phổ biến |
| Weighted Popularity | Gợi ý theo độ phổ biến có trọng số |
| Item-KNN | Gợi ý dựa trên tài nguyên tương đồng |
| Implicit ALS | Phân rã ma trận phản hồi ẩn |
| BPR | Học xếp hạng cá nhân hóa |
| SVD | Khai thác biểu diễn tiềm ẩn |
| Temporal Decay | Tăng mức độ ưu tiên cho tương tác gần đây |
| Personalized | Gợi ý dựa trên lịch sử cá nhân |
| Recent CF | Lọc cộng tác từ lịch sử gần đây |
| Block Transition | Khai thác quan hệ chuyển tiếp tài nguyên |
| LightGBM LambdaRank | Kết hợp đặc trưng và học xếp hạng |

Các phương pháp được đánh giá thực nghiệm trước khi lựa chọn thành phần phù hợp cho mô hình cuối cùng.

## 6. Phương pháp đề xuất – TemporalMetadata

TemporalMetadata là mô hình gợi ý lai kết hợp Learning to Rank, đặc trưng thời gian, hành vi cá nhân và siêu dữ liệu học tập.

### Quá trình phát triển

```mermaid
flowchart LR
    A[Baseline Models] --> B[Core V1]
    B --> C[Core V2]
    C --> D[CoreLite]
    D --> E[TemporalMetadata]
    E --> F[Sealed Test]
```

- **Core V1:** Xây dựng mô hình học xếp hạng từ các đặc trưng nền tảng.
- **Core V2:** Mở rộng tín hiệu cộng tác và đặc trưng gợi ý.
- **CoreLite:** Lựa chọn các thành phần có đóng góp tích cực thông qua Ablation Study.
- **TemporalMetadata:** Tối ưu đặc trưng thời gian ngắn hạn, xu hướng tương tác và metadata.

### Cấu hình mô hình

Hệ thống nghiên cứu hai hướng gợi ý:

- **Repeat + Novel:** Gợi ý cả tài nguyên đã từng tương tác và tài nguyên mới.
- **Novel:** Chỉ gợi ý tài nguyên chưa từng được sinh viên tương tác.

| Thành phần | Repeat + Novel | Novel |
|---|:---:|:---:|
| Popularity | ✓ | ✓ |
| Temporal Decay | ✓ | ✓ |
| Personalized | ✓ | ✓ |
| Đặc trưng hành vi | ✓ | ✓ |
| Xu hướng tương tác | ✓ | ✓ |
| Educational Metadata | ✓ | ✓ |
| SVD | — | ✓ |
| Recent CF | — | ✓ |
| Block Transition | — | ✓ |
| LightGBM LambdaRank | ✓ | ✓ |

## 7. Quy trình thực nghiệm

| Giai đoạn | Nội dung |
|---|---|
| P0 | Khảo sát dữ liệu và giao thức đánh giá |
| P1 | Tiền xử lý và xây dựng dữ liệu History-Based |
| P2 | Xây dựng và đánh giá các mô hình cơ sở |
| P3 | Phát triển mô hình nâng cao và Learning to Rank |
| P4 | Tối ưu đặc trưng, mô hình và Ablation Study |
| P5 | Đánh giá cấu hình cuối cùng trên Sealed Test |

Các cấu hình mô hình được lựa chọn trên tập Validation trước khi đánh giá trên tập Test độc lập.

## 8. Kết quả thực nghiệm

### 8.1. Các chỉ số đánh giá

- **Precision@K:** Tỷ lệ tài nguyên gợi ý trùng với tương tác thực tế.
- **Recall@K:** Khả năng tìm lại các tài nguyên sinh viên thực sự tương tác.
- **NDCG@K:** Chất lượng xếp hạng của danh sách gợi ý.

Trong đó, K là số lượng tài nguyên được đề xuất.

### 8.2. Kết quả mô hình cuối cùng trên OULAD – Sealed Test

Giao thức Repeat + Novel.

| Top-K | Precision | Recall | NDCG |
|:---:|---:|---:|---:|
| Top-5 | **82,43%** | 23,78% | **88,95%** |
| Top-10 | 68,62% | 34,27% | 80,41% |
| Top-20 | 54,57% | **48,73%** | 73,79% |

### 8.3. So sánh các mô hình tại Top-20

| Mô hình | Precision@20 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|
| Random | 10,81% | 8,46% | 11,65% |
| Popularity | 30,00% | 27,68% | 47,49% |
| Weighted Popularity | 37,19% | 32,98% | 52,03% |
| Decay1 | 50,76% | 45,37% | 68,79% |
| LambdaRank cơ sở | 52,32% | 47,21% | 71,58% |
| LambdaRank mở rộng | 53,93% | 48,53% | 73,32% |
| LambdaRank chọn lọc | 54,29% | 48,50% | 73,45% |
| **TemporalMetadata** | **54,57%** | **48,73%** | **73,79%** |

### 8.4. Mức cải thiện của mô hình đề xuất

Bảng dưới đây thể hiện tỷ lệ cải thiện tương đối của TemporalMetadata so với từng mô hình đối chứng tại Top-20.

| So với mô hình | Precision@20 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|
| Random | +404,81% | +476,00% | +533,39% |
| Popularity | +81,90% | +76,05% | +55,38% |
| Weighted Popularity | +46,73% | +47,76% | +41,82% |
| Decay1 | +7,51% | +7,41% | +7,27% |
| LambdaRank cơ sở | +4,30% | +3,22% | +3,09% |
| LambdaRank mở rộng | +1,19% | +0,41% | +0,64% |
| LambdaRank chọn lọc | +0,52% | +0,47% | +0,46% |

Tỷ lệ cải thiện được tính bằng chênh lệch giữa kết quả mô hình đề xuất và mô hình đối chứng, chia cho kết quả mô hình đối chứng.

### 8.5. Mức tăng giảm qua từng giai đoạn

| Giai đoạn cải tiến | Precision@20 | Recall@20 | NDCG@20 |
|---|---:|---:|---:|
| Random → Popularity | +177,52% | +227,19% | +307,64% |
| Popularity → Weighted Popularity | +23,97% | +19,15% | +9,56% |
| Weighted Popularity → Decay1 | +36,49% | +37,57% | +32,21% |
| Decay1 → LambdaRank cơ sở | +3,07% | +4,06% | +4,06% |
| LambdaRank cơ sở → LambdaRank mở rộng | +3,08% | +2,80% | +2,43% |
| LambdaRank mở rộng → LambdaRank chọn lọc | +0,67% | -0,06% | +0,18% |
| LambdaRank chọn lọc → TemporalMetadata | +0,52% | +0,47% | +0,46% |

### 8.6. Phân tích sự thay đổi theo K

| Thay đổi | Precision | Recall | NDCG |
|---|---:|---:|---:|
| Top-5 → Top-10 | -16,75% | +44,11% | -9,60% |
| Top-10 → Top-20 | -20,48% | +42,19% | -8,23% |
| Top-5 → Top-20 | -33,80% | +104,92% | -17,04% |

Khi tăng số lượng tài nguyên gợi ý, Recall tăng do hệ thống có khả năng tìm lại nhiều tài nguyên phù hợp hơn. Tuy nhiên, Precision và NDCG giảm cho thấy các tài nguyên ở vị trí thấp hơn có mức độ phù hợp kém hơn.

### 8.7. Kết quả nổi bật

- Đạt **82,43% Precision@5** và **88,95% NDCG@5**.
- Tăng **81,90% Precision@20** so với Popularity.
- Tăng **76,05% Recall@20** so với Popularity.
- Tăng **55,38% NDCG@20** so với Popularity.
- Tăng **7,27% NDCG@20** so với mô hình thời gian Decay1.
- Tăng **3,09% NDCG@20** so với LambdaRank cơ sở.
- TemporalMetadata đạt kết quả cao nhất trong các cấu hình được so sánh tại Top-20.

### 8.8. Nhận xét kết quả

Kết quả thực nghiệm cho thấy độ phổ biến của tài nguyên là một tín hiệu quan trọng, nhưng việc bổ sung yếu tố thời gian mang lại mức cải thiện đáng kể so với các mô hình phổ biến truyền thống.

Mô hình LightGBM LambdaRank tiếp tục nâng cao chất lượng gợi ý nhờ khả năng học kết hợp nhiều nguồn đặc trưng. Việc mở rộng tín hiệu cộng tác và lựa chọn thành phần giúp tăng chất lượng xếp hạng, mặc dù không phải tất cả đặc trưng đều cải thiện đồng thời mọi chỉ số.

TemporalMetadata tiếp tục cải thiện kết quả sau khi tối ưu các đặc trưng thời gian và metadata, đạt kết quả cao nhất trong các cấu hình được so sánh.

Các kết quả phản ánh khả năng dự đoán tương tác và xếp hạng tài nguyên, không trực tiếp khẳng định sự cải thiện điểm số của sinh viên.

## 9. Công nghệ sử dụng

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| Apache Spark / PySpark | Xử lý và phân tích dữ liệu lớn |
| Databricks | Môi trường xử lý dữ liệu |
| Kaggle | Môi trường thực nghiệm mô hình |
| Pandas / NumPy | Xử lý và phân tích dữ liệu |
| SciPy / Scikit-learn | Tính toán và xây dựng mô hình |
| LightGBM | Huấn luyện mô hình học xếp hạng |
| Matplotlib | Trực quan hóa kết quả |
| Git / GitHub | Quản lý mã nguồn |

## 10. Cấu trúc repository

```text
big-data-university-learning-recommendation-system/
├── 00_Setup/
├── 01_Data_Engineering/
│   ├── Bronze/
│   ├── Silver/
│   └── Gold/
├── 02_Data_Analysis/
│   ├── EDA/
│   └── Protocol_Audit/
├── 03_Baseline_Models/
├── 04_Advanced_Models/
├── 05_Model_Optimization/
├── 06_Final_Evaluation/
├── 07_Results/
│   ├── Tables/
│   └── Figures/
├── 08_Documentation/
└── README.md
```

## 11. Hướng dẫn thực nghiệm

```bash
git clone https://github.com/dphatIT1911/big-data-university-learning-recommendation-system.git

cd big-data-university-learning-recommendation-system
```
