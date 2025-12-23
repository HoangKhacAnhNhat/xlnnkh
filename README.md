**Nhóm: Đề tài nhận diện ngôn ngữ ký hiệu**

| Thành Viên |
| --- |
| Hoàng Khắc Anh Nhật | 0203767 |
| Trần Đoàn Quang Vũ | 0088667 |

**CHƯƠNG 1. GIỚI THIỆU VỀ NHẬN DIỆN NGÔN NGỮ KÝ HIỆU**

Chương đầu giới thiệu tổng quan về ngôn ngữ ký hiệu, nhấn mạnh vai trò quan trọng của nó trong giao tiếp và hòa nhập xã hội của cộng đồng người khiếm thính. Nội dung trình bày các rào cản hiện tại trong giao tiếp giữa người khiếm thính và cộng đồng, từ đó làm rõ tầm quan trọng của việc xây dựng hệ thống nhận diện ngôn ngữ ký hiệu tự động. Chương này cũng tổng quan các phương pháp truyền thống và hiện đại trong xử lý dữ liệu ký hiệu, đồng thời giới thiệu mô hình học sâu – một giải pháp phù hợp cho xử lý chuỗi cử chỉ tay. Cuối cùng, chương nêu rõ mục tiêu đề tài là phát triển một hệ thống nhận diện chính xác và có tính ứng dụng cao, góp phần thúc đẩy việc hòa nhập xã hội của người khiếm thính thông qua hỗ trợ công nghệ

1.1: Giới thiệu chung về ngôn ngữ ký hiệu

Ngôn ngữ ký hiệu là một hệ thống giao tiếp bằng tay , cử chỉ , biểu cảm khuôn mặt và chuyển động cơ thể , được sử dụng rộng rãi bởi cộng đồng người khiếm thính để truyền đạt thông tin và biểu đạt ý nghĩ . Khác với ngôn ngữ nói và viết , ngôn ngữ ký hiệu không dựa vào âm thanh mà hoàn toàn dựa vào sử dụng các yếu tố thị giác . Mỗi quốc gia sẽ có một hệ thống ngôn ngữ ký hiệu dành cho người khiếm thính khác nhau ( Ví dụ ở Mỹ có American Sign Language hay Việt Nam có Vietnamese Sign Language )

Ngôn ngữ ký hiệu đóng vai trò quan trọng trong việc xây dựng cầu nói giữa người khiếm thính và cộng đồng xã hội , góp phần tạo nên một xã hội hoà nhập .Tuy nhiên trong quá trình phát triển và tiếp xúc người bình thường sẽ có rào cản vì không có kiến thức nhận diện ngôn ngữ ký hiệu . Vậy nên , việc phát triển các hệ thống mô hình nhận diện ngôn ngữ ký hiệu bằng trí tuệ nhân tạo không chỉ mang ý nghĩa công nghệ mà còn có giá trị xã hội , giúp thu hẹp khoảng cách giao tiếp và tạo điều kiện cho người khiếm thính hoà nhập tốt hơn với cộng đồng

1.2: Tầm quan trọng của nhận diện ngôn ngữ ký hiệu

Ngôn ngữ kí hiệu không chỉ là phương tiện giao tiếp quan trọng của cộng đồng người khiếm thính mà còn là một phần không thể thiếu trong việc đảm bảo quyền được tiếp cận thông tin và tham gia xã hội của họ . Trong khi ngôn ngữ nói được sử dụng phổ biến trong các hoạt động hàng ngày như học tập , lao động , y tế và pháp luật , thì người khiếm thính thường gặp nhiều khó khăn vì không thể nghe hoặc nói như người bình thường . Việc khong thể sử dụng hoặc hiểu ngôn ngữ ký hiệu gây ra khoảng cách lớn trong giao tiếp , từ đó ảnh hưởng nghiêm trọng đến cơ hội học tập , nghề nghiệp và sự hoà nhập xã hội của bản thân người khiếm thính

Trong bối cảnh phát triển mạnh mẽ về công nghệ đặc biệt là trí tuệ nhân tạo và học sâu , các ứng dụng tự động nhận diện và phiên dịch ngôn ngữ ký hiệu đang trở thành công cụ hữu ích để phá vỡ rào cản giao tiếp .Những hệ thống không chỉ hỗ trợ người khiếm thính trong môi trường học tập hay công sở mà còn giúp nâng cao nhận thức của xã hội về tầm quan trọng của giao tiếp toàn diện và công bằng . Do đó , nghiên cứu và phát triển công nghệ nhận diện ngôn ngữ ký hiệu không chỉ là một bài toán kỹ thuật mà còn mang tính ý nghĩa nhân văn

1.3: Mục tiêu của đồ án

Mục tiêu chính của đề tài là xây dựng một hệ thống nhận diện ngôn ngữ ký hiệu sử dụng các mô hình học sâu , có khả năng chuyển đổi các cử chỉ tay thành văn bản tương ứng một cách tự động và chính xác .Đề tài tập trung vào việc áp dụng các ký thuật học sâu hiện đại trong xử lý chuỗi thời gian , đồng thời sử dụng thư viện PyTorch để phát triển mô hình linh hoạt , dễ huấn luyện và mở rộng

**Chương 2 : Cơ sở lý thuyết**

**1\. Mediapipe và keypoint**

**1.1. Hands Detection**

Hands Detection, hay còn gọi là nhận diện bàn tay, là bài toán mà chúng ta sẽ thử nghiệm trong bài này. Đầu ra của giải pháp này là một mô hình skeleton (khung xương) của bàn tay, gồm vị trí của các landmarks trên bàn tay và được nối với nhau thành một khung bàn tay hoàn chỉnh.

**1.2. Nền tảng ứng dụng**

Với ứng dụng Hands Detection, ta có thể xây dựng một mô hình skeleton tay với các điểm như sau:

![](PictureWord/h1.png)

Hình 1. Skeleton của tay gồm 21 điểm với toạ độ 3 chiều(x,y,z) quan trọng trên bàn tay

\- Nghiên cứu về ứng dụng của mình một chút, ta cần những tiêu chí gì nhỉ?

*   Yêu cầu vẽ (chắc chắn rồi), để thuận tiện tay mình nhất thì sẽ dùng ngón trỏ làm động tác để vẽ.
*   Vẽ thì chắc chắn sẽ có lúc sai, nên chúng ta cần tẩy để xóa những nét vẽ bị sai trên màn hình.
*   Nhưng nếu chúng ta cần tẩy nhanh, thì ta phải thay đổi được kích thước của tẩy. Từ đó, có thể thêm để thay đổi kích thước của nét bút nói chung.
*   Thay đổi được nét bút rồi đấy, giờ nếu muốn thay đổi màu sắc của chì vẽ nữa. Bức tranh cần nhiều màu sắc đúng không 
*   Ngoài ra, cần thêm một số động tác như: Di chuyển bàn tay tự do, xóa toàn bộ màn hình, lưu ảnh vừa vẽ...

\- Vậy là ta đã tạm liệt kê được ra một số chức năng quan trọng cho ứng dụng của mình, giờ ta cần xác định động tác để thực hiện các hành động trên. Theo như hình 6, ta có rất nhiều lựa chọn về các điểm, từ đó ta có thể xác định được rõ động tác. Giờ ta sẽ thử chọn các động tác cho từng thao tác nhé:

*   Vẽ: Như ở trên, ta có thể sử dụng ngón trỏ để ngòi bút vẽ. Động tác này yêu cầu xác định điểm số 8 đang là điểm có vị trí cao nhất trong tất cả các điểm.
*   Tẩy: Dùng động tác giống vẽ, ta sẽ sử dụng trick một chút để biến từ ngòi bút thành ngòi tẩy. Vì chiếc "bảng" của chúng ta có nền là đen, nên chiếc tẩy chỉ là việc mình đè màu đen lên các màu đã vẽ để có thể xóa.

![](PictureWord/h2.png)

Hình 2. Động tác vẽ và tẩy

*   Thay đổi kích thước: Giống như khi sử dụng điện thoại cảm ứng, ta sẽ sử dụng 2 đầu ngón cái và trỏ để xác định ra yêu cầu này. Ngoài ra, ta phải tính toán khoảng cách giữa 2 đầu ngón tay để ứng sang tỷ lệ của ngòi bút.

![](PictureWord/h3.png)

Hình 3. Động tác thay đổi kích thước

*   Thay đổi màu vẽ: Vì số lượng màu sắc rất lớn, nên ta sẽ chỉ để một số màu sắc ở trên màn hình. Còn về động tác của việc chọn này, để đơn giản hóa, ta chỉ cần chọn động tác ngón tay trỏ và ngón tay giữa cùng hướng thẳng lên, để có thể tận dụng được module có sẵn của động tác vẽ.

![](PictureWord/h4.png)

Hình 4. Động tác thay đổi màu vẽ

*   Xóa toàn bộ màn hình: Đây là một chức năng khá nhạy cảm, vì nếu lỡ tay hoặc bị detect sai là chúng ta sẽ mất hết toàn bộ bức tranh. Vì vậy, mình để động tác cụp tay xuống để tránh cả 2 trường hợp trên nhiều nhất có thể.

![](PictureWord/h5.png)

Hình 5. Động tác xóa toàn bộ màn hình

*   Di chuyển: Mình để tạm là 5 ngón tay giơ lên, vì có thể tiện dụng các chức năng khác.

**2\. Mô hình CNN**

Mô hình CNN để training và kiểm tra, mỗi hình ảnh đầu vào sẽ chuyển nó qua 1 loạt các lớp tích chập với các bộ lọc (Kernals), tổng hợp lại các lớp được kết nối đầy đủ (Full Connected) và áp dụng hàm Softmax để phân loại đối tượng có giá trị xác suất giữa 0 và 1. Hình dưới đây là toàn bộ luồng CNN để xử lý hình ảnh đầu vào và phân loại các đối tượng dựa trên giá trị.

![](PictureWord/h6.png)

**a. Lớp tích chập - Convolution Layer** Tích chập là lớp đầu tiên để trích xuất các tính năng từ hình ảnh đầu vào. Tích chập duy trì mối quan hệ giữa các pixel bằng cách tìm hiểu các tính năng hình ảnh bằng cách sử dụng các ô vương nhỏ của dữ liệu đầu vào. Nó là 1 phép toán có 2 đầu vào như ma trận hình ảnh và 1 bộ lọc hoặc hạt nhân.

![](PictureWord/h7.png)

Sự kết hợp của 1 hình ảnh với các bộ lọc khác nhau có thể thực hiện các hoạt động như phát hiện cạnh, làm mờ và làm sắc nét bằng cách áp dụng các bộ lọc. Ví dụ dưới đây cho thấy hình ảnh tích chập khác nhau sau khi áp dụng các Kernel khác nhau.

![](PictureWord/h8.png)

**b. Bước nhảy - Stride** Stride là số pixel thay đổi trên ma trận đầu vào. Khi stride là 1 thì ta di chuyển các kernel 1 pixel. Khi stride là 2 thì ta di chuyển các kernel đi 2 pixel và tiếp tục như vậy. Hình dưới là lớp tích chập hoạt động với stride là 2.

![](PictureWord/h9.png)

**c. Đường viền - Padding**

*   Đôi khi kernel không phù hợp với hình ảnh đầu vào. Ta có 2 lựa chọn:
*   Chèn thêm các số 0 vào 4 đường biên của hình ảnh (padding).
*   Cắt bớt hình ảnh tại những điểm không phù hợp với kernel.

**d. Hàm phi tuyến - ReLU**

*   ReLU viết tắt của Rectified Linear Unit, là 1 hàm phi tuyến. Với đầu ra là: ƒ(x) = max(0, x).
*   Tại sao ReLU lại quan trọng: ReLU giới thiệu tính phi tuyến trong ConvNet. Vì dữ liệu trong thế giới mà chúng ta tìm hiểu là các giá trị tuyến tính không âm.

![](PictureWord/h10.png)

**e. Lớp gộp - Pooling Layer**

*   Lớp pooling sẽ giảm bớt số lượng tham số khi hình ảnh quá lớn. Không gian pooling còn được gọi là lấy mẫu con hoặc lấy mẫu xuống làm giảm kích thước của mỗi map nhưng vẫn giữ lại thông tin quan trọng. Các pooling có thể có nhiều loại khác nhau:
*   Max Pooling
*   Average Pooling
*   Sum Pooling
*   Max pooling lấy phần tử lớn nhất từ ma trận đối tượng, hoặc lấy tổng trung bình. Tổng tất cả các phần tử trong map gọi là sum pooling

![](PictureWord/h11.png)

**3\. Mô hình RNN**

**Cho đến nay , các mô hình học sâu chủ yếu xử lý dữ liệu có độ dài cố định như dữ liệu bảng hay hình ảnh cố định kích thước .Tuy nhiên , nhiều tác vụ trong thực tế yêu cầu xử lý dữ liệu tuần tự ( sequence data) như : phân tích video , dịch máy , tạo chú thích ảnh , tổng hợp giọng nói , hay điều khiển robot .Những tác vụ này cần mô hình vừa đọc , vừa sinh ra chuỗi dữ liệu đầu ra  
RNN (Recurrent Neural Network) là một kiến trúc học sâu giúp mô hình hoá động lực học của chuỗi dữ liệu bằng các kêt nối hồi tiếp .Mặc dù nhìn có vẻ mâu thuẫn với bản chất mạng truyền thẳng , nhưng khi “ trải “RNN theo thời gian , ta thấy đó là mạng truyền thẳng với tham số được chia sẻ tại mỗi bước thời gian . Điều này cho phép RNN giữ thông tin từ các bước trước để xử lý các bước sau :**

![](PictureWord/h12.png)

**4: Mạng LSTM**

**RNN là một loại mạng nơ-ron đặc biệt thích hợp với dữ liệu chuỗi như văn bản , âm thanh hoặc chuyển động tay theo thời gian . Khác với mạng nơ-ron truyền thống ( feedforward neural networks) , RNN có khả năng duy trì trạng thái theo thời gian nhờ cơ chế lan truyền thông tin qua các bước thời gian**

**Tuy nhiên , RNN truyền thống gặp khó khăn trong việc ghi nhớ thông tin dài hạn do hiện tượng “ biến mất đạo hàm “(vanishing gradient). Để khắc phục điều này , Hochreiter và Schmidhuber đã đề xuất mô hình LSTM . LSTM sử dụng các cổng (gates) để điều khiển dòng thông tin đi qua các trạng thái ấn , từ đó cải thiện đáng kể khả năng ghi nhớ và học các phụ thuộc dài hạn**

_Mô hình LSTM_

**\- Ở state thứ t của mô hình LSTM :**

*   *   **Output: c(t), h(t) ta gọi c là cell state , h là hidden state**
    *   **Input: c(t-1), h(t-1), x(t) .Trong đó x(t) là input ở state thứ t của model .c(t-1), h(t-1) là output của layer trước**

![](PictureWord/h13.png)

  **f(t), i(t), o(t)  tương ứng với forget gate, input gate và output gate.**

*   **Forget gate:f(t)=σ(U(f) * x(t) + W(f) * h(t-1) + b(f))** 
*   **Input gate:i(t)=σ(U(i) * x(t) + W(i) * h(t-1) + b(i))** 
*   **Output gate:o(t)=σ(U(o) * x(t) + W(o) * h (t-1)+b(o))** 
*   Nhận xét: 0<f(t), i(t), o(t)<1 ; b(f), b(i), b(o) là các hệ số bias; hệ số W, U giống như trong bài RNN.
* c(t)~ ̃= tanh⁡(U(c) * x(t) + W(c) *h(t-1) + b(c)), bước này giống hệt như tính s(t) trong RNN.
* c(t) = f(t) * c(t-1) + i(t) * c(t)~  , **forget gate** quyết định xem cần lấy bao nhiêu từ cell state trước và **input gate** sẽ quyết định lấy bao nhiêu từ input của state và hidden layer của layer trước.
* h(t) = o(t) * tanh(c(t)) , **output gate** quyết định xem cần lấy bao nhiêu từ cell state để trở thành output của hidden state. Ngoài ra h(t) cũng được dùng để tính ra output y(t) cho state t.
* **Nhận xét**: h(t), c(t)~ khá giống với RNN, nên model có **short term memory**. Trong khi đó c(t) giống như một băng chuyền ở trên mô hình RNN vậy, thông tin nào cần quan trọng và dùng ở sau sẽ được gửi vào và dùng khi cần => có thể mang thông tin từ đi xa=> **long term memory**. Do đó mô hình LSTM có cả short term memory và long term memory.

![](PictureWord/h14.png)

LSTM chống vanishing gradient

![](PictureWord/h15.png)

Ta cũng áp dụng thuật toán [back propagation through time](https://nttuan8.com/bai-13-recurrent-neural-network/#Backpropagation_Through_Time_BPTT) cho LSTM tương tự như RNN.

Thành phần chính gây là vanishing gradient trong RNN là 
(∂(s(t+1))) / (∂(s(t)))=(1-s(t)^2) * W, trong đó s(t), W < 1.

Tương tự trong LSTM ta quan tâm đến 
(∂(c(t))) / (∂(c(t-1))) = f(t). Do 0 < f(t) < 1 nên về cơ bản thì LSTM vẫn bị vanishing gradient nhưng bị ít hơn so với RNN. Hơn thế nữa, khi mang thông tin trên cell state thì ít khi cần phải quên giá trị cell cũ, nên f(t) ≈ 1  => **Tránh được vanishing gradient**.

Do đó LSTM được dùng phổ biến hơn RNN cho các toán thông tin dạng chuỗi. Bài sau mình sẽ giới thiệu về ứng dụng LSTM cho image captioning.

**5: Mô hình Transformer**

*   Cơ chế **Self Attention**

self -attention chính là thành phần quan trọng nhất của transformer. Sự khác biệt là, cơ chế attention sẽ tính toán dựa trên trạng thái của decoder ở time-step hiện tại và tất cả các trạng thái ẩn của encoder. Còn self-attention có thể hiểu là attention trong một câu, khi từng thành phần trong câu sẽ tương tác với nhau. Từng token sẽ "quan sát" các tokens còn lại trong, thu thập ngữ cảnh của câu và cập nhập vector biểu diễn.

![](PictureWord/h16.png)

**Self Attention có 3 thành phần quan trọng là**

| Thành phần | Ý nghĩa |
| --- | --- |
| Query(Q) | Tôi đang tìm thông tin gì |
| Key (K) | Tôi có thông tin gì |
| Value(V) | Thông tin thực sự tôi mang theo |

![](PictureWord/h17.png)

*   *   Biểu thức tính toán

![](PictureWord/h18.png)

*   **Cơ chế Multi-Head Attention**

**Self-Attention cho phép mô hình học được mối quan hệ giữa các phần tử trong chuỗi bằng cách gán trọng số chú ý khác nhau, từ đó tập trung vào những thông tin quan trọng. Multi-Head Attention mở rộng cơ chế này bằng cách sử dụng nhiều head Self-Attention song song, giúp mô hình đồng thời học được nhiều kiểu quan hệ và đặc trưng khác nhau trong cùng một chuỗi dữ liệu.**

![](PictureWord/h19.png)

![](PictureWord/h20.png)

*   **Kiến trúc mô hình Transformer**

**Các điểm nổi bật chính của Transformer là:**

*   **Xử lý song song: Transformer xử lý đầu vào theo từng khối, không tuần tự. Điều này cho phép việc huấn luyện mô hình được thực hiện song song, giảm đáng kể thời gian cần thiết để huấn luyện mô hình.**
*   **Self-Attention: Cơ chế này giúp Transformer xác định được mối quan hệ giữa tất cả các từ trong một câu, bất kể khoảng cách giữa chúng trong văn bản, giải quyết vấn đề về phụ thuộc dài hạn.**
*   **Hiệu suất và mở rộng: Với khả năng xử lý đồng thời, Transformer tận dụng tối đa sức mạnh của phần cứng hiện đại, như GPU và TPU, để xử lý các tác vụ NLP một cách hiệu quả**

![](PictureWord/h21.png)

**Bước 1: Preprocessing (Tiền xử lý)**

*   **Tokenization: Dữ liệu đầu vào được biến đổi thành token. Ví dụ, câu "ChatGPT là gì?" sẽ được mã hoá thành 4 token \["ChatGPT, "là", "gì", "?"\].**
*   **Embedding: Biến token thành vector. Mỗi token được chuyển thành một vector.**
*   **Positional Encoding: Vì Transformer không xử lý tuần tự nên cần một cách để hiểu vị trí của từng từ trong câu. Điều này được thực hiện thông qua positional encodings, được cộng trực tiếp vào input embeddings. Các positional encodings có thể dùng các hàm sin và cos với bước sóng khác nhau để mỗi vị trí có một encoding duy nhất.**

**Bước 2 :Encoder**

*   **Multi-Head Attention: Dữ liệu đầu vào được truyền vào nhiều head để tạo một tập các vector đầu ra. Multi-head attention được thiết kế để cho phép mô hình xử lý thông tin đồng thời ở các không gian không gian (subspaces) khác nhau. Thay vì có một module attention duy nhất, mô hình có nhiều "heads", mỗi head có thể tập trung vào các phần khác nhau của đầu vào.**
*   **Positionwise Feed-forward Neural Network (FNN): Các vector đầu ra của attention head được truyền qua positionwise feed-forward neural network (mạng thần kinh chuyển tiếp theo vị trí). Mỗi head trong khối có một mạng FNN riêng, cho phép mô hình học được các biểu diễn dựa trên nhiều không gian không gian (subspaces) khác nhau của dữ liệu. Mục tiêu là tạo một lớp biểu diễn phi tuyến tính (non-linear representation) của dữ liệu đầu vào, giúp mô hình có khả năng học được các mối quan hệ phức tạp và phi tuyến tính của dữ liệu.**
*   **Add & Norm: Bao gồm hai bước Add và Norm. Bước Add thêm _residual connection_ _(kết nối dư)_ nhằm giảm vấn đề [vashing gradient](https://en.wikipedia.org/wiki/Vanishing_gradient_problem" \t "_blank) (mất độ dốc) trong các deep network (mạng sâu). Ngay sau đó, bước Norm thực hiện _layer normalization_ _(chuẩn hoá lớp)_ giúp ổn định quá trình huấn luyện và giảm số lượng giai đoạn cần thiết để huấn luyện.**

![](PictureWord/h22.png)

**Bước 3 :Decoder**

*   **Masked Multi-Head Attention: Là một biến thể của Multi-Head Attention, hoạt động tương tự Multi-Head Attention nhưng có "mask" để đảm bảo rằng các vị trí trong output chỉ có thể tập trung vào các từ trước đó mà không "nhìn thấy" các từ tiếp theo (điều này quan trọng cho quá trình dự đoán từ tiếp theo).**
*   **Multi-Head Attention: Hoạt động giống với bước Encoder.**
*   **Encode-decode Attention: Trong Encode-decode Attention, truy vấn tới từ đầu ra của lớp con Attention, còn key và value tới từ đầu ra của Encoder.**
*   **Positionwise Feed-forward Neural Network (FNN): Hoạt động giống với bước Encoder.**
*   **Add & Norm: Hoạt động giống với bước Encoder.**

**6: Hàm loss và các lý thuyết đánh giá**

**6.1: Focal loss**

**Focal Loss là một loại loss trong machine learning. Focal loss dùng để giảm độ quan trọng cho những dữ liệu thuật toán đã học tốt rồi, và tập trung học những dữ liệu khó học hơn.**

**Paper ban đầu sử dụng focal loss cho object classification. Tuy nhiên, focal loss có thể áp dụng vào những bài toán có class imbalance cao.**

**Ví dụ, xác xuất người bị ung thư trên thế giới là 198/100,000 người. Nếu chúng ta muốn tạo một machine learning model để đoán người nào bị ung thư, ta sẽ vướng phải vấn đề class imbalance. Vì dữ liệu người chuẩn đoán có bệnh ung thư (0.198%) sẽ ít hơn nhiều với người không bị bệnh ung thư (99.82%). Vì dữ liệu người không bị bệnh ung thư nhiều hơn, nên bình thường model sẽ có khuynh hướng đoán người bị ung thư là không bị bệnh.**

*   *   **Focal loss dùng để tăng độ chính xác cho những trường hợp khó dự đoán**
*   **Công thức :**
![](PictureWord/h23.png)
*   **nếu y = 1, và p(t) = 1 - p nếu y = 0**
*   **a(t): hệ số cân bằng lớp**
*   **γ: focusing parameter**

**6.2: Cross-Entropy Loss**

**Cross-Entropy Loss là hàm mất mát phổ biến nhất trong các bài toán phân loại, dùng để đo lường mức độ khác biệt giữa phân phối xác suất dự đoán của mô hình và phân phối xác suất thực của nhãn.**

*   **Entropy: H(p) = −x∑​p(x)logp(x)**
*   **Cross-Entropy: H(p,q) = −x∑​p(x)logq(x)**
*   **Cross-Entropy Loss cho phân loại nhị phân :LCE​=−[ylog(p) + (1−y)log(1−p)]**

**6.3: Các chỉ số đánh giá**

![](PictureWord/h24.png)

**Chương 3: Phương pháp đề xuất và tiến trình xử lý**

*   **Sơ đồ pipline mô hình :**

![](PictureWord/h25.png)

**Bước 1 : Chuẩn bị Data**

**Data nhóm bọn em chuẩn bị với bộ dữ liệu gồm 975 video tương ứng 15 nhãn với 15 hành động khác nhau, trung bình 1 nhãn hơn 50 video , và chia ra 3 tệp là: Train ,Test,Validation theo label để tránh tất cả video của 1 nhãn ở 1 tệp.**

*   **Biểu đồ phân bố video từng nhãn**

![](PictureWord/h26.png)

![](PictureWord/h27.png)

**Bước 2 : đưa video vào mediapipe và trích xuất keypoint lưu vào CSV**

![](PictureWord/h28.png)

**Bước 3 : Tăng cường dữ liệu**

![](PictureWord/h29.png)

**\- Chức năng: Nhằm làm đa dạng hóa bộ dữ liệu huấn luyện.**

**\- Lý thuyết ứng dụng: Bằng cách tạo ra các biến thể khác nhau từ dữ liệu gốc, mô hình có thể học được nhiều kịch bản dữ liệu hơn, giúp tăng khả năng tổng quát hóa và tránh hiện tượng quá khớp (overfitting). Trong hướng phát triển, nhóm cũng nhấn mạnh việc bổ sung thêm dữ liệu để "tăng tính đa dạng hóa cho bài toán"**

**Bước 4 : Chuẩn hoá dữ liệu**

![](PictureWord/h30.png)

**\- Chức năng:**

*   **Ổn định huấn luyện: Giúp quá trình huấn luyện mô hình diễn ra ổn định hơn và giảm số lượng giai đoạn (epochs) cần thiết để đạt tới độ chính xác mong muốn.**
*   **Đồng nhất dữ liệu: Đưa các giá trị dữ liệu về cùng một khoảng quy chuẩn, giúp các mô hình (như Transformer) dễ dàng học và ánh xạ các vector đặc trưng vào không gian chung (dmodel).**

**\- Lý thuyết ứng dụng: \* Layer Normalization: Được sử dụng trong khối Transformer (bước Add & Norm) để ổn định các lớp mạng sâu.**

*   **Linear Embedding: Hỗ trợ chuẩn hóa dữ liệu khi ánh xạ các keypoint đầu vào sang không gian đặc trưng, tạo điều kiện thuận lợi cho quá trình học của các khối Encoder.**

**Bước 5 : Xây dựng model và train**

**5.1 : Xây dựng mô hình**

*   **Bước này bọn em có thử nghiệm với nhiều mô hình khác nhau để đối chiếu kết quả và so sánh chỉ số gồm :**
    *   **Mô hình CNN**
    *   **Mô hình CNN(1D) + BiLSTM + Attention**
    *   **Mô hình Transformer**

**A Mô hình CNN**

![](PictureWord/h31.png)

**Khối 1 : Trích xuất đặc trưng mức thấp**

**Học các đặc trưng cục bộ theo thời gian ngắn như:**

*   **Chuyển động của ngón tay**
*   **Biến đổi ngắn hạn giữa các frame liên tiếp**

**Giảm nhiễm và chuẩn hoá phân phối đặc trưng**

**Khối 2 :** **Trích xuất đặc trưng mức trung**

*   **Học các mẫu chuyển động phức tạp hơn**
*   **Kết hợp thông tin từ nhiều frame liên tiếp**
*   **Phân biệt các động tác tương tự nhau**

**Khối 3:** **Trích xuất đặc trưng mức cao**

*   **Học đặc trưng ngữ nghĩa cao cấp của ký hiệu**
*   **Biểu diễn toàn bộ động tác trong chuỗi**
*   **Chuẩn bị đặc trưng cho phân loại**

**Bước 4:** **Adaptive Pooling & Classification**

*   **Chuẩn hoá đầu ra về vector có kích thước cố định**
*   **Phân loại chuỗi keypoint thành nhãn ký hiệu**

**B Mô hình CNN(1D) + BiLSTM + Attention**

![](PictureWord/h32.png)

**1 Temporal Attention Module**

*   **Gán trọng số attention theo trục thời gian**
*   **Tổng hợp chuỗi đặc trưng thành 1 vector đại diện**
*   **giúp mô hình tập trung vào các frame thể hiện động tác chính**

![](PictureWord/h33.png)

**2: CNN(1D) Module**

*   **Trích xuất đặc trưng cục bộ từ dữ liệu keypoint**
*   **CNN(1D) học mối quan hệ giữa các keypoint**
*   **Giảm nhiễu đầu vào**

**3:** **BiLSTM Module**

*   **Học quan hệ theo thời gian**
*   **Xử lý chuỗi theo cả 2 chiều: trước và sau**
*   **Dùng thêm Temporal Attention sau BiLSTM giúp chọn lọc các frame quan trọng sau khi hiểu ngữ cảnh**

**C: Mô hình Transformer**

![](PictureWord/h34.png)

**1 Positional Encoding**

**Bổ sung thông tin vị trí (thời gian) cho chuỗi dữ liệu**

**Positional Encoding giúp mô hình phân biệt động tác sớm – muộn**

![](PictureWord/h35.png)

**2:** **Transformer Model**

*   **Đầu tiên, Linear Embedding được sử dụng để ánh xạ vector keypoint đầu vào sang không gian đặc trưng có chiều , từ đó chuẩn hóa dữ liệu và tạo điều kiện thuận lợi cho quá trình học của Transformer Encoder.**
*   **Tiếp theo, Positional Encoding được thêm vào embedding nhằm bổ sung thông tin vị trí theo thời gian cho từng frame, giúp mô hình phân biệt được thứ tự và sự thay đổi động tác trong chuỗi dữ liệu.**
*   **Sau đó, Transformer Encoder Layer được định nghĩa để mô hình có thể học các mối quan hệ toàn cục giữa các frame, thông qua cơ chế Multi-Head Self-Attention, cho phép mô hình tập trung vào các đặc trưng quan trọng ở những thời điểm khác nhau trong chuỗi.**
*   **Cuối cùng, Classification Head được sử dụng để tổng hợp đặc trưng chuỗi và ánh xạ sang nhãn ký hiệu tương ứng, phục vụ cho bài toán nhận diện ngôn ngữ ký hiệu.**

**5.2: Đối chiếu và so sánh kết quả**

**\* Biểu đồ Loss giữa các mô hình**

**\- Mô hình CNN(1D) + BiLSTM + Attention**

![](PictureWord/h36.png)

**\-Mô hình CNN**

![](PictureWord/h37.png)

**\-Mô hình Transformer**

![](PictureWord/h38.png)

*   **So sánh các chỉ số đánh giá**

![](PictureWord/43.png)

![](PictureWord/44.png)

*   **So sánh hiệu năng và tham số**

| Chỉ tiêu | CNN | CNN(1D)+BiLSTM+Attention | Transformer |
| --- | --- | --- | --- |
| Tổng tham số | 690,703 | 150,736 | 163,215 |
| Thời gian xử lý 1 mẫu | 1.58 ms | 1.39 ms | 1.22 ms |
| Tốc độ | 633 FPS | 720 FPS | 817 FPS |

**5.3 Kết luận và hướng phát triển**

**\- Qua các số liệu trên ta có thể thấy được mô hình Transformer có Loss là ổn định nhất trong 3 mô hình**

**\- Về các chỉ số đánh giá độ chính xác trên từng nhãn thì mô hình transformer và CNN(1D)+BiLSTM + Attention lại có độ ổn định và chính xác hơn**

**5.3.1 : Hướng phát triển**

**\- Bổ sung thêm nhiều data để tăng tính đa dạng hoá bài toán**

**\- Trong kiến trúc CNN(1D) + BiLSTM + Attention , CNN(1D) thường được sử dụng để trích xuất các đặc trưng cục bộ từ chuỗi dữ liệu đầu vào . Tuy nhiên ta có cân nhắc thay thế CNN(1D) bằng kiến trúc ViT(Vision Transformer) nhằm nâng cao khả năng trích xuất đặc trưng .ViT hoạt động bằng cách chia các frame ảnh trong video thành các patch nhỏ và ánh xạ mỗi patch thành một vecotr embedding, sau đó sử dụng cơ chế Self-Attention để học các mối quan hệ toàn cục giữa các patch .Nhờ đó , mô hình có khả năng nắm bắt thông tin không gian một cách hiệu quả hơn so với các phương pháp trích xuất đặc trưng truyền thống**

**Bước 6 : Output với webcam thật**

**Setup tham số và màn hình camera:**

![](PictureWord/h39.png)

**Khởi tạo mediapipe hand:**

![](PictureWord/h40.png)

**Trích xuất toạ độ tay sau khi đưa vào Camera:**

![](PictureWord/h41.png)

**Khởi tạo model :**

![](PictureWord/h42.png)

**Nhóm tiến hành thử nghiệm trên ba mô hình khác nhau và thu được kết quả như sau:**

*   **Mô hình CNN(1D) + BiLSTM + Attention cho kết quả tương đối tốt, tuy nhiên vẫn còn 2 nhãn dự đoán (di, dau) đang không ổn định**
*   **Mô hình CNN cho thấy khả năng học đặc trưng cục bộ tốt**
*   **Mô hình Transformer đạt hiệu quả cao trong việc học quan hệ theo thời gian, tuy nhiên vẫn còn một nhãn dự đoán sai:** **"nhãn hành động đầu " và nhãn có kết quả dự đoán chưa ổn định :** **"nhãn chân và cứu ", đang nhầm lẫn nhẹ giữa nhãn “ chào và biết”**