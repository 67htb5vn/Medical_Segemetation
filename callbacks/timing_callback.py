import sys  # thư viện truy cập các biến/hàm hệ thống của Python
from timeit import default_timer as timer  # đồng hồ độ chính xác cao để đo thời gian
import tensorflow as tf  # framework học sâu TensorFlow


class TimingCallback(tf.keras.callbacks.Callback):  # callback kế thừa lớp Callback của Keras
    """
    Custom callback to note training time, latency and throughput
    """

    def __init__(self, ):  # hàm khởi tạo
        super(TimingCallback, self).__init__()  # gọi hàm khởi tạo của lớp cha
        self.train_start_time = None  # thời điểm bắt đầu huấn luyện (chưa có giá trị)
        self.train_end_time = None  # thời điểm kết thúc huấn luyện (chưa có giá trị)
        self.batch_time = []  # danh sách thời gian chạy của từng batch
        self.batch_start_time = None  # thời điểm bắt đầu của batch hiện tại

    def on_train_begin(self, logs: dict):  # Keras tự gọi khi bắt đầu huấn luyện
        tf.print("Training starting time noted.", output_stream=sys.stdout)  # in thông báo ra màn hình
        self.train_start_time = timer()  # lưu thời điểm bắt đầu huấn luyện

    def on_train_end(self, logs: dict):  # Keras tự gọi khi kết thúc huấn luyện
        tf.print("Training ending time noted.", output_stream=sys.stdout)  # in thông báo ra màn hình
        self.train_end_time = timer()  # lưu thời điểm kết thúc huấn luyện

    def on_train_batch_begin(self, batch: int, logs: dict):  # Keras tự gọi trước mỗi batch
        self.batch_start_time = timer()  # lưu thời điểm bắt đầu batch

    def on_train_batch_end(self, batch: int, logs: dict):  # Keras tự gọi sau mỗi batch
        self.batch_time.append(timer() - self.batch_start_time)  # lưu thời gian batch = hiện tại - lúc bắt đầu
