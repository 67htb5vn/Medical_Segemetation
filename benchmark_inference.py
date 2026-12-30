"""
Script to benchmark model throughput and latency
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import numpy as np  # thư viện tính toán mảng số học
from tqdm import tqdm  # thanh tiến trình cho vòng lặp
from timeit import default_timer as timer  # đồng hồ độ chính xác cao để đo thời gian
import hydra  # thư viện quản lý cấu hình bằng file YAML
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
import tensorflow as tf  # framework học sâu TensorFlow
from tensorflow.keras import mixed_precision  # hỗ trợ tính toán độ chính xác hỗn hợp (float16/float32)

from data_generators import tf_data_generator  # bộ sinh dữ liệu viết bằng TensorFlow
from utils.general_utils import join_paths, suppress_warnings  # hàm nối đường dẫn và hàm tắt cảnh báo
from utils.images_utils import postprocess_mask  # hàm hậu xử lý mask dự đoán
from models.model import prepare_model  # hàm dựng mô hình UNet3+


def benchmark_time(cfg: DictConfig):  # hàm đo độ trễ và thông lượng khi suy luận
    """
    Output throughput and latency
    """

    # suppress TensorFlow and DALI warnings
    suppress_warnings()  # gọi hàm tắt cảnh báo

    if cfg.OPTIMIZATION.AMP:  # nếu bật độ chính xác hỗn hợp (AMP) trong config
        print("Enabling Automatic Mixed Precision(AMP)")  # thông báo đã bật AMP
        policy = mixed_precision.Policy('mixed_float16')  # chính sách: tính bằng float16, lưu trọng số bằng float32
        mixed_precision.set_global_policy(policy)  # áp dụng chính sách cho mọi layer tạo sau đó

    if cfg.OPTIMIZATION.XLA:  # nếu bật trình biên dịch XLA trong config
        print("Enabling Accelerated Linear Algebra(XLA)")  # thông báo đã bật XLA
        tf.config.optimizer.set_jit(True)  # bật biên dịch JIT bằng XLA để tăng tốc

    # data generator
    val_generator = tf_data_generator.DataGenerator(cfg, mode="VAL")  # tạo bộ sinh dữ liệu từ tập validation
    validation_steps = val_generator.__len__()  # số batch có trong tập validation

    warmup_steps, bench_steps = 50, 100  # mặc định: 50 bước khởi động, 100 bước đo
    if "warmup_steps" in cfg.keys():  # nếu người dùng truyền warmup_steps qua cấu hình
        warmup_steps = cfg.warmup_steps  # thì dùng giá trị đó thay cho mặc định
    if "bench_steps" in cfg.keys():  # nếu người dùng truyền bench_steps qua cấu hình
        bench_steps = cfg.bench_steps  # thì dùng giá trị đó thay cho mặc định
    validation_steps = min(validation_steps, (warmup_steps + bench_steps))  # không chạy quá số batch hiện có

    progress_bar = tqdm(total=validation_steps)  # tạo thanh tiến trình với tổng số bước cần chạy

    # create model
    model = prepare_model(cfg)  # dựng mô hình theo cấu hình (chế độ suy luận)

    # weights model path
    # đường dẫn file trọng số trên Kaggle
    checkpoint_path = "/kaggle/input/datasets/nguyetanhmai/modelmec/unet3p/checkpoint/model_unet3plus.weights.h5"

    # dừng chương trình và báo lỗi nếu không tìm thấy file trọng số
    assert os.path.exists(checkpoint_path), \
        f"Model weight's file does not exist at \n{checkpoint_path}"  # nội dung thông báo lỗi kèm đường dẫn

    # load model weights
    model.load_weights(checkpoint_path)  # nạp trọng số đã huấn luyện vào mô hình
    # model.summary()

    time_taken = []  # danh sách lưu thời gian xử lý của từng batch
    # for each batch
    for i, (batch_images, batch_mask) in enumerate(val_generator):  # duyệt từng batch ảnh và mask

        start_time = timer()  # ghi lại thời điểm bắt đầu
        # make prediction on batch
        batch_predictions = model.predict_on_batch(batch_images)  # dự đoán trên một batch ảnh
        if len(model.outputs) > 1:  # nếu mô hình có nhiều đầu ra (deep supervision)
            batch_predictions = batch_predictions[0]  # chỉ lấy đầu ra chính (d1)

        # do postprocessing on predicted mask
        batch_predictions = postprocess_mask(batch_predictions, cfg.OUTPUT.CLASSES)  # chuyển xác suất thành nhãn lớp

        time_taken.append(timer() - start_time)  # lưu thời gian đã dùng cho batch này

        progress_bar.update(1)  # tăng thanh tiến trình thêm 1 bước
        if i >= validation_steps:  # nếu đã chạy đủ số bước cần đo
            break  # thì thoát khỏi vòng lặp
    progress_bar.close()  # đóng thanh tiến trình

    mean_time = np.mean(time_taken[warmup_steps:])  # skipping warmup_steps - thời gian trung bình mỗi batch, bỏ qua các bước khởi động
    throughput = (cfg.HYPER_PARAMETERS.BATCH_SIZE / mean_time)  # thông lượng = số ảnh mỗi batch / thời gian mỗi batch
    print(f"Latency: {round(mean_time * 1e3, 2)} msec")  # in độ trễ, đổi từ giây sang mili giây
    print(f"Throughput/FPS: {round(throughput, 2)} samples/sec")  # in số ảnh xử lý được mỗi giây


@hydra.main(version_base=None, config_path="configs", config_name="config")  # Hydra tự đọc configs/config.yaml và truyền vào cfg
def main(cfg: DictConfig):  # hàm chính, nhận cấu hình từ Hydra
    """
    Read config file and pass to benchmark_time method
    """
    benchmark_time(cfg)  # chạy hàm đo hiệu năng


if __name__ == "__main__":  # chỉ chạy khi file được thực thi trực tiếp
    main()  # gọi hàm chính
