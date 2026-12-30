"""
Training script
"""
import numpy as np  # thư viện tính toán mảng số học
from datetime import datetime, timedelta  # lấy thời gian hiện tại và biểu diễn khoảng thời gian
import hydra  # thư viện quản lý cấu hình bằng file YAML
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
import tensorflow as tf  # framework học sâu TensorFlow
from tensorflow.keras import mixed_precision  # hỗ trợ tính toán độ chính xác hỗn hợp (float16/float32)
from tensorflow.keras.callbacks import (  # các callback có sẵn của Keras
    EarlyStopping,  # dừng sớm khi mô hình không còn cải thiện
    ModelCheckpoint,  # lưu trọng số trong lúc huấn luyện
    TensorBoard,  # ghi log để xem bằng TensorBoard
    CSVLogger  # ghi log ra file CSV
)

from data_generators import data_generator  # module chọn và tạo bộ sinh dữ liệu
from data_preparation.verify_data import verify_data  # hàm kiểm tra mỗi ảnh có mask tương ứng
# các hàm tiện ích: tạo thư mục, nối đường dẫn, chọn GPU, tắt cảnh báo
from utils.general_utils import create_directory, join_paths, set_gpus, \
    suppress_warnings  # hàm tắt cảnh báo (tiếp nối dòng import phía trên)
from models.model import prepare_model  # hàm dựng mô hình UNet3+
from losses.loss import DiceCoefficient  # metric hệ số Dice
from losses.unet_loss import unet3p_hybrid_loss  # hàm mất mát kết hợp của UNet3+
from callbacks.timing_callback import TimingCallback  # callback đo thời gian huấn luyện


def create_training_folders(cfg: DictConfig):  # hàm tạo các thư mục lưu kết quả huấn luyện
    """
    Create directories to store Model CheckPoint and TensorBoard logs.
    """
    create_directory(  # tạo thư mục lưu checkpoint
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.CALLBACKS.MODEL_CHECKPOINT.PATH  # thư mục con chứa checkpoint
        )
    )
    create_directory(  # tạo thư mục lưu log TensorBoard
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.CALLBACKS.TENSORBOARD.PATH  # thư mục con chứa log TensorBoard
        )
    )


def train(cfg: DictConfig):  # hàm huấn luyện chính
    """
    Training method
    """

    # suppress TensorFlow and DALI warnings
    suppress_warnings()  # gọi hàm tắt cảnh báo

    print("Verifying data ...")  # thông báo đang kiểm tra dữ liệu
    verify_data(cfg)  # dừng chương trình nếu có ảnh thiếu mask

    if cfg.MODEL.TYPE == "unet3plus_deepsup_cgm":  # biến thể CGM chưa được script này hỗ trợ
        raise ValueError(  # báo lỗi và dừng chương trình
            "UNet3+ with Deep Supervision and Classification Guided Module"  # tên biến thể mô hình
            "\nModel exist but training script is not supported for this variant"  # lý do: có mô hình nhưng chưa có script huấn luyện
            "please choose other variants from config file"  # gợi ý chọn biến thể khác trong config
        )

    if cfg.USE_MULTI_GPUS.VALUE:  # nếu cấu hình cho phép dùng nhiều GPU
        # change number of visible gpus for training
        set_gpus(cfg.USE_MULTI_GPUS.GPU_IDS)  # chọn các GPU được phép sử dụng
        # update batch size according to available gpus
        data_generator.update_batch_size(cfg)  # nhân batch size theo số GPU (chỉ với TF generator)

    # create folders to store training checkpoints and logs
    create_training_folders(cfg)  # tạo thư mục checkpoint và log

    if cfg.OPTIMIZATION.AMP:  # nếu bật độ chính xác hỗn hợp (AMP) trong config
        print("Enabling Automatic Mixed Precision(AMP) training")  # thông báo đã bật AMP
        policy = mixed_precision.Policy('mixed_float16')  # chính sách: tính bằng float16, lưu trọng số bằng float32
        mixed_precision.set_global_policy(policy)  # áp dụng chính sách cho mọi layer tạo sau đó

    if cfg.OPTIMIZATION.XLA:  # nếu bật trình biên dịch XLA trong config
        print("Enabling Accelerated Linear Algebra(XLA) training")  # thông báo đã bật XLA
        tf.config.optimizer.set_jit(True)  # bật biên dịch JIT bằng XLA để tăng tốc

    # create model
    strategy = None  # mặc định không dùng chiến lược phân tán
    if cfg.USE_MULTI_GPUS.VALUE:  # trường hợp huấn luyện trên nhiều GPU
        # multi gpu training using tensorflow mirrored strategy
        strategy = tf.distribute.MirroredStrategy(  # sao chép mô hình lên từng GPU và đồng bộ gradient
            cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()  # cách gộp gradient giữa các GPU theo kiểu phân cấp
        )
        print('Number of visible gpu devices: {}'.format(strategy.num_replicas_in_sync))  # in số GPU đang tham gia
        with strategy.scope():  # biến của mô hình phải được tạo trong phạm vi strategy
            optimizer = tf.keras.optimizers.Adam(  # bộ tối ưu Adam
                learning_rate=cfg.HYPER_PARAMETERS.LEARNING_RATE  # tốc độ học lấy từ config
            )  # optimizer
            if cfg.OPTIMIZATION.AMP:  # nếu dùng AMP thì cần scale giá trị loss
                optimizer = mixed_precision.LossScaleOptimizer(  # bọc optimizer để tránh gradient float16 bị về 0
                    optimizer,  # optimizer gốc
                    dynamic=True  # tự động điều chỉnh hệ số scale
                )
            dice_coef = DiceCoefficient(post_processed=True, classes=cfg.OUTPUT.CLASSES)  # metric Dice tính trên nhãn lớp đã hậu xử lý
            dice_coef = tf.keras.metrics.MeanMetricWrapper(name="dice_coef", fn=dice_coef)  # bọc metric để lấy trung bình qua các batch
            model = prepare_model(cfg, training=True)  # dựng mô hình ở chế độ huấn luyện
    else:  # trường hợp huấn luyện trên một GPU hoặc CPU
        optimizer = tf.keras.optimizers.Adam(  # bộ tối ưu Adam
            learning_rate=cfg.HYPER_PARAMETERS.LEARNING_RATE  # tốc độ học lấy từ config
        )  # optimizer
        if cfg.OPTIMIZATION.AMP:  # nếu dùng AMP thì cần scale giá trị loss
            optimizer = mixed_precision.LossScaleOptimizer(  # bọc optimizer để tránh gradient float16 bị về 0
                optimizer,  # optimizer gốc
                dynamic=True  # tự động điều chỉnh hệ số scale
            )
        dice_coef = DiceCoefficient(post_processed=True, classes=cfg.OUTPUT.CLASSES)  # metric Dice tính trên nhãn lớp đã hậu xử lý
        dice_coef = tf.keras.metrics.MeanMetricWrapper(name="dice_coef", fn=dice_coef)  # bọc metric để lấy trung bình qua các batch
        model = prepare_model(cfg, training=True)  # dựng mô hình ở chế độ huấn luyện

    model.compile(  # gắn optimizer, loss và metric vào mô hình
        optimizer=optimizer,  # bộ tối ưu
        loss=unet3p_hybrid_loss,  # hàm mất mát kết hợp focal + SSIM + IoU
        metrics=[dice_coef],  # danh sách metric cần theo dõi
    )
    model.summary()  # in kiến trúc mô hình

    # data generators
    train_generator = data_generator.get_data_generator(cfg, "TRAIN", strategy)  # tạo bộ sinh dữ liệu huấn luyện
    val_generator = data_generator.get_data_generator(cfg, "VAL", strategy)  # tạo bộ sinh dữ liệu validation

    # verify generator
    # for i, (batch_images, batch_mask) in enumerate(val_generator):
    #     print(len(batch_images))
    #     if i >= 3: break

    # the tensorboard log directory will be a unique subdirectory
    # based on the start time for the run
    tb_log_dir = join_paths(  # đường dẫn lưu log TensorBoard của lần chạy này
        cfg.WORK_DIR,  # thư mục gốc của dự án
        cfg.CALLBACKS.TENSORBOARD.PATH,  # thư mục con chứa log TensorBoard
        "{}".format(datetime.now().strftime("%Y.%m.%d.%H.%M.%S"))  # tên thư mục theo ngày giờ để không bị trùng
    )
    print("TensorBoard directory\n" + tb_log_dir)  # in đường dẫn log TensorBoard

    checkpoint_path = join_paths(  # đường dẫn lưu trọng số mô hình
        cfg.WORK_DIR,  # thư mục gốc của dự án
        cfg.CALLBACKS.MODEL_CHECKPOINT.PATH,  # thư mục con chứa checkpoint
        f"{cfg.MODEL.WEIGHTS_FILE_NAME}.weights.h5"  # tên file trọng số lấy từ config
    )
    print("Weights path\n" + checkpoint_path)  # in đường dẫn file trọng số

    csv_log_path = join_paths(  # đường dẫn file log CSV
        cfg.WORK_DIR,  # thư mục gốc của dự án
        cfg.CALLBACKS.CSV_LOGGER.PATH,  # thư mục con chứa file CSV
        f"training_logs_{cfg.MODEL.TYPE}.csv"  # tên file CSV theo loại mô hình
    )
    print("Logs path\n" + csv_log_path)  # in đường dẫn file log

    # evaluation metric
    evaluation_metric = "val_dice_coef"  # tên metric khi mô hình có một đầu ra
    if len(model.outputs) > 1:  # nếu mô hình có nhiều đầu ra (deep supervision)
        evaluation_metric = f"val_{model.output_names[0]}_dice_coef"  # nhiều đầu ra thì theo dõi metric của đầu ra chính

    # Timing, TensorBoard, EarlyStopping, ModelCheckpoint, CSVLogger callbacks
    timing_callback = TimingCallback()  # callback đo thời gian huấn luyện
    callbacks = [  # danh sách callback truyền vào model.fit
        TensorBoard(log_dir=tb_log_dir, write_graph=False, profile_batch=0),  # ghi log TensorBoard, không vẽ graph và không profile
        EarlyStopping(  # dừng sớm (mặc định theo dõi val_loss)
            patience=cfg.CALLBACKS.EARLY_STOPPING.PATIENCE,  # số epoch chờ khi không có cải thiện
            verbose=cfg.VERBOSE  # mức độ in log
        ),
        ModelCheckpoint(  # lưu trọng số mô hình
            checkpoint_path,  # nơi lưu file trọng số
            verbose=cfg.VERBOSE,  # mức độ in log
            save_weights_only=cfg.CALLBACKS.MODEL_CHECKPOINT.SAVE_WEIGHTS_ONLY,  # chỉ lưu trọng số, không lưu cả mô hình
            save_best_only=cfg.CALLBACKS.MODEL_CHECKPOINT.SAVE_BEST_ONLY,  # chỉ lưu khi kết quả tốt nhất từ trước đến nay
            monitor=evaluation_metric,  # metric dùng để chọn mô hình tốt nhất
            mode="max"  # Dice càng lớn càng tốt

        ),
        CSVLogger(  # ghi kết quả từng epoch ra CSV
            csv_log_path,  # nơi lưu file CSV
            append=cfg.CALLBACKS.CSV_LOGGER.APPEND_LOGS  # ghi nối tiếp hay ghi đè file cũ
        ),
        timing_callback  # callback đo thời gian đã tạo ở trên
    ]

    training_steps = data_generator.get_iterations(cfg, mode="TRAIN")  # số bước mỗi epoch của tập train (hiện chưa truyền vào fit)
    validation_steps = data_generator.get_iterations(cfg, mode="VAL")  # số bước của tập validation (hiện chưa truyền vào fit)

    x, y = next(iter(train_generator))  # lấy thử một batch để kiểm tra dữ liệu
    print(x.shape, y.shape)  # in kích thước batch ảnh và mask
    # start training
    model.fit(  # bắt đầu huấn luyện mô hình
       train_generator,  # dữ liệu huấn luyện
        validation_data=val_generator,  # dữ liệu validation dùng sau mỗi epoch
        epochs=cfg.HYPER_PARAMETERS.EPOCHS,  # số epoch huấn luyện
        callbacks=callbacks  # các callback đã khai báo ở trên
    )

    training_time = timing_callback.train_end_time - timing_callback.train_start_time  # tổng thời gian huấn luyện (giây)
    training_time = timedelta(seconds=training_time)  # đổi sang dạng giờ:phút:giây
    print(f"Total training time {training_time}")  # in tổng thời gian huấn luyện

    mean_time = np.mean(timing_callback.batch_time)  # thời gian trung bình của mỗi batch
    throughput = data_generator.get_batch_size(cfg) / mean_time  # số ảnh huấn luyện được mỗi giây
    print(f"Training latency: {round(mean_time * 1e3, 2)} msec")  # in độ trễ, đổi từ giây sang mili giây
    print(f"Training throughput/FPS: {round(throughput, 2)} samples/sec")  # in thông lượng huấn luyện


@hydra.main(version_base=None, config_path="configs", config_name="config")  # Hydra tự đọc configs/config.yaml và truyền vào cfg
def main(cfg: DictConfig):  # hàm chính, nhận cấu hình từ Hydra
    """
    Read config file and pass to train method for training
    """
    train(cfg)  # chạy hàm huấn luyện


if __name__ == "__main__":  # chỉ chạy khi file được thực thi trực tiếp
    main()  # gọi hàm chính
