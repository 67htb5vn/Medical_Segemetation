"""
Evaluation script used to calculate accuracy of trained model
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import hydra  # thư viện quản lý cấu hình bằng file YAML
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
import tensorflow as tf  # framework học sâu TensorFlow
from tensorflow.keras import mixed_precision  # hỗ trợ tính toán độ chính xác hỗn hợp (float16/float32)

from data_generators import data_generator  # module chọn và tạo bộ sinh dữ liệu
from utils.general_utils import join_paths, set_gpus, suppress_warnings  # hàm nối đường dẫn, chọn GPU và tắt cảnh báo
from models.model import prepare_model  # hàm dựng mô hình UNet3+
from losses.loss import DiceCoefficient  # metric hệ số Dice
from losses.unet_loss import unet3p_hybrid_loss  # hàm mất mát kết hợp của UNet3+


def evaluate(cfg: DictConfig):  # hàm đánh giá mô hình trên tập validation
    """
    Evaluate or calculate accuracy of given model
    """

    # suppress TensorFlow and DALI warnings
    suppress_warnings()  # gọi hàm tắt cảnh báo

    if cfg.USE_MULTI_GPUS.VALUE:  # nếu cấu hình cho phép dùng nhiều GPU
        # change number of visible gpus for evaluation
        set_gpus(cfg.USE_MULTI_GPUS.GPU_IDS)  # chọn các GPU được phép sử dụng
        # update batch size according to available gpus
        data_generator.update_batch_size(cfg)  # nhân batch size theo số GPU (chỉ với TF generator)

    if cfg.OPTIMIZATION.AMP:  # nếu bật độ chính xác hỗn hợp (AMP) trong config
        print("Enabling Automatic Mixed Precision(AMP) training")  # thông báo đã bật AMP
        policy = mixed_precision.Policy('mixed_float16')  # chính sách: tính bằng float16, lưu trọng số bằng float32
        mixed_precision.set_global_policy(policy)  # áp dụng chính sách cho mọi layer tạo sau đó

    if cfg.OPTIMIZATION.XLA:  # nếu bật trình biên dịch XLA trong config
        print("Enabling Automatic Mixed Precision(XLA) training")  # thông báo đã bật XLA
        tf.config.optimizer.set_jit(True)  # bật biên dịch JIT bằng XLA để tăng tốc

    # create model
    strategy = None  # mặc định không dùng chiến lược phân tán
    if cfg.USE_MULTI_GPUS.VALUE:  # trường hợp chạy trên nhiều GPU
        # multi gpu training using tensorflow mirrored strategy
        strategy = tf.distribute.MirroredStrategy(  # sao chép mô hình lên từng GPU và đồng bộ gradient
            cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()  # cách gộp dữ liệu giữa các GPU theo kiểu phân cấp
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
    else:  # trường hợp chạy trên một GPU hoặc CPU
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

    # weights model path
    checkpoint_path = "/kaggle/input/datasets/nguyetanhmai/modelmec2/model_unet3plus.weights.h5"  # đường dẫn file trọng số trên Kaggle

    # dừng chương trình và báo lỗi nếu không tìm thấy file trọng số
    assert os.path.exists(checkpoint_path), \
        f"Model weight's file does not exist at \n{checkpoint_path}"  # nội dung thông báo lỗi kèm đường dẫn

    # TODO: verify without augment it produces same results
    # load model weights
    model.load_weights(checkpoint_path, skip_mismatch=True)  # nạp trọng số, bỏ qua layer có kích thước không khớp
    model.summary()  # in kiến trúc mô hình

    # data generators
    val_generator = data_generator.get_data_generator(cfg, "VAL", strategy)  # tạo bộ sinh dữ liệu validation
    validation_steps = data_generator.get_iterations(cfg, mode="VAL")  # số bước cần chạy để đi hết tập validation

    # evaluation metric
    evaluation_metric = "dice_coef"  # tên metric khi mô hình có một đầu ra
    if len(model.outputs) > 1:  # nếu mô hình có nhiều đầu ra (deep supervision)
        evaluation_metric = f"{model.output_names[0]}_dice_coef"  # nhiều đầu ra thì lấy metric của đầu ra chính

    result = model.evaluate(  # chạy đánh giá mô hình
        x=val_generator,  # dữ liệu đầu vào
        steps=validation_steps,  # số batch cần đánh giá
        return_dict=True,  # trả kết quả dạng dict {tên metric: giá trị}
    )

    # return computed loss, validation accuracy, and it's metric name
    return result, evaluation_metric  # trả về kết quả và tên metric chính


@hydra.main(version_base=None, config_path="configs", config_name="config")  # Hydra tự đọc configs/config.yaml và truyền vào cfg
def main(cfg: DictConfig):  # hàm chính, nhận cấu hình từ Hydra
    """
    Read config file and pass to evaluate method
    """
    result, evaluation_metric = evaluate(cfg)  # chạy đánh giá
    print(result)  # in toàn bộ kết quả
    print(f"Validation dice coefficient: {result[evaluation_metric]}")  # in riêng hệ số Dice


if __name__ == "__main__":  # chỉ chạy khi file được thực thi trực tiếp
    main()  # gọi hàm chính
