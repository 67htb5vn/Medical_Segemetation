"""
Data generator
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import tensorflow as tf  # framework học sâu TensorFlow
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml

from utils.general_utils import join_paths, get_gpus_count  # hàm nối đường dẫn và đếm số GPU
from utils.general_utils import resolve_path  # hàm đổi đường dẫn tương đối thành tuyệt đối
from .tf_data_generator import DataGenerator as tf_data_generator  # bộ sinh dữ liệu TensorFlow

try:  # thử nạp DALI vì thư viện này không bắt buộc
    from .dali_data_generator import data_generator as dali_data_generator  # bộ sinh dữ liệu NVIDIA DALI
except ModuleNotFoundError:  # nếu máy chưa cài DALI
    print("NVIDIA DALI not installed, please install it."  # chỉ cảnh báo, không dừng chương trình
          "\nNote: DALI is only available on Linux platform. For Window "  # DALI chỉ chạy trên Linux
          "you can use TensorFlow generator for training.")  # gợi ý dùng TF generator trên Windows


def get_data_generator(cfg: DictConfig,  # hàm tạo bộ sinh dữ liệu theo config
                       mode: str,  # "TRAIN" hoặc "VAL"
                       strategy: tf.distribute.Strategy = None):  # chiến lược phân tán, chỉ cần khi dùng nhiều GPU
    """
    Creates and return data generator object based on given type.
    """
    if cfg.DATA_GENERATOR_TYPE == "TF_GENERATOR":  # chọn bộ sinh dữ liệu TensorFlow
        print(f"Using TensorFlow generator for {mode} data")  # in loại bộ sinh dữ liệu đang dùng
        generator = tf_data_generator(cfg, mode)  # tạo bộ sinh dữ liệu TensorFlow
    elif cfg.DATA_GENERATOR_TYPE == "DALI_GENERATOR":  # chọn bộ sinh dữ liệu DALI
        print(f"Using NVIDIA DALI generator for {mode} data")  # in loại bộ sinh dữ liệu đang dùng
        if cfg.USE_MULTI_GPUS.VALUE:  # nếu dùng nhiều GPU
            generator = dali_data_generator(cfg, mode, strategy)  # truyền thêm strategy để chia dữ liệu cho các GPU
        else:  # nếu dùng một GPU
            generator = dali_data_generator(cfg, mode)  # không cần strategy
    else:  # tên bộ sinh dữ liệu không hợp lệ
        raise ValueError(  # báo lỗi và dừng chương trình
            "Wrong generator type passed."  # thông báo sai loại bộ sinh dữ liệu
            "\nPossible options are TF_GENERATOR and DALI_GENERATOR"  # liệt kê các lựa chọn hợp lệ
        )
    return generator  # trả về bộ sinh dữ liệu


def update_batch_size(cfg: DictConfig):  # hàm tăng batch size theo số GPU
    """
    Scale up batch size to multi gpus in case of TensorFlow generator.
    """
    if cfg.DATA_GENERATOR_TYPE == "TF_GENERATOR" and cfg.USE_MULTI_GPUS.VALUE:  # chỉ áp dụng cho TF generator khi dùng nhiều GPU
        # change batch size according to available gpus
        # ghi đè batch size trong config
        cfg.HYPER_PARAMETERS.BATCH_SIZE = \
            cfg.HYPER_PARAMETERS.BATCH_SIZE * get_gpus_count()  # batch size mới = batch mỗi GPU * số GPU


def get_batch_size(cfg: DictConfig):  # hàm trả về batch size tổng
    """
    Return batch size.
    In case of DALI generator scale up batch size to multi gpus.
    """
    if cfg.DATA_GENERATOR_TYPE == "DALI_GENERATOR" and cfg.USE_MULTI_GPUS.VALUE:  # với DALI, config lưu batch size của mỗi GPU
        # change batch size according to available gpus
        return cfg.HYPER_PARAMETERS.BATCH_SIZE * get_gpus_count()  # nhân với số GPU để ra batch size tổng
    else:  # các trường hợp còn lại
        return cfg.HYPER_PARAMETERS.BATCH_SIZE  # dùng thẳng giá trị trong config


def get_iterations(cfg: DictConfig, mode: str):  # hàm tính số bước mỗi epoch
    """
    Return steps per epoch
    """
    # images_length = len(
    #     os.listdir(
    #         join_paths(
    #             cfg.WORK_DIR,
    #             cfg.DATASET[mode].IMAGES_PATH
    #         )
    #     )
    # )
    images_dir = resolve_path(  # thư mục chứa ảnh
        cfg.WORK_DIR,  # thư mục gốc của dự án
        cfg.DATASET[mode].IMAGES_PATH  # đường dẫn ảnh trong config
    )

    images_length = len(os.listdir(images_dir))  # đếm số file ảnh

    if cfg.DATA_GENERATOR_TYPE == "TF_GENERATOR":  # trường hợp TF generator
        training_steps = images_length // cfg.HYPER_PARAMETERS.BATCH_SIZE  # số ảnh chia batch size, bỏ phần dư
    elif cfg.DATA_GENERATOR_TYPE == "DALI_GENERATOR":  # trường hợp DALI generator
        if cfg.USE_MULTI_GPUS.VALUE:  # nếu dùng nhiều GPU
            training_steps = images_length // (  # số ảnh chia batch size tổng
                    cfg.HYPER_PARAMETERS.BATCH_SIZE * get_gpus_count())  # batch size tổng = batch mỗi GPU * số GPU
        else:  # nếu dùng một GPU
            training_steps = images_length // cfg.HYPER_PARAMETERS.BATCH_SIZE  # số ảnh chia batch size, bỏ phần dư
    else:  # tên bộ sinh dữ liệu không hợp lệ
        raise ValueError("Wrong generator type passed.")  # báo lỗi và dừng chương trình

    return training_steps  # trả về số bước mỗi epoch
