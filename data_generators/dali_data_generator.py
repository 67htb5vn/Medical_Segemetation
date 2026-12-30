"""
NVIDIA DALI data generator object.
"""
import nvidia.dali.fn as fn  # các phép xử lý dữ liệu của NVIDIA DALI
from nvidia.dali import pipeline_def  # decorator biến một hàm thành pipeline DALI
import nvidia.dali.types as types  # các kiểu dữ liệu của DALI
import nvidia.dali.plugin.tf as dali_tf  # cầu nối đưa dữ liệu DALI vào TensorFlow
import tensorflow as tf  # framework học sâu TensorFlow
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml

from utils.general_utils import get_data_paths, get_gpus_count  # hàm lấy đường dẫn dữ liệu và đếm số GPU


def data_generator_pipeline(cfg: DictConfig, mode: str, mask_available: bool):  # mode là "TRAIN" hoặc "VAL"
    """
    Returns DALI data pipeline object.
    """
    data_paths = get_data_paths(cfg, mode, mask_available)  # get data paths - lấy danh sách đường dẫn ảnh và mask
    images_paths = data_paths[0]  # danh sách đường dẫn ảnh
    if mask_available:  # nếu có mask thật
        mask_paths = data_paths[1]  # danh sách đường dẫn mask

    @pipeline_def(batch_size=cfg.HYPER_PARAMETERS.BATCH_SIZE)  # khai báo pipeline với batch size từ config
    def single_gpu_pipeline(device):  # pipeline cho một GPU
        """
        Returns DALI data pipeline object for single GPU training.
        """
        device = 'mixed' if 'gpu' in device.lower() else 'cpu'  # 'mixed': giải mã ảnh kết hợp CPU và GPU

        pngs, _ = fn.readers.file(  # đọc file ảnh, bỏ qua nhãn đi kèm
            files=images_paths,  # danh sách ảnh cần đọc
            random_shuffle=cfg.PREPROCESS_DATA.SHUFFLE[mode].VALUE,  # có xáo trộn dữ liệu hay không
            seed=cfg.SEED  # seed cố định để ảnh và mask xáo trộn giống nhau
        )
        images = fn.decoders.image(pngs, device=device, output_type=types.RGB)  # giải mã PNG thành ảnh RGB
        if cfg.PREPROCESS_DATA.RESIZE.VALUE:  # nếu cần đổi kích thước
            # TODO verify image resizing method
            images = fn.resize(  # đổi kích thước ảnh
                images,  # ảnh đầu vào
                size=[  # kích thước mới
                    cfg.PREPROCESS_DATA.RESIZE.HEIGHT,  # chiều cao
                    cfg.PREPROCESS_DATA.RESIZE.WIDTH  # chiều rộng
                ]
            )
        if cfg.PREPROCESS_DATA.IMAGE_PREPROCESSING_TYPE == "normalize":  # nếu chọn kiểu tiền xử lý "normalize"
            images = fn.normalize(images, mean=0, stddev=255, )  # axes=(2,) - chia cho 255 để đưa pixel về 0-1

        if mask_available:  # nếu có mask thật
            labels, _ = fn.readers.file(  # đọc file mask, bỏ qua nhãn đi kèm
                files=mask_paths,  # danh sách mask cần đọc
                random_shuffle=cfg.PREPROCESS_DATA.SHUFFLE[mode].VALUE,  # xáo trộn giống như ảnh
                seed=cfg.SEED  # cùng seed với ảnh để giữ đúng cặp ảnh - mask
            )
            labels = fn.decoders.image(  # giải mã file mask
                labels,  # dữ liệu mask
                device=device,  # thiết bị dùng để giải mã
                output_type=types.GRAY  # đọc dạng ảnh xám một kênh
            )
            if cfg.PREPROCESS_DATA.RESIZE.VALUE:  # nếu cần đổi kích thước
                # TODO verify image resizing method
                labels = fn.resize(  # đổi kích thước mask
                    labels,  # mask đầu vào
                    size=[  # kích thước mới
                        cfg.PREPROCESS_DATA.RESIZE.HEIGHT,  # chiều cao
                        cfg.PREPROCESS_DATA.RESIZE.WIDTH  # chiều rộng
                    ]
                )
            if cfg.PREPROCESS_DATA.NORMALIZE_MASK.VALUE:  # nếu cần chia giá trị mask
                labels = fn.normalize(  # chuẩn hóa giá trị mask
                    labels,  # mask đầu vào
                    mean=0,  # không trừ trung bình
                    stddev=cfg.PREPROCESS_DATA.NORMALIZE_MASK.NORMALIZE_VALUE,  # chia cho giá trị khai báo trong config
                )
            if cfg.OUTPUT.CLASSES == 1:  # phân đoạn nhị phân
                labels = fn.cast(labels, dtype=types.FLOAT)  # chỉ cần đổi sang kiểu float
            else:  # phân đoạn nhiều lớp
                labels = fn.squeeze(labels, axes=[2])  # bỏ chiều kênh để chuẩn bị one-hot
                labels = fn.one_hot(labels, num_classes=cfg.OUTPUT.CLASSES)  # đổi chỉ số lớp thành vector one-hot

        if mask_available:  # nếu có mask thật
            return images, labels  # trả về cặp ảnh và mask
        else:  # nếu không có mask
            return images,  # chỉ trả về ảnh (dạng tuple)

    @pipeline_def(batch_size=cfg.HYPER_PARAMETERS.BATCH_SIZE)  # khai báo pipeline với batch size từ config
    def multi_gpu_pipeline(device, shard_id):  # pipeline cho nhiều GPU, shard_id là phần dữ liệu của GPU đó
        """
        Returns DALI data pipeline object for multi GPU'S training.
        """
        device = 'mixed' if 'gpu' in device.lower() else 'cpu'  # 'mixed': giải mã ảnh kết hợp CPU và GPU
        shard_id = 1 if 'cpu' in device else shard_id  # khi chạy CPU thì dùng shard số 1
        num_shards = get_gpus_count()  # chia dữ liệu theo số GPU
        # num_shards should be <= #images
        num_shards = len(images_paths) if num_shards > len(images_paths) else num_shards  # số phần không được vượt quá số ảnh

        pngs, _ = fn.readers.file(  # đọc file ảnh, bỏ qua nhãn đi kèm
            files=images_paths,  # danh sách ảnh cần đọc
            random_shuffle=cfg.PREPROCESS_DATA.SHUFFLE[mode].VALUE,  # có xáo trộn dữ liệu hay không
            shard_id=shard_id,  # phần dữ liệu mà GPU này đọc
            num_shards=num_shards,  # tổng số phần dữ liệu
            seed=cfg.SEED  # seed cố định để ảnh và mask xáo trộn giống nhau
        )
        images = fn.decoders.image(pngs, device=device, output_type=types.RGB)  # giải mã PNG thành ảnh RGB
        if cfg.PREPROCESS_DATA.RESIZE.VALUE:  # nếu cần đổi kích thước
            # TODO verify image resizing method
            images = fn.resize(  # đổi kích thước ảnh
                images,  # ảnh đầu vào
                size=[  # kích thước mới
                    cfg.PREPROCESS_DATA.RESIZE.HEIGHT,  # chiều cao
                    cfg.PREPROCESS_DATA.RESIZE.WIDTH  # chiều rộng
                ]
            )
        if cfg.PREPROCESS_DATA.IMAGE_PREPROCESSING_TYPE == "normalize":  # nếu chọn kiểu tiền xử lý "normalize"
            images = fn.normalize(images, mean=0, stddev=255, )  # axes=(2,) - chia cho 255 để đưa pixel về 0-1

        if mask_available:  # nếu có mask thật
            labels, _ = fn.readers.file(  # đọc file mask, bỏ qua nhãn đi kèm
                files=mask_paths,  # danh sách mask cần đọc
                random_shuffle=cfg.PREPROCESS_DATA.SHUFFLE[mode].VALUE,  # có xáo trộn dữ liệu hay không
                shard_id=shard_id,  # phần dữ liệu mà GPU này đọc
                num_shards=num_shards,  # tổng số phần dữ liệu
                seed=cfg.SEED  # seed cố định để ảnh và mask xáo trộn giống nhau
            )
            labels = fn.decoders.image(  # giải mã file mask
                labels,  # dữ liệu mask
                device=device,  # thiết bị dùng để giải mã
                output_type=types.GRAY  # đọc dạng ảnh xám một kênh
            )
            if cfg.PREPROCESS_DATA.RESIZE.VALUE:  # nếu cần đổi kích thước
                # TODO verify image resizing method
                labels = fn.resize(  # đổi kích thước mask
                    labels,  # dữ liệu mask
                    size=[  # kích thước mới
                        cfg.PREPROCESS_DATA.RESIZE.HEIGHT,  # chiều cao
                        cfg.PREPROCESS_DATA.RESIZE.WIDTH  # chiều rộng
                    ]
                )
            if cfg.PREPROCESS_DATA.NORMALIZE_MASK.VALUE:  # nếu cần chia giá trị mask
                labels = fn.normalize(  # chuẩn hóa giá trị mask
                    labels,  # dữ liệu mask
                    mean=0,  # không trừ trung bình
                    stddev=cfg.PREPROCESS_DATA.NORMALIZE_MASK.NORMALIZE_VALUE,  # chia cho giá trị khai báo trong config
                )
            if cfg.OUTPUT.CLASSES == 1:  # phân đoạn nhị phân
                labels = fn.cast(labels, dtype=types.FLOAT)  # chỉ cần đổi sang kiểu float
            else:  # phân đoạn nhiều lớp
                labels = fn.squeeze(labels, axes=[2])  # bỏ chiều kênh để chuẩn bị one-hot
                labels = fn.one_hot(labels, num_classes=cfg.OUTPUT.CLASSES)  # đổi chỉ số lớp thành vector one-hot

        if mask_available:  # nếu có mask thật
            return images, labels  # trả về cặp ảnh và mask
        else:  # nếu không có mask
            return images,  # chỉ trả về ảnh (dạng tuple)

    if cfg.USE_MULTI_GPUS.VALUE:  # nếu dùng nhiều GPU
        return multi_gpu_pipeline  # trả về pipeline nhiều GPU
    else:  # nếu dùng một GPU
        return single_gpu_pipeline  # trả về pipeline một GPU


def get_data_shapes(cfg: DictConfig, mask_available: bool):  # khai báo kích thước và kiểu dữ liệu đầu ra
    """
    Returns shapes and dtypes of the outputs.
    """
    if mask_available:  # nếu có mask thật
        shapes = (  # kích thước của ảnh và mask
            (cfg.HYPER_PARAMETERS.BATCH_SIZE,  # ảnh: số ảnh mỗi batch
             cfg.INPUT.HEIGHT,  # chiều cao
             cfg.INPUT.WIDTH,  # chiều rộng
             cfg.INPUT.CHANNELS),  # số kênh ảnh
            (cfg.HYPER_PARAMETERS.BATCH_SIZE,  # mask: số mask mỗi batch
             cfg.INPUT.HEIGHT,  # chiều cao
             cfg.INPUT.WIDTH,  # chiều rộng
             cfg.OUTPUT.CLASSES)  # số lớp đầu ra
        )
        dtypes = (  # kiểu dữ liệu của ảnh và mask
            tf.float32,  # kiểu của ảnh
            tf.float32)  # kiểu của mask
    else:  # nếu không có mask
        shapes = (  # chỉ có kích thước của ảnh
            (cfg.HYPER_PARAMETERS.BATCH_SIZE,  # số ảnh mỗi batch
             cfg.INPUT.HEIGHT,  # chiều cao
             cfg.INPUT.WIDTH,  # chiều rộng
             cfg.INPUT.CHANNELS),  # số kênh ảnh
        )
        dtypes = (  # chỉ có kiểu dữ liệu của ảnh
            tf.float32,  # kiểu của ảnh
        )
    return shapes, dtypes  # trả về kích thước và kiểu dữ liệu


def data_generator(cfg: DictConfig,  # hàm chính tạo bộ sinh dữ liệu DALI
                   mode: str,  # "TRAIN" hoặc "VAL"
                   strategy: tf.distribute.Strategy = None):  # chiến lược phân tán, chỉ cần khi dùng nhiều GPU
    """
    Generate batches of data for model by reading images and their
    corresponding masks using NVIDIA DALI.
    Works for both single and mult GPU's. In case of multi gpu pass
    the strategy object too.
    There are two options you can either pass directory path or list.
    In case of directory, it should contain relative path of images/mask
    folder from project root path.
    In case of list of images, every element should contain absolute path
    for each image and mask.
    """

    # check mask are available or not
    mask_available = False if cfg.DATASET[mode].MASK_PATH is None or str(  # False nếu MASK_PATH để trống hoặc là "none"
        cfg.DATASET[mode].MASK_PATH).lower() == "none" else True  # so sánh không phân biệt chữ hoa, chữ thường

    # create dali data pipeline
    data_pipeline = data_generator_pipeline(cfg, mode, mask_available)  # lấy hàm pipeline phù hợp

    shapes, dtypes = get_data_shapes(cfg, mask_available)  # kích thước và kiểu dữ liệu đầu ra

    if cfg.USE_MULTI_GPUS.VALUE:  # trường hợp nhiều GPU
        def bound_dataset(input_context):  # tạo dataset riêng cho từng GPU
            """
            In case of multi gpu training bound dataset to a device for distributed training.
            """
            with tf.device("/gpu:{}".format(input_context.input_pipeline_id)):  # đặt dataset lên đúng GPU
                device_id = input_context.input_pipeline_id  # số thứ tự của GPU
                return dali_tf.DALIDataset(  # bọc pipeline DALI thành dataset TensorFlow
                    pipeline=data_pipeline(  # khởi tạo pipeline
                        device="gpu",  # giải mã trên GPU
                        device_id=device_id,  # GPU chạy pipeline
                        shard_id=device_id,  # mỗi GPU đọc một phần dữ liệu riêng
                        num_threads=cfg.DATALOADER_WORKERS  # số luồng CPU nạp dữ liệu
                    ),
                    batch_size=cfg.HYPER_PARAMETERS.BATCH_SIZE,  # batch size của mỗi GPU
                    output_shapes=shapes,  # kích thước đầu ra
                    output_dtypes=dtypes,  # kiểu dữ liệu đầu ra
                    device_id=device_id,  # GPU nhận dữ liệu
                )

        # distribute dataset
        input_options = tf.distribute.InputOptions(  # tùy chọn khi phân phối dữ liệu
            experimental_place_dataset_on_device=True,  # đặt dataset trực tiếp trên GPU
            # for older dali versions use experimental_prefetch_to_device
            # for new dali versions use  experimental_fetch_to_device
            experimental_fetch_to_device=False,  # experimental_fetch_to_device - không cần nạp trước vì dữ liệu đã ở trên GPU
            experimental_replication_mode=tf.distribute.InputReplicationMode.PER_REPLICA)  # mỗi bản sao mô hình có một dataset riêng

        # map dataset to given strategy and return it
        return strategy.distribute_datasets_from_function(bound_dataset, input_options)  # phân phối dataset cho các GPU
    else:  # trường hợp một GPU
        # single gpu pipeline
        pipeline = data_pipeline(  # khởi tạo pipeline
            batch_size=cfg.HYPER_PARAMETERS.BATCH_SIZE,  # số ảnh mỗi batch
            num_threads=cfg.DATALOADER_WORKERS,  # số luồng CPU nạp dữ liệu
            device="gpu",  # giải mã trên GPU
            device_id=0  # dùng GPU đầu tiên
        )

        # create dataset
        with tf.device('/gpu:0'):  # đặt dataset lên GPU đầu tiên
            data_generator = dali_tf.DALIDataset(  # bọc pipeline DALI thành dataset TensorFlow
                pipeline=pipeline,  # pipeline vừa tạo
                batch_size=cfg.HYPER_PARAMETERS.BATCH_SIZE,  # số ảnh mỗi batch
                output_shapes=shapes,  # kích thước đầu ra
                output_dtypes=dtypes,  # kiểu dữ liệu đầu ra
                device_id=0)  # GPU nhận dữ liệu

        return data_generator  # trả về dataset
