"""
Tensorflow data generator class.
"""
import tensorflow as tf  # framework học sâu TensorFlow
import numpy as np  # thư viện tính toán mảng số học
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml

from utils.general_utils import get_data_paths  # hàm lấy danh sách đường dẫn ảnh và mask
from utils.images_utils import prepare_image, prepare_mask  # hàm đọc và tiền xử lý ảnh, mask


class DataGenerator(tf.keras.utils.Sequence):  # kế thừa Sequence của Keras để nạp dữ liệu theo batch
    """
    Generate batches of data for model by reading images and their
    corresponding masks using TensorFlow Sequence Generator.
    There are two options you can either pass directory path or list.
    In case of directory, it should contain relative path of images/mask
    folder from project root path.
    In case of list of images, every element should contain absolute path
    for each image and mask.
    Because this generator is also used for prediction, so during testing you can
    set mask path to None if mask are not available for visualization.
    """

    def __init__(self, cfg: DictConfig, mode: str):  # mode là "TRAIN" hoặc "VAL"
        """
        Initialization
        """
        self.cfg = cfg  # lưu cấu hình
        self.mode = mode  # lưu chế độ
        self.batch_size = self.cfg.HYPER_PARAMETERS.BATCH_SIZE  # lưu batch size
        # set seed for reproducibility
        np.random.seed(cfg.SEED)  # cố định seed để kết quả lặp lại được

        # check mask are available or not
        self.mask_available = False if cfg.DATASET[mode].MASK_PATH is None or str(  # False nếu MASK_PATH để trống hoặc là "none"
            cfg.DATASET[mode].MASK_PATH).lower() == "none" else True  # so sánh không phân biệt chữ hoa, chữ thường

        data_paths = get_data_paths(cfg, mode, self.mask_available)  # lấy đường dẫn ảnh và mask

        self.images_paths = data_paths[0]  # danh sách đường dẫn ảnh
        if self.mask_available:  # nếu có mask thật
            self.mask_paths = data_paths[1]  # danh sách đường dẫn mask

        # self.images_paths.sort()  # no need for sorting

        self.on_epoch_end()  # tạo thứ tự ảnh lần đầu

    def __len__(self):  # Keras gọi để biết số batch mỗi epoch
        """
        Denotes the number of batches per epoch
        """
        # Tensorflow problem: on_epoch_end is not being called at the end
        # of each epoch, so forcing on_epoch_end call
        self.on_epoch_end()  # tạo lại thứ tự ảnh
        return int(  # đổi kết quả sang số nguyên
            np.floor(  # làm tròn xuống, bỏ batch cuối nếu bị thiếu ảnh
                len(self.images_paths) / self.batch_size  # tổng số ảnh / batch size
            )
        )

    def on_epoch_end(self):  # cập nhật thứ tự ảnh sau mỗi epoch
        """
        Updates indexes after each epoch
        """
        self.indexes = np.arange(len(self.images_paths))  # tạo dãy chỉ số 0, 1, 2, ...
        if self.cfg.PREPROCESS_DATA.SHUFFLE[self.mode].VALUE:  # nếu config yêu cầu xáo trộn
            np.random.shuffle(self.indexes)  # xáo trộn thứ tự ảnh

    def __getitem__(self, index):  # Keras gọi để lấy batch thứ index
        """
        Generate one batch of data
        """
        # Generate indexes of the batch
        indexes = self.indexes[  # lấy các chỉ số ảnh thuộc batch này
                  index * self.batch_size:(index + 1) * self.batch_size  # từ vị trí đầu đến vị trí cuối của batch
                  ]

        # Generate data
        return self.__data_generation(indexes)  # đọc dữ liệu và trả về batch

    def __data_generation(self, indexes):  # đọc ảnh và mask theo danh sách chỉ số
        """
        Generates batch data
        """

        # create empty array to store batch data
        batch_images = np.zeros(  # mảng rỗng chứa batch ảnh
            (
                self.cfg.HYPER_PARAMETERS.BATCH_SIZE,  # số ảnh mỗi batch
                self.cfg.INPUT.HEIGHT,  # chiều cao
                self.cfg.INPUT.WIDTH,  # chiều rộng
                self.cfg.INPUT.CHANNELS  # số kênh ảnh
            )
        ).astype(np.float32)  # dùng kiểu float32

        if self.mask_available:  # nếu có mask thật
            batch_masks = np.zeros(  # mảng rỗng chứa batch mask
                (
                    self.cfg.HYPER_PARAMETERS.BATCH_SIZE,  # số mask mỗi batch
                    self.cfg.INPUT.HEIGHT,  # chiều cao
                    self.cfg.INPUT.WIDTH,  # chiều rộng
                    self.cfg.OUTPUT.CLASSES  # số lớp đầu ra
                )
            ).astype(np.float32)  # dùng kiểu float32

        for i, index in enumerate(indexes):  # i: vị trí trong batch, index: vị trí trong danh sách ảnh
            # extract path from list
            img_path = self.images_paths[int(index)]  # đường dẫn ảnh
            if self.mask_available:  # nếu có mask thật
                mask_path = self.mask_paths[int(index)]  # đường dẫn mask tương ứng

            # prepare image for model by resizing and preprocessing it
            image = prepare_image(  # đọc và tiền xử lý ảnh
                img_path,  # đường dẫn ảnh
                self.cfg.PREPROCESS_DATA.RESIZE,  # cấu hình đổi kích thước
                self.cfg.PREPROCESS_DATA.IMAGE_PREPROCESSING_TYPE,  # kiểu chuẩn hóa ảnh
            )

            if self.mask_available:  # nếu có mask thật
                # prepare image for model by resizing and preprocessing it
                mask = prepare_mask(  # đọc và tiền xử lý mask
                    mask_path,  # đường dẫn mask
                    self.cfg.PREPROCESS_DATA.RESIZE,  # cấu hình đổi kích thước
                    self.cfg.PREPROCESS_DATA.NORMALIZE_MASK,  # cấu hình chuẩn hóa mask
                )

                mask = (mask > 0).astype(np.int32)  # đưa mask về nhị phân: pixel > 0 thành 1

            # numpy to tensorflow conversion
            if self.mask_available:  # nếu có mask thật
                image, mask = tf.numpy_function(  # chuyển ảnh và mask từ numpy sang tensor
                    self.tf_func,  # hàm trả lại nguyên dữ liệu
                    [image, mask],  # dữ liệu đầu vào
                    [tf.float32, tf.int32]  # kiểu dữ liệu đầu ra
                )
            else:  # nếu không có mask
                image = tf.numpy_function(  # chỉ chuyển ảnh sang tensor
                    self.tf_func,  # hàm trả lại nguyên dữ liệu
                    [image, ],  # dữ liệu đầu vào
                    [tf.float32, ]  # kiểu dữ liệu đầu ra
                )

            # set shape attributes which was lost during Tf conversion
            image.set_shape(  # khai báo lại kích thước của ảnh
                [
                    self.cfg.INPUT.HEIGHT,  # chiều cao
                    self.cfg.INPUT.WIDTH,  # chiều rộng
                    self.cfg.INPUT.CHANNELS  # số kênh ảnh
                ]
            )
            batch_images[i] = image  # đưa ảnh vào batch

            if self.mask_available:  # nếu có mask thật
                # height x width --> height x width x output classes
                if self.cfg.OUTPUT.CLASSES == 1:  # phân đoạn nhị phân
                    mask = tf.expand_dims(mask, axis=-1)  # thêm chiều kênh: (H, W) --> (H, W, 1)
                else:  # phân đoạn nhiều lớp
                    # convert mask into one hot vectors
                    mask = tf.one_hot(  # đổi chỉ số lớp thành vector one-hot
                        mask,  # mask đầu vào
                        self.cfg.OUTPUT.CLASSES,  # số lớp
                        dtype=tf.int32  # kiểu số nguyên
                    )
                mask.set_shape(  # khai báo lại kích thước của mask
                    [
                        self.cfg.INPUT.HEIGHT,  # chiều cao
                        self.cfg.INPUT.WIDTH,  # chiều rộng
                        self.cfg.OUTPUT.CLASSES  # số lớp đầu ra
                    ]
                )
                batch_masks[i] = mask  # đưa mask vào batch

        if self.mask_available:  # nếu có mask thật
            return batch_images, batch_masks  # trả về batch ảnh và batch mask
        else:  # nếu không có mask
            return batch_images,  # chỉ trả về batch ảnh (dạng tuple)

    @staticmethod  # hàm tĩnh, không cần đối tượng self
    def tf_func(*args):  # hàm phụ dùng cho tf.numpy_function
        return args  # trả lại nguyên các tham số đầu vào
