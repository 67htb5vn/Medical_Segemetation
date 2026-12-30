"""
General Utility functions
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import tensorflow as tf  # framework học sâu TensorFlow
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
from .images_utils import image_to_mask_name  # hàm suy ra tên mask từ tên ảnh


def create_directory(path):  # hàm tạo thư mục
    """
    Create Directory if it already does not exist.
    """
    if not os.path.exists(path):  # nếu thư mục chưa tồn tại
        os.makedirs(path)  # tạo thư mục, kể cả các thư mục cha


def join_paths(*paths):  # hàm nối nhiều đoạn đường dẫn
    """
    Concatenate multiple paths.
    """
    return os.path.normpath(os.path.sep.join(path.rstrip(r"\/") for path in paths))  # bỏ dấu gạch ở cuối mỗi đoạn, nối lại rồi chuẩn hóa

def resolve_path(work_dir, path):  # hàm đổi đường dẫn về dạng đầy đủ
    if os.path.isabs(path):  # nếu đã là đường dẫn tuyệt đối
        return path  # giữ nguyên
    return join_paths(work_dir, path)  # nếu là đường dẫn tương đối thì ghép với thư mục gốc

def set_gpus(gpu_ids):  # hàm chọn các GPU mà TensorFlow được dùng
    """
    Change number of visible gpus for tensorflow.
    gpu_ids: Could be integer or list of integers.
    In case Integer: if integer value is -1 then use all available gpus.
    otherwise if positive number, then use given number of gpus.
    In case list of Integer: each integer will be considered as gpu id
    """
    all_gpus = tf.config.experimental.list_physical_devices('GPU')  # danh sách GPU vật lý trên máy
    all_gpus_length = len(all_gpus)  # số lượng GPU
    if isinstance(gpu_ids, int):  # nếu truyền vào một số nguyên
        if gpu_ids == -1:  # -1 nghĩa là dùng tất cả GPU
            gpu_ids = range(all_gpus_length)  # lấy chỉ số của mọi GPU
        else:  # số dương là số lượng GPU muốn dùng
            gpu_ids = min(gpu_ids, all_gpus_length)  # không vượt quá số GPU đang có
            gpu_ids = range(gpu_ids)  # lấy các GPU đầu tiên

    # lấy các GPU theo chỉ số, bỏ qua chỉ số không tồn tại
    selected_gpus = [all_gpus[gpu_id] for gpu_id in gpu_ids if gpu_id < all_gpus_length]

    try:  # thử áp dụng thiết lập GPU
        tf.config.experimental.set_visible_devices(selected_gpus, 'GPU')  # chỉ cho TensorFlow thấy các GPU đã chọn
    except RuntimeError as e:  # lỗi khi TensorFlow đã khởi động GPU trước đó
        # Visible devices must be set at program startup
        print(e)  # in lỗi, không dừng chương trình


def get_gpus_count():  # hàm đếm số GPU đang dùng được
    """
    Return length of available gpus.
    """
    return len(tf.config.experimental.list_logical_devices('GPU'))  # trả về số GPU logic


# def get_data_paths(cfg: DictConfig, mode: str, mask_available: bool):
    """
    Return list of absolute images/mask paths.
    There are two options you can either pass directory path or list.
    In case of directory, it should contain relative path of images/mask
    folder from project root path.
    In case of list of images, every element should contain absolute path
    for each image and mask.
    For prediction, you can set mask path to None if mask are not
    available for visualization.
    """

    # read images from directory
    if isinstance(cfg.DATASET[mode].IMAGES_PATH, str):  # (bản cũ, không bao giờ chạy vì nằm sau return) nếu đường dẫn là thư mục
        # has only images name not full path
        images_paths = os.listdir(  # (bản cũ) liệt kê tên file ảnh
            join_paths(  # (bản cũ) ghép đường dẫn thư mục ảnh
                cfg.WORK_DIR,  # (bản cũ) thư mục gốc của dự án
                cfg.DATASET[mode].IMAGES_PATH  # (bản cũ) đường dẫn ảnh trong config
            )
        )

        if mask_available:  # (bản cũ) nếu có mask thật
            mask_paths = [  # (bản cũ) danh sách tên mask
                image_to_mask_name(image_name) for image_name in images_paths  # (bản cũ) suy ra tên mask từ tên ảnh
            ]
            # create full mask paths from folder
            mask_paths = [  # (bản cũ) danh sách đường dẫn mask đầy đủ
                join_paths(  # (bản cũ) ghép đường dẫn
                    cfg.WORK_DIR,  # (bản cũ) thư mục gốc của dự án
                    cfg.DATASET[mode].MASK_PATH,  # (bản cũ) thư mục chứa mask
                    mask_name  # (bản cũ) tên file mask
                ) for mask_name in mask_paths  # (bản cũ) lặp qua từng tên mask
            ]

        # create full images paths from folder
        images_paths = [  # (bản cũ) danh sách đường dẫn ảnh đầy đủ
            join_paths(  # (bản cũ) ghép đường dẫn
                cfg.WORK_DIR,  # (bản cũ) thư mục gốc của dự án
                cfg.DATASET[mode].IMAGES_PATH,  # (bản cũ) thư mục chứa ảnh
                image_name  # (bản cũ) tên file ảnh
            ) for image_name in images_paths  # (bản cũ) lặp qua từng tên ảnh
        ]
    else:  # (bản cũ) nếu config truyền vào một danh sách
        # read images and mask from absolute paths given in list
        images_paths = list(cfg.DATASET[mode].IMAGES_PATH)  # (bản cũ) dùng trực tiếp danh sách đường dẫn ảnh
        if mask_available:  # (bản cũ) nếu có mask thật
            mask_paths = list(cfg.DATASET[mode].MASK_PATH)  # (bản cũ) dùng trực tiếp danh sách đường dẫn mask

    if mask_available:  # (bản cũ) nếu có mask thật
        return images_paths, mask_paths  # (bản cũ) trả về đường dẫn ảnh và mask
    else:  # (bản cũ) nếu không có mask
        return images_paths,  # (bản cũ) chỉ trả về đường dẫn ảnh

def get_data_paths(cfg: DictConfig, mode: str, mask_available: bool):  # hàm lấy đường dẫn ảnh và mask, mode là "TRAIN" hoặc "VAL"

    if isinstance(cfg.DATASET[mode].IMAGES_PATH, str):  # nếu config khai báo đường dẫn thư mục

        images_dir = resolve_path(  # đường dẫn đầy đủ của thư mục ảnh
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.DATASET[mode].IMAGES_PATH  # đường dẫn ảnh trong config
        )

        images_names = os.listdir(images_dir)  # liệt kê tên file ảnh

        images_paths = [  # danh sách đường dẫn ảnh đầy đủ
            join_paths(images_dir, image_name)  # ghép thư mục với tên ảnh
            for image_name in images_names  # lặp qua từng tên ảnh
        ]

        if mask_available:  # nếu có mask thật
            masks_dir = resolve_path(  # đường dẫn đầy đủ của thư mục mask
                cfg.WORK_DIR,  # thư mục gốc của dự án
                cfg.DATASET[mode].MASK_PATH  # đường dẫn mask trong config
            )

            mask_paths = [  # danh sách đường dẫn mask, cùng thứ tự với ảnh
                join_paths(  # ghép đường dẫn
                    masks_dir,  # thư mục chứa mask
                    image_to_mask_name(image_name)  # suy ra tên mask từ tên ảnh
                )
                for image_name in images_names  # lặp qua từng tên ảnh
            ]

    else:  # nếu config khai báo danh sách đường dẫn
        images_paths = list(cfg.DATASET[mode].IMAGES_PATH)  # dùng trực tiếp danh sách đường dẫn ảnh

        if mask_available:  # nếu có mask thật
            mask_paths = list(cfg.DATASET[mode].MASK_PATH)  # dùng trực tiếp danh sách đường dẫn mask

    if mask_available:  # nếu có mask thật
        return images_paths, mask_paths  # trả về đường dẫn ảnh và mask
    else:  # nếu không có mask
        return images_paths,  # chỉ trả về đường dẫn ảnh (dạng tuple)

def suppress_warnings():  # hàm giảm bớt cảnh báo khi chạy
    """
    Suppress TensorFlow warnings.
    """
    import logging  # thư viện ghi log của Python
    logging.getLogger('tensorflow').setLevel(logging.ERROR)  # TensorFlow chỉ in lỗi nghiêm trọng
    logging.getLogger('dali').setLevel(logging.ERROR)  # DALI chỉ in lỗi nghiêm trọng
    os.environ["KMP_AFFINITY"] = "noverbose"  # tắt log của thư viện OpenMP
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # tắt log từ phần C++ của TensorFlow
    import tensorflow as tf  # nạp TensorFlow sau khi đặt biến môi trường
    tf.autograph.set_verbosity(3)  # đặt mức log chi tiết của AutoGraph là 3
