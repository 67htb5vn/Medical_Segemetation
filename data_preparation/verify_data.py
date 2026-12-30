"""
Verify for each image corresponding mask exist or not.
Check against both train and val data
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import sys  # thư viện truy cập các biến/hàm hệ thống của Python
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
from tqdm import tqdm  # thanh tiến trình cho vòng lặp

sys.path.append(os.path.abspath("./"))  # thêm thư mục đang chạy vào đường dẫn tìm module
from utils.general_utils import join_paths  # hàm nối đường dẫn
from utils.images_utils import image_to_mask_name  # hàm suy ra tên mask từ tên ảnh


def check_image_and_mask(cfg, mode):  # hàm kiểm tra cặp ảnh - mask, mode là "TRAIN" hoặc "VAL"
    """
    Check and print names of those images whose mask are not found.
    """
    images_path = cfg.DATASET[mode].IMAGES_PATH  # thư mục chứa ảnh
    mask_path   = cfg.DATASET[mode].MASK_PATH  # thư mục chứa mask

    all_images = os.listdir(images_path)  # liệt kê tất cả file ảnh

    both_found = True  # giả định ban đầu là đủ cả ảnh và mask
    for image in tqdm(all_images):  # duyệt từng ảnh, có thanh tiến trình
        mask_name = image_to_mask_name(image)  # tên file mask tương ứng
        if not (  # nếu thiếu một trong hai file
                os.path.exists(  # kiểm tra file ảnh có tồn tại
                    join_paths(images_path, image)  # đường dẫn đầy đủ của ảnh
                ) and  # và
                os.path.exists(  # kiểm tra file mask có tồn tại
                    join_paths(mask_path, mask_name)  # đường dẫn đầy đủ của mask
                )
        ):
            print(f"{mask_name} did not found against {image}")  # in tên mask bị thiếu
            both_found = False  # đánh dấu là dữ liệu bị thiếu

    return both_found  # True nếu mọi ảnh đều có mask


def verify_data(cfg: DictConfig):  # hàm kiểm tra cả tập train và validation
    """
    For both train and val data, check for each image its
    corresponding mask exist or not. If not then stop the program.
    """
    # dừng chương trình nếu tập train thiếu mask
    assert check_image_and_mask(cfg, "TRAIN"), \
        "Train images and mask should be same in length"  # nội dung thông báo lỗi

    # dừng chương trình nếu tập validation thiếu mask
    assert check_image_and_mask(cfg, "VAL"), \
        "Validation images and mask should be same in length"  # nội dung thông báo lỗi
