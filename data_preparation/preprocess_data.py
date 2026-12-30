"""
Convert LiTS 2017 (Liver Tumor Segmentation) data into UNet3+ data format
LiTS: https://competitions.codalab.org/competitions/17094
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import sys  # thư viện truy cập các biến/hàm hệ thống của Python
from glob import glob  # tìm file theo mẫu tên
from pathlib import Path  # xử lý đường dẫn file
from tqdm import tqdm  # thanh tiến trình cho vòng lặp
import numpy as np  # thư viện tính toán mảng số học
import multiprocessing as mp  # thư viện đa tiến trình (hiện không dùng trong file này)
import cv2  # OpenCV: đọc, ghi và xử lý ảnh
import nibabel as nib  # đọc ảnh y khoa định dạng NIfTI (.nii)
import hydra  # thư viện quản lý cấu hình bằng file YAML
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml

sys.path.append(os.path.abspath("./"))  # thêm thư mục đang chạy vào đường dẫn tìm module
from utils.general_utils import create_directory, join_paths  # hàm tạo thư mục và nối đường dẫn
from utils.images_utils import resize_image  # hàm đổi kích thước ảnh


# def read_nii(filepath):
#     """
#     Reads .nii file and returns pixel array
#     """
#     ct_scan = nib.load(filepath).get_fdata()
#     # in both train and test set, especially on train scan 130
#     ct_scan = np.rot90(np.array(ct_scan))
#     return ct_scan

# def read_nii(filepath):
#     scan = nib.load(filepath).get_fdata()
#     scan = np.asarray(scan)

#     # đảm bảo thứ tự (H, W, D)
#     if scan.shape[0] != scan.shape[1]:
#         scan = np.transpose(scan, (1, 0, 2))

#     return scan

def read_nii(filepath):  # hàm đọc file .nii và trả về mảng 3 chiều
    scan = nib.load(filepath).get_fdata()  # nạp file và lấy giá trị pixel
    scan = np.asarray(scan)  # chuyển sang mảng numpy

    # LiTS thường có dạng (D, H, W)
    if scan.shape[0] < scan.shape[1]:  # chiều đầu nhỏ hơn chiều thứ hai thì coi như đó là chiều lát cắt
        scan = np.transpose(scan, (1, 2, 0))  # -> (H, W, D) - chuyển chiều lát cắt về cuối

    return scan  # trả về khối ảnh

def crop_center(img, croph, cropw):  # hàm cắt vùng giữa của ảnh
    """
    Center crop on given height and width
    """
    height, width = img.shape[:2]  # chiều cao và chiều rộng của ảnh
    starth = height // 2 - (croph // 2)  # vị trí bắt đầu cắt theo chiều cao
    startw = width // 2 - (cropw // 2)  # vị trí bắt đầu cắt theo chiều rộng
    return img[starth:starth + croph, startw:startw + cropw, :]  # trả về vùng ở giữa, giữ nguyên số kênh


def linear_scale(img):  # hàm đưa giá trị pixel về dải 0-255
    """
    First convert image to range of 0-1 and them scale to 255
    """
    img = (img - img.min(axis=(0, 1))) / (img.max(axis=(0, 1)) - img.min(axis=(0, 1)))  # chuẩn hóa min-max từng lát cắt về 0-1
    return img * 255  # nhân lên dải 0-255


def clip_scan(img, min_value, max_value):  # hàm giới hạn giá trị pixel
    """
    Clip scan to given range
    """
    return np.clip(img, min_value, max_value)  # giá trị ngoài khoảng được đưa về min hoặc max


def resize_scan(scan, new_height, new_width, scan_type):  # hàm đổi kích thước mọi lát cắt
    H, W, D = scan.shape  # chiều cao, chiều rộng và số lát cắt
    resized_scan = np.zeros((new_height, new_width, D), dtype=scan.dtype)  # mảng rỗng chứa kết quả

    for i in range(D):  # duyệt từng lát cắt
        slice_2d = scan[:, :, i]  # lấy lát cắt thứ i

        if scan_type == "image":  # nếu là ảnh CT
            resized_slice = resize_image(  # đổi kích thước lát cắt
                slice_2d,  # lát cắt đầu vào
                new_height,  # chiều cao mới
                new_width,  # chiều rộng mới
                cv2.INTER_CUBIC  # nội suy bậc ba cho ảnh mượt
            )
        else:  # mask - mask cần giữ nguyên giá trị nhãn
            resized_slice = cv2.resize(  # đổi kích thước lát cắt mask
                slice_2d,  # lát cắt đầu vào
                (new_width, new_height),  # OpenCV nhận kích thước theo thứ tự (rộng, cao)
                interpolation=cv2.INTER_NEAREST  # nội suy láng giềng gần nhất, không sinh nhãn mới
            )
            # ÉP NHÃN LẠI CHO CHẮC
            resized_slice = (resized_slice > 0).astype(np.uint8)  # pixel > 0 thành 1, còn lại thành 0

        resized_scan[:, :, i] = resized_slice  # lưu lát cắt vào kết quả

    return resized_scan  # trả về khối ảnh đã đổi kích thước


def save_images(scan, save_path, img_index):  # hàm lưu mỗi lát cắt thành một ảnh 3 kênh
    """
    Based on UNet3+ requirement "input image had three channels, including
    the slice to be segmented and the upper and lower slices, which was
    cropped to 320×320" save each scan as separate image with previous and
    next scan concatenated.
    """
    scan_shape = scan.shape  # kích thước khối ảnh
    for index in range(scan_shape[-1]):  # duyệt từng lát cắt
        before_index = index - 1 if (index - 1) > 0 else 0  # lát cắt liền trước (ở đầu khối thì dùng lát 0)
        after_index = index + 1 if (index + 1) < scan_shape[-1] else scan_shape[-1] - 1  # lát cắt liền sau (ở cuối khối thì dùng lát cuối)

        new_img_path = join_paths(save_path, f"image_{img_index}_{index}.png")  # tên file: image_<số ca>_<số lát>.png
        new_image = np.stack(  # ghép 3 lát cắt liên tiếp thành 3 kênh màu
            (
                scan[:, :, before_index],  # kênh 1: lát trước
                scan[:, :, index],  # kênh 2: lát hiện tại (lát cần phân đoạn)
                scan[:, :, after_index]  # kênh 3: lát sau
            )
            , axis=-1)  # ghép theo chiều kênh ở cuối
        new_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2BGR)  # RGB to BGR - OpenCV lưu ảnh theo thứ tự BGR
        cv2.imwrite(new_img_path, new_image)  # save the images as .png - ghi ảnh ra đĩa


def save_mask(scan, save_path, mask_index):  # hàm lưu mỗi lát cắt mask thành một ảnh
    """
    Save each scan as separate mask
    """
    for index in range(scan.shape[-1]):  # duyệt từng lát cắt
        new_mask_path = join_paths(save_path, f"mask_{mask_index}_{index}.png")  # tên file: mask_<số ca>_<số lát>.png
        cv2.imwrite(new_mask_path, scan[:, :, index])  # save grey scale image - ghi mask ra đĩa


def extract_image(cfg, image_path, save_path, scan_type="image", ):  # hàm xử lý một file .nii
    """
    Extract image from given scan path
    """
    _, index = str(Path(image_path).stem).split("-")  # lấy số ca từ tên file, ví dụ volume-28 --> 28

    scan = read_nii(image_path)  # đọc khối ảnh
    scan = resize_scan(  # đổi kích thước mọi lát cắt
        scan,  # khối ảnh đầu vào
        cfg.DATA_PREPARATION.RESIZED_HEIGHT,  # chiều cao mới
        cfg.DATA_PREPARATION.RESIZED_WIDTH,  # chiều rộng mới
        scan_type  # "image" hoặc "mask"
    )
    if scan_type == "image":  # nếu là ảnh CT
        scan = clip_scan(  # giới hạn giá trị pixel (HU)
            scan,  # khối ảnh đầu vào
            cfg.DATA_PREPARATION.SCAN_MIN_VALUE,  # ngưỡng dưới
            cfg.DATA_PREPARATION.SCAN_MAX_VALUE  # ngưỡng trên
        )
        scan = linear_scale(scan)  # đưa giá trị về dải 0-255
        scan = np.uint8(scan)  # đổi sang số nguyên 8 bit để lưu PNG
        save_images(scan, save_path, index)  # lưu các lát cắt ảnh
    else:  # nếu là mask
        # 0 for background/non-lesion, 1 for liver, 2 for lesion/tumor
        # merging label 2 into label 1, because lesion/tumor is part of liver
        scan = (scan > 0).astype(np.uint8) * 255  # gan và khối u thành 255, nền thành 0
        save_mask(scan, save_path, index)  # lưu các lát cắt mask


def extract_images(cfg, images_path, save_path, scan_type="image"):  # hàm xử lý danh sách file .nii
    for image_path in tqdm(images_path):  # duyệt từng file, có thanh tiến trình
        extract_image(cfg, image_path, save_path, scan_type)  # xử lý một file


@hydra.main(version_base=None, config_path="../configs", config_name="config")  # Hydra tự đọc configs/config.yaml và truyền vào cfg
def preprocess_lits_data(cfg: DictConfig):  # hàm chính tiền xử lý bộ dữ liệu LiTS
    """
    Preprocess LiTS 2017 (Liver Tumor Segmentation) data by extractions
    images and mask into UNet3+ data format
    """
    print("WORK_DIR =", cfg.WORK_DIR)  # in thư mục gốc để kiểm tra
    train_images_names = glob(  # tìm các file ảnh CT của tập train
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.DATA_PREPARATION.SCANS_TRAIN_DATA_PATH,  # thư mục dữ liệu train gốc
            "volume-*.nii"  # mẫu tên file ảnh CT
        )
    )
    train_mask_names = glob(  # tìm các file mask của tập train
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.DATA_PREPARATION.SCANS_TRAIN_DATA_PATH,  # thư mục dữ liệu train gốc
            "segmentation-*.nii"  # mẫu tên file mask
        )
    )

    # số file ảnh và mask của tập train phải bằng nhau
    assert len(train_images_names) == len(train_mask_names), \
        "Train volumes and segmentations are not same in length"  # nội dung thông báo lỗi

    val_images_names = glob(  # tìm các file ảnh CT của tập validation
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.DATA_PREPARATION.SCANS_VAL_DATA_PATH,  # thư mục dữ liệu validation gốc
            "volume-*.nii"  # mẫu tên file ảnh CT
        )
    )
    val_mask_names = glob(  # tìm các file mask của tập validation
        join_paths(  # ghép đường dẫn đầy đủ
            cfg.WORK_DIR,  # thư mục gốc của dự án
            cfg.DATA_PREPARATION.SCANS_VAL_DATA_PATH,  # thư mục dữ liệu validation gốc
            "segmentation-*.nii"  # mẫu tên file mask
        )
    )
    # số file ảnh và mask của tập validation phải bằng nhau
    assert len(val_images_names) == len(val_mask_names), \
        "Validation volumes and segmentations are not same in length"  # nội dung thông báo lỗi

    train_images_names = sorted(train_images_names)  # sắp xếp tên file ảnh train
    train_mask_names = sorted(train_mask_names)  # sắp xếp tên file mask train
    val_images_names = sorted(val_images_names)  # sắp xếp tên file ảnh validation
    val_mask_names = sorted(val_mask_names)  # sắp xếp tên file mask validation

    train_images_path = join_paths(  # nơi lưu ảnh train sau xử lý
        cfg.WORK_DIR, cfg.DATASET.TRAIN.IMAGES_PATH  # thư mục gốc + đường dẫn trong config
    )
    train_mask_path = join_paths(  # nơi lưu mask train sau xử lý
        cfg.WORK_DIR, cfg.DATASET.TRAIN.MASK_PATH  # thư mục gốc + đường dẫn trong config
    )
    val_images_path = join_paths(  # nơi lưu ảnh validation sau xử lý
        cfg.WORK_DIR, cfg.DATASET.VAL.IMAGES_PATH  # thư mục gốc + đường dẫn trong config
    )
    val_mask_path = join_paths(  # nơi lưu mask validation sau xử lý
        cfg.WORK_DIR, cfg.DATASET.VAL.MASK_PATH  # thư mục gốc + đường dẫn trong config
    )

    create_directory(train_images_path)  # tạo thư mục ảnh train
    create_directory(train_mask_path)  # tạo thư mục mask train
    create_directory(val_images_path)  # tạo thư mục ảnh validation
    create_directory(val_mask_path)  # tạo thư mục mask validation

    print("\nExtracting train images")  # thông báo đang xử lý ảnh train
    extract_images(  # tách và lưu ảnh train
        cfg, train_images_names, train_images_path, scan_type="image"  # danh sách file nguồn, nơi lưu và loại dữ liệu
    )
    print("\nExtracting train mask")  # thông báo đang xử lý mask train
    extract_images(  # tách và lưu mask train
        cfg, train_mask_names, train_mask_path, scan_type="mask"  # danh sách file nguồn, nơi lưu và loại dữ liệu
    )
    print("\nExtracting val images")  # thông báo đang xử lý ảnh validation
    extract_images(  # tách và lưu ảnh validation
        cfg, val_images_names, val_images_path, scan_type="image"  # danh sách file nguồn, nơi lưu và loại dữ liệu
    )
    print("\nExtracting val mask")  # thông báo đang xử lý mask validation
    extract_images(  # tách và lưu mask validation
        cfg, val_mask_names, val_mask_path, scan_type="mask"  # danh sách file nguồn, nơi lưu và loại dữ liệu
    )


if __name__ == '__main__':  # chỉ chạy khi file được thực thi trực tiếp
    preprocess_lits_data()  # gọi hàm tiền xử lý
