"""
Utility functions for image processing
"""
import numpy as np  # thư viện tính toán mảng số học
import cv2  # OpenCV: đọc, ghi và xử lý ảnh
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
import matplotlib.pyplot as plt  # thư viện vẽ hình
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường


def read_image(img_path, color_mode):  # hàm đọc ảnh từ đĩa
    """
    Read and return image as np array from given path.
    In case of color image, it returns image in BGR mode.
    """
    return cv2.imread(img_path, color_mode)  # color_mode quyết định đọc ảnh màu hay ảnh xám


def resize_image(img, height, width, resize_method=cv2.INTER_CUBIC):  # hàm đổi kích thước ảnh, mặc định nội suy bậc ba
    """
    Resize image
    """
    return cv2.resize(img, dsize=(width, height), interpolation=resize_method)  # OpenCV nhận kích thước theo thứ tự (rộng, cao)


def prepare_image(path: str, resize: DictConfig, normalize_type: str):  # hàm chuẩn bị ảnh đầu vào cho mô hình
    """
    Prepare image for model.
    read image --> resize --> normalize --> return as float32
    """
    image = read_image(path, cv2.IMREAD_COLOR)  # đọc ảnh màu (thứ tự kênh BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # đổi thứ tự kênh từ BGR sang RGB

    if resize.VALUE:  # nếu config yêu cầu đổi kích thước
        # TODO verify image resizing method
        image = resize_image(image, resize.HEIGHT, resize.WIDTH, cv2.INTER_AREA)  # INTER_AREA phù hợp khi thu nhỏ ảnh

    if normalize_type == "normalize":  # nếu chọn kiểu tiền xử lý "normalize"
        image = image / 255.0  # đưa pixel về khoảng 0-1

    image = image.astype(np.float32)  # đổi sang kiểu float32

    return image  # trả về ảnh đã xử lý


def prepare_mask(path: str, resize: dict, normalize_mask: dict):  # hàm chuẩn bị mask cho mô hình
    """
        Prepare mask for model.
        read mask --> resize --> normalize --> return as int32
        """
    mask = read_image(path, cv2.IMREAD_GRAYSCALE)  # đọc mask dạng ảnh xám

    if resize.VALUE:  # nếu config yêu cầu đổi kích thước
        mask = resize_image(mask, resize.HEIGHT, resize.WIDTH, cv2.INTER_NEAREST)  # nội suy láng giềng gần nhất để giữ nguyên nhãn

    if normalize_mask.VALUE:  # nếu config yêu cầu chuẩn hóa mask
        mask = mask / normalize_mask.NORMALIZE_VALUE  # chia cho giá trị khai báo trong config (ví dụ 255)

    mask = mask.astype(np.int32)  # đổi sang kiểu số nguyên

    return mask  # trả về mask đã xử lý


def image_to_mask_name(image_name: str):  # hàm suy ra tên file mask từ tên file ảnh
    """
    Convert image file name to it's corresponding mask file name e.g.
    image name     -->     mask name
    image_28_0.png         mask_28_0.png
    replace image with mask
    """
    # #trường hợp masks và images cùng tên
    # return image_name.replace('image', 'mask')
    
    #trường hợp khác tên
    name = os.path.splitext(image_name)[0]  # bỏ phần đuôi file, ví dụ .jpg
    return name + ".png"  # mask cùng tên với ảnh nhưng luôn có đuôi .png


def postprocess_mask(mask, classes, output_type=np.int32):  # hàm đổi xác suất dự đoán thành nhãn
    """
    Post process model output.
    Covert probabilities into indexes based on maximum value.
    """
    if classes == 1:  # phân đoạn nhị phân
        mask = np.where(mask > .5, 1.0, 0.0)  # xác suất > 0.5 thành 1, còn lại thành 0
    else:  # phân đoạn nhiều lớp
        mask = np.argmax(mask, axis=-1)  # chọn lớp có xác suất cao nhất
    return mask.astype(output_type)  # trả về mask theo kiểu dữ liệu yêu cầu


def denormalize_mask(mask, classes):  # hàm đổi nhãn sang giá trị sáng để hiển thị
    """
    Denormalize mask by multiplying each class with higher
    integer (255 / classes) for better visualization.
    """
    mask = mask * (255 / classes)  # nhân nhãn với 255 / số lớp
    return mask.astype(np.int32)  # đổi về kiểu số nguyên


def display(display_list, show_true_mask=False):  # hàm hiển thị các ảnh cạnh nhau
    """
    Show list of images. it could be
    either [image, true_mask, predicted_mask] or [image, predicted_mask].
    Set show_true_mask to True if true mask is available or vice versa
    """
    if show_true_mask:  # nếu có mask thật
        title_list = ('Input Image', 'True Mask', 'Predicted Mask')  # tiêu đề cho 3 ảnh
        plt.figure(figsize=(12, 4))  # khung hình rộng cho 3 ảnh
    else:  # nếu không có mask thật
        title_list = ('Input Image', 'Predicted Mask')  # tiêu đề cho 2 ảnh
        plt.figure(figsize=(8, 4))  # khung hình cho 2 ảnh

    for i in range(len(display_list)):  # duyệt từng ảnh cần hiển thị
        plt.subplot(1, len(display_list), i + 1)  # chọn ô thứ i + 1 trên một hàng
        if title_list is not None:  # nếu có danh sách tiêu đề
            plt.title(title_list[i])  # đặt tiêu đề cho ô
        if len(np.squeeze(display_list[i]).shape) == 2:  # ảnh 2 chiều (ảnh xám hoặc mask)
            plt.imshow(np.squeeze(display_list[i]), cmap='gray')  # vẽ bằng thang màu xám
            plt.axis('on')  # hiển thị trục tọa độ
        else:  # ảnh màu 3 kênh
            plt.imshow(np.squeeze(display_list[i]))  # vẽ ảnh màu
            plt.axis('on')  # hiển thị trục tọa độ
    plt.show()  # hiện hình ra màn hình
