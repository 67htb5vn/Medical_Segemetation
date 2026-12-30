"""
Prediction script used to visualize model output
"""
import os  # thư viện thao tác đường dẫn, thư mục và biến môi trường
import hydra  # thư viện quản lý cấu hình bằng file YAML
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml
import numpy as np  # thư viện tính toán mảng số học

from data_generators import tf_data_generator  # bộ sinh dữ liệu viết bằng TensorFlow
from utils.general_utils import join_paths, suppress_warnings  # hàm nối đường dẫn và hàm tắt cảnh báo
from utils.images_utils import display  # hàm hiển thị ảnh và mask cạnh nhau
from utils.images_utils import postprocess_mask, denormalize_mask  # hàm hậu xử lý mask và hàm đổi mask về dải sáng để xem
from models.model import prepare_model  # hàm dựng mô hình UNet3+


def predict(cfg: DictConfig):  # hàm dự đoán và vẽ kết quả
    """
    Predict and visualize given data
    """

    # suppress TensorFlow and DALI warnings
    suppress_warnings()  # gọi hàm tắt cảnh báo

    # set batch size to one
    cfg.HYPER_PARAMETERS.BATCH_SIZE = 1  # xử lý từng ảnh một để dễ hiển thị

    # data generator
    val_generator = tf_data_generator.DataGenerator(cfg, mode="VAL")  # tạo bộ sinh dữ liệu từ tập validation

    # create model
    model = prepare_model(cfg)  # dựng mô hình theo cấu hình (chế độ suy luận)

    # weights model path
    # đường dẫn file trọng số trên Kaggle
    checkpoint_path = "/kaggle/input/datasets/nguyetanhmai/modelmec/unet3p/checkpoint/model_unet3plus.weights.h5"

    # dừng chương trình và báo lỗi nếu không tìm thấy file trọng số
    assert os.path.exists(checkpoint_path), \
        f"Model weight's file does not exist at \n{checkpoint_path}"  # nội dung thông báo lỗi kèm đường dẫn

    # load model weights
    model.load_weights(checkpoint_path, skip_mismatch=True)  # nạp trọng số, bỏ qua layer có kích thước không khớp
    # model.summary()

    # check mask are available or not
    mask_available = True  # mặc định coi như có mask thật
    # nếu MASK_PATH để trống hoặc mang giá trị "none"
    if cfg.DATASET.VAL.MASK_PATH is None or \
            str(cfg.DATASET.VAL.MASK_PATH).lower() == "none":  # so sánh không phân biệt chữ hoa, chữ thường
        mask_available = False  # thì đánh dấu là không có mask thật

    showed_images = 0  # đếm số ảnh đã hiển thị
    for batch_data in val_generator:  # for each batch - duyệt từng batch
        batch_images = batch_data[0]  # phần tử đầu là batch ảnh
        if mask_available:  # nếu có mask thật
            batch_mask = batch_data[1]  # phần tử thứ hai là batch mask

        # make prediction on batch
        batch_predictions = model.predict_on_batch(batch_images)  # dự đoán trên một batch ảnh
        if len(model.outputs) > 1:  # nếu mô hình có nhiều đầu ra (deep supervision)
            batch_predictions = batch_predictions[0]  # chỉ lấy đầu ra chính (d1)

        for index in range(len(batch_images)):  # duyệt từng ảnh trong batch

            image = batch_images[index]  # for each image - lấy một ảnh
            if cfg.SHOW_CENTER_CHANNEL_IMAGE:  # nếu chỉ muốn xem lát cắt ở giữa (dữ liệu LiTS)
                # for UNet3+ show only center channel as image
                image = image[:, :, 1]  # lấy kênh giữa, tức lát cắt đang được phân đoạn

            # do postprocessing on predicted mask
            prediction = batch_predictions[index]  # lấy dự đoán tương ứng với ảnh
            prediction = postprocess_mask(prediction, cfg.OUTPUT.CLASSES)  # chuyển xác suất thành nhãn lớp

            if mask_available:  # nếu có mask thật
                mask = batch_mask[index]  # lấy mask tương ứng với ảnh
                if mask.shape[-1] > 1:  # nếu mask đang ở dạng one-hot (nhiều kênh)
                   mask = np.argmax(mask, axis=-1)  # đổi one-hot về chỉ số lớp
                

            print("image:", image.shape)  # in kích thước ảnh để kiểm tra
            print("mask unique:", np.unique(mask))  # in các nhãn có trong mask thật
            print("prediction unique:", np.unique(prediction))  # in các nhãn có trong mask dự đoán
            
            # if np.unique(mask).shape[0] == 2:
            mask_vis = denormalize_mask(mask, cfg.OUTPUT.CLASSES)  # đổi mask thật sang dải sáng dễ nhìn
            pred_vis = denormalize_mask(prediction, cfg.OUTPUT.CLASSES)  # đổi mask dự đoán sang dải sáng dễ nhìn

            image = np.squeeze(image)  # bỏ các chiều có kích thước 1 của ảnh
            mask_vis = np.squeeze(mask_vis)  # bỏ các chiều có kích thước 1 của mask thật
            pred_vis = np.squeeze(pred_vis)  # bỏ các chiều có kích thước 1 của mask dự đoán

            if mask_available:  # nếu có mask thật
                display([image, mask_vis, pred_vis], show_true_mask=True)  # hiển thị ảnh, mask thật và mask dự đoán
            else:  # nếu không có mask thật
                display([image, pred_vis], show_true_mask=False)  # chỉ hiển thị ảnh và mask dự đoán

            showed_images += 1  # tăng số ảnh đã hiển thị
        # stop after displaying below number of images
        # if showed_images >= 10: break


@hydra.main(version_base=None, config_path="configs", config_name="config")  # Hydra tự đọc configs/config.yaml và truyền vào cfg
def main(cfg: DictConfig):  # hàm chính, nhận cấu hình từ Hydra
    """
    Read config file and pass to prediction method
    """
    predict(cfg)  # chạy hàm dự đoán


if __name__ == "__main__":  # chỉ chạy khi file được thực thi trực tiếp
    main()  # gọi hàm chính
