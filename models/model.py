"""
Returns Unet3+ model
"""
import tensorflow as tf  # framework học sâu TensorFlow
from omegaconf import DictConfig  # kiểu dữ liệu chứa cấu hình đọc từ config.yaml

from .backbones import vgg16_backbone, vgg19_backbone, unet3plus_backbone  # ba loại encoder có thể chọn
from .unet3plus import unet3plus  # UNet3+ bản cơ bản
from .unet3plus_deep_supervision import unet3plus_deepsup  # UNet3+ có deep supervision
from .unet3plus_deep_supervision_cgm import unet3plus_deepsup_cgm  # UNet3+ có deep supervision và module phân loại (CGM)


def prepare_model(cfg: DictConfig, training=False):  # hàm dựng mô hình; training=True thì trả thêm các đầu ra phụ
    """
    Creates and return model object based on given model type.
    """

    input_shape = [cfg.INPUT.HEIGHT, cfg.INPUT.WIDTH, cfg.INPUT.CHANNELS]  # kích thước ảnh đầu vào [cao, rộng, số kênh]
    input_layer = tf.keras.layers.Input(  # tạo layer đầu vào
        shape=input_shape,  # kích thước đầu vào
        name="input_layer"  # tên layer
    )  # 320*320*3
    filters = [64, 128, 256, 512, 1024]  # số kênh của 5 tầng encoder

    #  create backbone
    if cfg.MODEL.BACKBONE.TYPE == "unet3plus":  # chọn encoder gốc của UNet3+
        backbone_layers = unet3plus_backbone(  # tạo encoder
            input_layer,  # layer đầu vào
            filters  # số kênh của từng tầng
        )
    elif cfg.MODEL.BACKBONE.TYPE == "vgg16":  # chọn encoder VGG16
        backbone_layers = vgg16_backbone(input_layer, )  # tạo encoder VGG16
    elif cfg.MODEL.BACKBONE.TYPE == "vgg19":  # chọn encoder VGG19
        backbone_layers = vgg19_backbone(input_layer, )  # tạo encoder VGG19
    else:  # tên backbone không hợp lệ
        raise ValueError(  # báo lỗi và dừng chương trình
            "Wrong backbone type passed."  # thông báo sai loại backbone
            "\nPlease check config file for possible options."  # nhắc kiểm tra lại file config
        )
    print(f"Using {cfg.MODEL.BACKBONE.TYPE} as a backbone.")  # in tên backbone đang dùng

    if cfg.MODEL.TYPE == "unet3plus":  # chọn UNet3+ cơ bản
        #  training parameter does not matter in this case
        outputs, model_name = unet3plus(  # dựng decoder, nhận về đầu ra và tên mô hình
            backbone_layers,  # 5 mức đặc trưng từ encoder
            cfg.OUTPUT.CLASSES,  # số lớp đầu ra
            filters  # số kênh của từng tầng
        )
    elif cfg.MODEL.TYPE == "unet3plus_deepsup":  # chọn UNet3+ có deep supervision
        outputs, model_name = unet3plus_deepsup(  # dựng decoder, nhận về đầu ra và tên mô hình
            backbone_layers,  # 5 mức đặc trưng từ encoder
            cfg.OUTPUT.CLASSES,  # số lớp đầu ra
            filters,  # số kênh của từng tầng
            training  # có trả thêm đầu ra phụ hay không
        )
    elif cfg.MODEL.TYPE == "unet3plus_deepsup_cgm":  # chọn UNet3+ có deep supervision và CGM
        if cfg.OUTPUT.CLASSES != 1:  # CGM chỉ hỗ trợ một lớp đầu ra
            raise ValueError(  # báo lỗi và dừng chương trình
                "UNet3+ with Deep Supervision and Classification Guided Module"  # tên biến thể mô hình
                "\nOnly works when model output classes are equal to 1"  # lý do: số lớp đầu ra phải bằng 1
            )
        outputs, model_name = unet3plus_deepsup_cgm(  # dựng decoder, nhận về đầu ra và tên mô hình
            backbone_layers,  # 5 mức đặc trưng từ encoder
            cfg.OUTPUT.CLASSES,  # số lớp đầu ra
            filters,  # số kênh của từng tầng
            training  # có trả thêm đầu ra phụ hay không
        )
    else:  # tên mô hình không hợp lệ
        raise ValueError(  # báo lỗi và dừng chương trình
            "Wrong model type passed."  # thông báo sai loại mô hình
            "\nPlease check config file for possible options."  # nhắc kiểm tra lại file config
        )

    return tf.keras.Model(  # đóng gói thành mô hình Keras hoàn chỉnh
        inputs=input_layer,  # đầu vào của mô hình
        outputs=outputs,  # đầu ra của mô hình
        name=model_name  # tên mô hình
    )


if __name__ == "__main__":  # chỉ chạy khi file được thực thi trực tiếp
    """## Test model Compilation,"""
    from omegaconf import OmegaConf  # dùng để tạo cấu hình thử từ dict

    cfg = {  # cấu hình tối thiểu để chạy thử file này
        "WORK_DIR": "H:\\Projects\\UNet3P",  # thư mục gốc của dự án (ví dụ)
        "INPUT": {"HEIGHT": 320, "WIDTH": 320, "CHANNELS": 3},  # kích thước ảnh đầu vào
        "OUTPUT": {"CLASSES": 1},  # số lớp đầu ra
        # available variants are unet3plus, unet3plus_deepsup, unet3plus_deepsup_cgm
        "MODEL": {"TYPE": "unet3plus",  # loại mô hình
                  # available variants are unet3plus, vgg16, vgg19
                  "BACKBONE": {"TYPE": "vgg19", }  # loại encoder
                  }
    }
    unet_3P = prepare_model(OmegaConf.create(cfg), True)  # dựng thử mô hình ở chế độ huấn luyện
    unet_3P.summary()  # in kiến trúc mô hình

    # tf.keras.utils.plot_model(unet_3P, show_layer_names=True, show_shapes=True)

    # unet_3P.save("unet_3P.hdf5")
