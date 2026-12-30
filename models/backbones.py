"""
Unet3+ backbones
"""
import tensorflow as tf  # framework học sâu TensorFlow
import tensorflow.keras as k  # API Keras, đặt tên ngắn là k
from .unet3plus_utils import conv_block  # khối tích chập dùng chung


def vgg16_backbone(input_layer, ):  # dùng VGG16 làm encoder
    """ VGG-16 backbone as encoder for UNet3P """

    base_model = tf.keras.applications.VGG16(  # khởi tạo VGG16 có sẵn trong Keras
        input_tensor=input_layer,  # dùng layer đầu vào của UNet3+
        weights=None,  # không nạp trọng số ImageNet, huấn luyện từ đầu
        include_top=False  # bỏ các lớp phân loại ở cuối
    )

    # block 1
    e1 = base_model.get_layer("block1_conv2").output  # 320, 320, 64 - đặc trưng tầng 1
    # block 2
    e2 = base_model.get_layer("block2_conv2").output  # 160, 160, 128 - đặc trưng tầng 2
    # block 3
    e3 = base_model.get_layer("block3_conv3").output  # 80, 80, 256 - đặc trưng tầng 3
    # block 4
    e4 = base_model.get_layer("block4_conv3").output  # 40, 40, 512 - đặc trưng tầng 4
    # block 5
    e5 = base_model.get_layer("block5_conv3").output  # 20, 20, 512 - đặc trưng tầng 5

    return [e1, e2, e3, e4, e5]  # trả về 5 mức đặc trưng cho decoder


def vgg19_backbone(input_layer, ):  # dùng VGG19 làm encoder
    """ VGG-19 backbone as encoder for UNet3P """

    base_model = tf.keras.applications.VGG19(  # khởi tạo VGG19 có sẵn trong Keras
        input_tensor=input_layer,  # dùng layer đầu vào của UNet3+
        weights=None,  # không nạp trọng số ImageNet, huấn luyện từ đầu
        include_top=False  # bỏ các lớp phân loại ở cuối
    )

    # block 1
    e1 = base_model.get_layer("block1_conv2").output  # 320, 320, 64 - đặc trưng tầng 1
    # block 2
    e2 = base_model.get_layer("block2_conv2").output  # 160, 160, 128 - đặc trưng tầng 2
    # block 3
    e3 = base_model.get_layer("block3_conv4").output  # 80, 80, 256 - đặc trưng tầng 3
    # block 4
    e4 = base_model.get_layer("block4_conv4").output  # 40, 40, 512 - đặc trưng tầng 4
    # block 5
    e5 = base_model.get_layer("block5_conv4").output  # 20, 20, 512 - đặc trưng tầng 5

    return [e1, e2, e3, e4, e5]  # trả về 5 mức đặc trưng cho decoder


def unet3plus_backbone(input_layer, filters):  # encoder gốc của UNet3+
    """ UNet3+ own backbone """
    """ Encoder"""
    # block 1
    e1 = conv_block(input_layer, filters[0])  # 320*320*64 - hai lớp conv 3x3 trên ảnh đầu vào
    # block 2
    e2 = k.layers.MaxPool2D(pool_size=(2, 2))(e1)  # 160*160*64 - giảm kích thước một nửa
    e2 = conv_block(e2, filters[1])  # 160*160*128 - trích đặc trưng tầng 2
    # block 3
    e3 = k.layers.MaxPool2D(pool_size=(2, 2))(e2)  # 80*80*128 - giảm kích thước một nửa
    e3 = conv_block(e3, filters[2])  # 80*80*256 - trích đặc trưng tầng 3
    # block 4
    e4 = k.layers.MaxPool2D(pool_size=(2, 2))(e3)  # 40*40*256 - giảm kích thước một nửa
    e4 = conv_block(e4, filters[3])  # 40*40*512 - trích đặc trưng tầng 4
    # block 5, bottleneck layer
    e5 = k.layers.MaxPool2D(pool_size=(2, 2))(e4)  # 20*20*512 - giảm kích thước một nửa
    e5 = conv_block(e5, filters[4])  # 20*20*1024 - trích đặc trưng tầng sâu nhất

    return [e1, e2, e3, e4, e5]  # trả về 5 mức đặc trưng cho decoder
