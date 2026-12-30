"""
UNet3+ with Deep Supervision
"""
import tensorflow as tf  # framework học sâu TensorFlow
import tensorflow.keras as k  # API Keras, đặt tên ngắn là k
from .unet3plus_utils import conv_block  # khối tích chập dùng chung


def unet3plus_deepsup(encoder_layer, output_channels, filters, training=False):  # training=True thì trả thêm 4 đầu ra phụ
    """ UNet_3Plus with Deep Supervision """

    """ Encoder """
    e1 = encoder_layer[0]  # đặc trưng tầng 1: 320*320*64
    e2 = encoder_layer[1]  # đặc trưng tầng 2: 160*160*128
    e3 = encoder_layer[2]  # đặc trưng tầng 3: 80*80*256
    e4 = encoder_layer[3]  # đặc trưng tầng 4: 40*40*512
    e5 = encoder_layer[4]  # đặc trưng tầng 5: 20*20*C (C = 512 với VGG, 1024 với backbone unet3plus)

    """ Decoder """
    cat_channels = filters[0]  # số kênh của mỗi nhánh trước khi ghép (64)
    cat_blocks = len(filters)  # số nhánh được ghép ở mỗi tầng decoder (5)
    upsample_channels = cat_blocks * cat_channels  # số kênh sau khi ghép: 5 * 64 = 320

    """ d4 """
    e1_d4 = k.layers.MaxPool2D(pool_size=(8, 8))(e1)  # 320*320*64 --> 40*40*64: thu nhỏ e1 8 lần
    e1_d4 = conv_block(e1_d4, cat_channels, n=1)  # 40*40*64 --> 40*40*64: conv 3x3, giữ 64 kênh

    e2_d4 = k.layers.MaxPool2D(pool_size=(4, 4))(e2)  # 160*160*128 --> 40*40*128: thu nhỏ e2 4 lần
    e2_d4 = conv_block(e2_d4, cat_channels, n=1)  # 40*40*128 --> 40*40*64: conv 3x3, giảm còn 64 kênh

    e3_d4 = k.layers.MaxPool2D(pool_size=(2, 2))(e3)  # 80*80*256 --> 40*40*256: thu nhỏ e3 2 lần
    e3_d4 = conv_block(e3_d4, cat_channels, n=1)  # 40*40*256 --> 40*40*64: conv 3x3, giảm còn 64 kênh

    e4_d4 = conv_block(e4, cat_channels, n=1)  # 40*40*512 --> 40*40*64: e4 cùng kích thước nên chỉ giảm kênh

    e5_d4 = k.layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(e5)  # 20*20*C --> 40*40*C: phóng to e5 2 lần
    e5_d4 = conv_block(e5_d4, cat_channels, n=1)  # 40*40*C --> 40*40*64: conv 3x3, giảm còn 64 kênh

    d4 = k.layers.concatenate([e1_d4, e2_d4, e3_d4, e4_d4, e5_d4])  # ghép 5 nhánh theo chiều kênh --> 40*40*320
    d4 = conv_block(d4, upsample_channels, n=1)  # 40*40*320 --> 40*40*320: trộn đặc trưng 5 nhánh, tạo d4

    """ d3 """
    e1_d3 = k.layers.MaxPool2D(pool_size=(4, 4))(e1)  # 320*320*64 --> 80*80*64: thu nhỏ e1 4 lần
    e1_d3 = conv_block(e1_d3, cat_channels, n=1)  # 80*80*64 --> 80*80*64: conv 3x3, giữ 64 kênh

    e2_d3 = k.layers.MaxPool2D(pool_size=(2, 2))(e2)  # 160*160*128 --> 80*80*128: thu nhỏ e2 2 lần
    e2_d3 = conv_block(e2_d3, cat_channels, n=1)  # 80*80*128 --> 80*80*64: conv 3x3, giảm còn 64 kênh

    e3_d3 = conv_block(e3, cat_channels, n=1)  # 80*80*256 --> 80*80*64: e3 cùng kích thước nên chỉ giảm kênh

    e4_d3 = k.layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(d4)  # 40*40*320 --> 80*80*320: phóng to d4 2 lần
    e4_d3 = conv_block(e4_d3, cat_channels, n=1)  # 80*80*320 --> 80*80*64: conv 3x3, giảm còn 64 kênh

    e5_d3 = k.layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(e5)  # 20*20*C --> 80*80*C: phóng to e5 4 lần
    e5_d3 = conv_block(e5_d3, cat_channels, n=1)  # 80*80*C --> 80*80*64: conv 3x3, giảm còn 64 kênh

    d3 = k.layers.concatenate([e1_d3, e2_d3, e3_d3, e4_d3, e5_d3])  # ghép 5 nhánh theo chiều kênh --> 80*80*320
    d3 = conv_block(d3, upsample_channels, n=1)  # 80*80*320 --> 80*80*320: trộn đặc trưng 5 nhánh, tạo d3

    """ d2 """
    e1_d2 = k.layers.MaxPool2D(pool_size=(2, 2))(e1)  # 320*320*64 --> 160*160*64: thu nhỏ e1 2 lần
    e1_d2 = conv_block(e1_d2, cat_channels, n=1)  # 160*160*64 --> 160*160*64: conv 3x3, giữ 64 kênh

    e2_d2 = conv_block(e2, cat_channels, n=1)  # 160*160*128 --> 160*160*64: e2 cùng kích thước nên chỉ giảm kênh

    d3_d2 = k.layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(d3)  # 80*80*320 --> 160*160*320: phóng to d3 2 lần
    d3_d2 = conv_block(d3_d2, cat_channels, n=1)  # 160*160*320 --> 160*160*64: conv 3x3, giảm còn 64 kênh

    d4_d2 = k.layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(d4)  # 40*40*320 --> 160*160*320: phóng to d4 4 lần
    d4_d2 = conv_block(d4_d2, cat_channels, n=1)  # 160*160*320 --> 160*160*64: conv 3x3, giảm còn 64 kênh

    e5_d2 = k.layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(e5)  # 20*20*C --> 160*160*C: phóng to e5 8 lần
    e5_d2 = conv_block(e5_d2, cat_channels, n=1)  # 160*160*C --> 160*160*64: conv 3x3, giảm còn 64 kênh

    d2 = k.layers.concatenate([e1_d2, e2_d2, d3_d2, d4_d2, e5_d2])  # ghép 5 nhánh theo chiều kênh --> 160*160*320
    d2 = conv_block(d2, upsample_channels, n=1)  # 160*160*320 --> 160*160*320: trộn đặc trưng 5 nhánh, tạo d2

    """ d1 """
    e1_d1 = conv_block(e1, cat_channels, n=1)  # 320*320*64 --> 320*320*64: e1 cùng kích thước, conv 3x3

    d2_d1 = k.layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(d2)  # 160*160*320 --> 320*320*320: phóng to d2 2 lần
    d2_d1 = conv_block(d2_d1, cat_channels, n=1)  # 320*320*320 --> 320*320*64: conv 3x3, giảm còn 64 kênh

    d3_d1 = k.layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(d3)  # 80*80*320 --> 320*320*320: phóng to d3 4 lần
    d3_d1 = conv_block(d3_d1, cat_channels, n=1)  # 320*320*320 --> 320*320*64: conv 3x3, giảm còn 64 kênh

    d4_d1 = k.layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(d4)  # 40*40*320 --> 320*320*320: phóng to d4 8 lần
    d4_d1 = conv_block(d4_d1, cat_channels, n=1)  # 320*320*320 --> 320*320*64: conv 3x3, giảm còn 64 kênh

    e5_d1 = k.layers.UpSampling2D(size=(16, 16), interpolation='bilinear')(e5)  # 20*20*C --> 320*320*C: phóng to e5 16 lần
    e5_d1 = conv_block(e5_d1, cat_channels, n=1)  # 320*320*C --> 320*320*64: conv 3x3, giảm còn 64 kênh

    d1 = k.layers.concatenate([e1_d1, d2_d1, d3_d1, d4_d1, e5_d1, ])  # ghép 5 nhánh theo chiều kênh --> 320*320*320
    d1 = conv_block(d1, upsample_channels, n=1)  # 320*320*320 --> 320*320*320: trộn đặc trưng 5 nhánh, tạo d1

    # last layer does not have batch norm and relu
    d1 = conv_block(d1, output_channels, n=1, is_bn=False, is_relu=False)  # đưa số kênh về bằng số lớp đầu ra

    if output_channels == 1:  # phân đoạn nhị phân
        d1 = k.layers.Activation('sigmoid', dtype='float32')(d1)  # sigmoid: xác suất của lớp cần phân đoạn
    else:  # phân đoạn nhiều lớp
        # d1 = k.activations.softmax(d1)
        d1 = k.layers.Activation('softmax', dtype='float32')(d1)  # softmax: xác suất của từng lớp, tổng bằng 1

    """ Deep Supervision Part"""
    if training:  # chỉ tạo các đầu ra phụ khi huấn luyện
        d2 = conv_block(d2, output_channels, n=1, is_bn=False, is_relu=False)  # đưa d2 về số kênh bằng số lớp
        d3 = conv_block(d3, output_channels, n=1, is_bn=False, is_relu=False)  # đưa d3 về số kênh bằng số lớp
        d4 = conv_block(d4, output_channels, n=1, is_bn=False, is_relu=False)  # đưa d4 về số kênh bằng số lớp
        e5 = conv_block(e5, output_channels, n=1, is_bn=False, is_relu=False)  # đưa e5 về số kênh bằng số lớp

        # d1 = no need for up sampling
        d2 = k.layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(d2)  # phóng to d2 2 lần về 320*320
        d3 = k.layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(d3)  # phóng to d3 4 lần về 320*320
        d4 = k.layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(d4)  # phóng to d4 8 lần về 320*320
        e5 = k.layers.UpSampling2D(size=(16, 16), interpolation='bilinear')(e5)  # phóng to e5 16 lần về 320*320

        if output_channels == 1:  # phân đoạn nhị phân
            d2 = k.layers.Activation('sigmoid', dtype='float32')(d2)  # xác suất từ đầu ra phụ d2
            d3 = k.layers.Activation('sigmoid', dtype='float32')(d3)  # xác suất từ đầu ra phụ d3
            d4 = k.layers.Activation('sigmoid', dtype='float32')(d4)  # xác suất từ đầu ra phụ d4
            e5 = k.layers.Activation('sigmoid', dtype='float32')(e5)  # xác suất từ đầu ra phụ e5
        else:  # phân đoạn nhiều lớp
            d2 = k.layers.Activation('softmax', dtype='float32')(d2)  # xác suất từng lớp từ đầu ra phụ d2
            d3 = k.layers.Activation('softmax', dtype='float32')(d3)  # xác suất từng lớp từ đầu ra phụ d3
            d4 = k.layers.Activation('softmax', dtype='float32')(d4)  # xác suất từng lớp từ đầu ra phụ d4
            e5 = k.layers.Activation('softmax', dtype='float32')(e5)  # xác suất từng lớp từ đầu ra phụ e5

    if training:  # khi huấn luyện
        return [d1, d2, d3, d4, e5], 'UNet3Plus_DeepSup'  # trả về đầu ra chính d1 và 4 đầu ra phụ
    else:  # khi suy luận
        return [d1, ], 'UNet3Plus_DeepSup'  # chỉ trả về đầu ra chính d1
