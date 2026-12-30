"""
UNet_3Plus with Deep Supervision and Classification Guided Module
"""
import tensorflow as tf  # framework học sâu TensorFlow
import tensorflow.keras as k  # API Keras, đặt tên ngắn là k
from .unet3plus_utils import conv_block, dot_product  # khối tích chập và hàm nhân mask với kết quả phân loại


# training=True thì trả thêm các đầu ra phụ và kết quả phân loại
def unet3plus_deepsup_cgm(encoder_layer, output_channels, filters, training=False):
    """ UNet_3Plus with Deep Supervision and Classification Guided Module """

    """ Encoder """
    e1 = encoder_layer[0]  # đặc trưng tầng 1: 320*320*64
    e2 = encoder_layer[1]  # đặc trưng tầng 2: 160*160*128
    e3 = encoder_layer[2]  # đặc trưng tầng 3: 80*80*256
    e4 = encoder_layer[3]  # đặc trưng tầng 4: 40*40*512
    e5 = encoder_layer[4]  # đặc trưng tầng 5: 20*20*C (C = 512 với VGG, 1024 với backbone unet3plus)

    """ Classification Guided Module. Part 1"""
    cls = k.layers.Dropout(rate=0.5)(e5)  # tắt ngẫu nhiên 50% đặc trưng để giảm overfitting
    cls = k.layers.Conv2D(2, kernel_size=(1, 1), padding="same", strides=(1, 1))(cls)  # conv 1x1 đưa về 2 kênh: không có / có đối tượng
    cls = k.layers.GlobalMaxPooling2D()(cls)  # lấy giá trị lớn nhất của mỗi kênh trên toàn ảnh
    cls = k.layers.Activation('sigmoid', dtype='float32')(cls)  # đưa về khoảng 0-1
    cls = tf.argmax(cls, axis=-1)  # chọn lớp có điểm cao hơn (0 hoặc 1)
    cls = cls[..., tf.newaxis]  # thêm một chiều: (batch,) --> (batch, 1)
    cls = tf.cast(cls, dtype=tf.float32, )  # đổi sang float32 để nhân với mask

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

    """ Deep Supervision Part"""
    # last layer does not have batch norm and relu
    d1 = conv_block(d1, output_channels, n=1, is_bn=False, is_relu=False)  # đưa d1 về số kênh bằng số lớp đầu ra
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

    """ Classification Guided Module. Part 2"""
    d1 = dot_product(d1, cls)  # nhân d1 với kết quả phân loại (0 thì xóa, 1 thì giữ nguyên)
    d1 = k.layers.Activation('sigmoid', dtype='float32')(d1)  # đổi d1 thành xác suất

    if training:  # xử lý tương tự cho các đầu ra phụ khi huấn luyện
        d2 = dot_product(d2, cls)  # nhân d2 với kết quả phân loại
        d3 = dot_product(d3, cls)  # nhân d3 với kết quả phân loại
        d4 = dot_product(d4, cls)  # nhân d4 với kết quả phân loại
        e5 = dot_product(e5, cls)  # nhân e5 với kết quả phân loại

        d2 = k.layers.Activation('sigmoid', dtype='float32')(d2)  # đổi d2 thành xác suất
        d3 = k.layers.Activation('sigmoid', dtype='float32')(d3)  # đổi d3 thành xác suất
        d4 = k.layers.Activation('sigmoid', dtype='float32')(d4)  # đổi d4 thành xác suất
        e5 = k.layers.Activation('sigmoid', dtype='float32')(e5)  # đổi e5 thành xác suất

    if training:  # khi huấn luyện
        return [d1, d2, d3, d4, e5, cls], 'UNet3Plus_DeepSup_CGM'  # trả về d1, 4 đầu ra phụ và kết quả phân loại
    else:  # khi suy luận
        return [d1, ], 'UNet3Plus_DeepSup_CGM'  # chỉ trả về đầu ra chính d1
