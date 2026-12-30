"""
Utility functions for Unet3+ models
"""
import tensorflow as tf  # framework học sâu TensorFlow
import tensorflow.keras as k  # API Keras, đặt tên ngắn là k


def conv_block(x, kernels, kernel_size=(3, 3), strides=(1, 1), padding='same',  # khối tích chập: kernels = số kênh đầu ra
               is_bn=True, is_relu=True, n=2):  # is_bn/is_relu: bật BatchNorm/ReLU, n: số lần lặp conv
    """ Custom function for conv2d:
        Apply  3*3 convolutions with BN and relu.
    """
    for i in range(1, n + 1):  # lặp n lần
        x = k.layers.Conv2D(filters=kernels, kernel_size=kernel_size,  # lớp tích chập 2D
                            padding=padding, strides=strides,  # kiểu đệm viền và bước trượt
                            kernel_regularizer=tf.keras.regularizers.l2(1e-4),  # phạt L2 lên trọng số để giảm overfitting
                            kernel_initializer=k.initializers.he_normal(seed=5))(x)  # khởi tạo trọng số He với seed cố định
        if is_bn:  # nếu bật chuẩn hóa batch
            x = k.layers.BatchNormalization()(x)  # chuẩn hóa để huấn luyện ổn định hơn
        if is_relu:  # nếu bật hàm kích hoạt
            x = k.activations.relu(x)  # áp dụng hàm kích hoạt ReLU

    return x  # trả về đặc trưng sau khối conv


def dot_product(seg, cls):  # nhân mask với kết quả phân loại (dùng cho CGM)
    b, h, w, n = k.backend.int_shape(seg)  # kích thước mask: batch, cao, rộng, số kênh
    seg = tf.reshape(seg, [-1, h * w, n])  # trải phẳng mask thành (batch, cao*rộng, số kênh)
    final = tf.einsum("ijk,ik->ijk", seg, cls)  # nhân từng kênh của mask với giá trị phân loại tương ứng
    final = tf.reshape(final, [-1, h, w, n])  # đưa về lại dạng ảnh (batch, cao, rộng, số kênh)
    return final  # trả về mask đã được CGM điều chỉnh
