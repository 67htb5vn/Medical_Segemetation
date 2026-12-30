"""
Implementation of different loss functions
"""
import tensorflow as tf  # framework học sâu TensorFlow
import keras.backend as K  # backend Keras (hiện không dùng trong file này)


def iou(y_true, y_pred, smooth=1.e-9):  # hàm tính IoU; smooth giúp tránh chia cho 0
    """
    Calculate intersection over union (IoU) between images.
    Input shape should be Batch x Height x Width x #Classes (BxHxWxN).
    Using Mean as reduction type for batch values.
    """
    intersection = tf.reduce_sum(tf.abs(y_true * y_pred), axis=[1, 2, 3])  # phần giao = tổng tích mask thật và dự đoán của từng ảnh
    union = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])  # tổng diện tích mask thật + mask dự đoán
    union = union - intersection  # trừ phần giao bị cộng hai lần để ra phần hợp
    iou = tf.reduce_mean((intersection + smooth) / (union + smooth), axis=0)  # IoU = giao / hợp, lấy trung bình trên cả batch
    return iou  # trả về giá trị IoU


def iou_loss(y_true, y_pred):  # hàm mất mát IoU (Jaccard)
    """
    Jaccard / IoU loss
    """
    return 1 - iou(y_true, y_pred)  # IoU càng cao thì loss càng thấp


def focal_loss(y_true, y_pred):  # focal loss: tập trung vào các pixel khó phân loại
    """
    Focal loss
    """
    gamma = 2.  # hệ số giảm trọng số của pixel dễ
    alpha = 4.  # hệ số nhân cân bằng loss
    epsilon = 1.e-9  # số rất nhỏ để tránh log(0)

    y_true_c = tf.convert_to_tensor(y_true, tf.float32)  # chuyển mask thật sang tensor float32
    y_pred_c = tf.convert_to_tensor(y_pred, tf.float32)  # chuyển dự đoán sang tensor float32

    model_out = tf.add(y_pred_c, epsilon)  # cộng epsilon vào xác suất dự đoán
    ce = tf.multiply(y_true_c, -tf.math.log(model_out))  # cross entropy của từng pixel
    weight = tf.multiply(y_true_c, tf.pow(  # trọng số focal, chỉ tính ở lớp đúng
        tf.subtract(1., model_out), gamma)  # (1 - p)^gamma: dự đoán càng sai thì trọng số càng lớn
                         )
    fl = tf.multiply(alpha, tf.multiply(weight, ce))  # focal loss = alpha * trọng số * cross entropy
    reduced_fl = tf.reduce_max(fl, axis=-1)  # lấy giá trị lớn nhất theo chiều lớp
    return tf.reduce_mean(reduced_fl)  # lấy trung bình trên mọi pixel và cả batch


def ssim_loss(y_true, y_pred, smooth=1.e-9):  # loss SSIM: đo khác biệt về cấu trúc giữa hai mask
    """
    Structural Similarity Index loss.
    Input shape should be Batch x Height x Width x #Classes (BxHxWxN).
    Using Mean as reduction type for batch values.
    """
    ssim_value = tf.image.ssim(y_true, y_pred, max_val=1)  # tính SSIM của từng ảnh, giá trị pixel tối đa là 1
    return tf.reduce_mean(1.0 - ssim_value + smooth, axis=0)  # loss = 1 - SSIM, lấy trung bình trên cả batch


class DiceCoefficient(tf.keras.metrics.Metric):  # metric Dice tự định nghĩa, kế thừa Metric của Keras
    """
    Dice coefficient metric. Can be used to calculate dice on probabilities
    or on their respective classes
    """

    def __init__(self, post_processed: bool,  # post_processed: có đổi xác suất thành nhãn trước khi tính không
                 classes: int,  # số lớp đầu ra
                 name='dice_coef',  # tên metric khi in log
                 **kwargs):  # các tham số khác chuyển cho lớp cha
        """
        Set post_processed=False if dice coefficient needs to be calculated
        on probabilities. Set post_processed=True if probabilities needs to
        be first converted/mapped into their respective class.
        """
        super(DiceCoefficient, self).__init__(name=name, **kwargs)  # gọi hàm khởi tạo của lớp cha
        self.dice_value = self.add_weight(name='dice_value', initializer='zeros')  # SUM - biến lưu giá trị Dice
        self.post_processed = post_processed  # lưu lựa chọn hậu xử lý
        self.classes = classes  # lưu số lớp
        if self.classes == 1:  # phân đoạn nhị phân, đầu ra 1 kênh
            self.axis = [1, 2, 3]  # cộng theo chiều cao, rộng và kênh
        else:  # phân đoạn nhiều lớp
            self.axis = [1, 2, ]  # cộng theo chiều cao và rộng (argmax đã bỏ chiều kênh)

    def update_state(self, y_true, y_pred, sample_weight=None):  # Keras gọi hàm này sau mỗi batch
        if self.post_processed:  # nếu cần đổi xác suất thành nhãn
            if self.classes == 1:  # trường hợp 1 lớp
                y_true_ = y_true  # mask thật đã là 0/1 nên giữ nguyên
                y_pred_ = tf.where(y_pred > .5, 1.0, 0.0)  # xác suất > 0.5 thành 1, còn lại thành 0
            else:  # trường hợp nhiều lớp
                y_true_ = tf.math.argmax(y_true, axis=-1, output_type=tf.int32)  # mask thật: đổi one-hot thành chỉ số lớp
                y_pred_ = tf.math.argmax(y_pred, axis=-1, output_type=tf.int32)  # dự đoán: lấy lớp có xác suất cao nhất
                y_true_ = tf.cast(y_true_, dtype=tf.float32)  # đổi sang float32 để tính toán
                y_pred_ = tf.cast(y_pred_, dtype=tf.float32)  # đổi sang float32 để tính toán
        else:  # nếu tính trực tiếp trên xác suất
            y_true_, y_pred_ = y_true, y_pred  # giữ nguyên giá trị đầu vào

        self.dice_value.assign(self.dice_coef(y_true_, y_pred_))  # tính Dice của batch và ghi vào biến

    def result(self):  # Keras gọi để lấy giá trị metric
        return self.dice_value  # trả về giá trị Dice hiện tại

    def reset_state(self):  # Keras gọi khi bắt đầu epoch mới
        self.dice_value.assign(0.0)  # reset metric state - đặt Dice về 0

    def dice_coef(self, y_true, y_pred, smooth=1.e-9):  # công thức tính hệ số Dice
        """
        Calculate dice coefficient.
        Input shape could be either Batch x Height x Width x #Classes (BxHxWxN)
        or Batch x Height x Width (BxHxW).
        Using Mean as reduction type for batch values.
        """
        intersection = tf.reduce_sum(y_true * y_pred, axis=self.axis)  # phần giao giữa mask thật và dự đoán
        union = tf.reduce_sum(y_true, axis=self.axis) + tf.reduce_sum(y_pred, axis=self.axis)  # tổng diện tích của hai mask
        # Dice = 2 * giao / tổng, lấy trung bình trên cả batch
        return tf.reduce_mean((2. * intersection + smooth) / (union + smooth), axis=0)
