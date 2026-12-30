"""
UNet 3+ Loss
"""
from .loss import focal_loss, ssim_loss, iou_loss  # ba hàm mất mát thành phần


def unet3p_hybrid_loss(y_true, y_pred):  # hàm mất mát kết hợp của UNet3+
    """
    Hybrid loss proposed in
    UNET 3+ (https://arxiv.org/ftp/arxiv/papers/2004/2004.08790.pdf)
    Hybrid loss for segmentation in three-level hierarchy – pixel,
    patch and map-level, which is able to capture both large-scale
    and fine structures with clear boundaries.
    """
    f_loss = focal_loss(y_true, y_pred)  # focal loss: mức pixel
    ms_ssim_loss = ssim_loss(y_true, y_pred)  # SSIM loss: mức vùng (patch)
    jacard_loss = iou_loss(y_true, y_pred)  # IoU loss: mức toàn ảnh

    return f_loss + ms_ssim_loss + jacard_loss  # tổng ba thành phần với trọng số bằng nhau
