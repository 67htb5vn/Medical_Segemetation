# Medical Segmentation với UNet 3+

Phân vùng ảnh y tế (segmentation nhị phân: nền / vùng cần tách) bằng **UNet 3+** trên TensorFlow 2, chạy trên **Kaggle** với dataset riêng.

Code dựa trên [hamidriasat/UNet-3-Plus](https://github.com/hamidriasat/UNet-3-Plus) (bài báo [UNet 3+](https://arxiv.org/abs/2004.08790)), đã chỉnh lại cho Kaggle.

![UNet3+](figures/unet3p_architecture.png)

## 1. Chuẩn bị dữ liệu

Upload dataset lên Kaggle theo cấu trúc:

```
train/
├── images/   # ảnh RGB 3 kênh
└── mask/     # mask PNG ảnh xám
val/
├── images/
└── mask/
```

**Quy tắc đặt tên mask:** mask **trùng tên** với ảnh, đuôi luôn là `.png`.

| Ảnh | Mask |
|---|---|
| `images/abc_01.jpg` | `mask/abc_01.png` |
| `images/abc_02.png` | `mask/abc_02.png` |

- Pixel mask `> 0` được tính là vùng cần tách (lớp 1), `0` là nền (lớp 0). Vì vậy giữ `OUTPUT.CLASSES: 2`.
- Muốn đổi quy tắc đặt tên thì sửa hàm `image_to_mask_name` trong [utils/images_utils.py](utils/images_utils.py).

## 2. Chỉnh đường dẫn

### Dataset: [configs/config.yaml](configs/config.yaml)

```yaml
DATASET:
  TRAIN:
    IMAGES_PATH: "/kaggle/input/<dataset>/train/images"
    MASK_PATH:   "/kaggle/input/<dataset>/train/mask"
  VAL:
    IMAGES_PATH: "/kaggle/input/<dataset>/val/images"
    MASK_PATH:   "/kaggle/input/<dataset>/val/mask"
```

Dùng đường dẫn **tuyệt đối**.

### Trọng số model (đang ghi cứng trong code)

`evaluate.py`, `predict.py` và `benchmark_inference.py` **không** đọc checkpoint từ config. Hãy sửa biến `checkpoint_path` trong từng file thành nơi chứa file `.weights.h5` của bạn:

```python
checkpoint_path = "/kaggle/input/<dataset-model>/model_unet3plus.weights.h5"
```

### Output khi train

`train.py` lưu kết quả vào thư mục `checkpoint/` trong repo (trên Kaggle là `/kaggle/working/<repo>/checkpoint/`):

- `model_unet3plus.weights.h5`: trọng số tốt nhất (theo `val_dice_coef`)
- `training_logs_unet3plus.csv`: log từng epoch
- `tb_logs/`: log TensorBoard

Muốn dùng lại trọng số này cho lần sau thì tải file `.weights.h5` về, upload lên thành một Kaggle dataset, rồi trỏ `checkpoint_path` vào đó.

## 3. Chạy trên Kaggle

Trong notebook (bật GPU):

```bash
!git clone https://github.com/67htb5vn/Medical_Segemetation.git
%cd Medical_Segemetation
!pip install -q hydra-core
```

**Train**

```bash
!python train.py DATA_GENERATOR_TYPE=TF_GENERATOR
```

**Đánh giá (Dice trên tập val)**

```bash
!python evaluate.py DATA_GENERATOR_TYPE=TF_GENERATOR
```

**Xem kết quả dự đoán** (hiển thị ảnh, mask thật, mask dự đoán)

```bash
!python predict.py
```

Có thể dùng [predict.ipynb](predict.ipynb) thay cho lệnh trên.

> `DATA_GENERATOR_TYPE=TF_GENERATOR` là cách an toàn vì Kaggle không cài sẵn NVIDIA DALI. Config mặc định là `DALI_GENERATOR`.

## 4. Các tham số hay chỉnh

Sửa trong [configs/config.yaml](configs/config.yaml), hoặc truyền thẳng khi gọi lệnh, ví dụ `python train.py HYPER_PARAMETERS.EPOCHS=20`.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `MODEL.TYPE` | `unet3plus` | `unet3plus`, `unet3plus_deepsup` (`unet3plus_deepsup_cgm` chưa train được) |
| `MODEL.BACKBONE.TYPE` | `vgg19` | `unet3plus`, `vgg16`, `vgg19` (không dùng trọng số pretrained) |
| `INPUT.HEIGHT` / `WIDTH` | `320` | Ảnh được resize về kích thước này |
| `HYPER_PARAMETERS.EPOCHS` | `10` | Số epoch |
| `HYPER_PARAMETERS.BATCH_SIZE` | `4` | Batch size cho mỗi GPU |
| `HYPER_PARAMETERS.LEARNING_RATE` | `5e-5` | Learning rate |
| `USE_MULTI_GPUS.VALUE` | `True` | Dùng tất cả GPU đang có |
| `OPTIMIZATION.AMP` / `XLA` | `True` | Mixed precision / XLA, tắt đi nếu bị lỗi |
| `SHOW_CENTER_CHANNEL_IMAGE` | `True` | Đặt `False` với dataset riêng để ảnh khi predict hiển thị đúng |

## Cấu trúc thư mục

```
configs/            config.yaml (Hydra)
data_generators/    data loader (TF Sequence / DALI)
data_preparation/   script xử lý dữ liệu LiTS gốc (không cần với dataset riêng)
losses/             hybrid loss (focal + SSIM + IoU), Dice
models/             UNet3+ và các backbone
utils/              hàm phụ trợ (đọc ảnh, đặt tên mask, đường dẫn)
train.py            train
evaluate.py         tính Dice trên tập val
predict.py          hiển thị dự đoán
benchmark_inference.py   đo tốc độ inference
```

## License

Xem [LICENSE](LICENSE).
