# image nền: TensorFlow của NVIDIA, có thể đổi khi build
ARG FROM_IMAGE_NAME=nvcr.io/nvidia/tensorflow:22.12-tf2-py3
# dùng image nền đã khai báo ở trên
FROM ${FROM_IMAGE_NAME}

# chép toàn bộ mã nguồn vào container
ADD . /workspace/unet3p
# đặt thư mục làm việc mặc định
WORKDIR /workspace/unet3p

# cài các thư viện Python cần thiết
RUN pip install -r requirements.txt

#For opencv, inside docker run these commands
# cập nhật danh sách gói của hệ điều hành
RUN apt-get update
# cài thư viện hệ thống mà OpenCV cần
RUN apt-get install ffmpeg libsm6 libxext6  -y

# reinstall jupyterlab
# gỡ bản jupyterlab có sẵn
RUN pip uninstall jupyterlab -y
# cài lại jupyterlab bản mới
RUN pip install jupyterlab
