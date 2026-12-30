# extract testing data
unzip data/Training_Batch1.zip -d data/  # giải nén Batch 1 vào thư mục data
mv  "data/media/nas/01_Datasets/CT/LITS/Training Batch 1/" "data/Training Batch 1/"  # chuyển dữ liệu ra thư mục data
rm -r data/media  # xóa thư mục trung gian còn lại

# extract training data
unzip data/Training_Batch2.zip -d data/  # giải nén Batch 2 vào thư mục data
mv  "data/media/nas/01_Datasets/CT/LITS/Training Batch 2/" "data/Training Batch 2/"  # chuyển dữ liệu ra thư mục data
rm -r data/media  # xóa thư mục trung gian còn lại
