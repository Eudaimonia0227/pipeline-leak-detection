class Config(object):
    def __init__(self):
        self.num_epoch = 20

        self.in_channels = 1
        self.out_channels = 2

        self.train_ratio = 1.0
        self.seq_len = 60
        self.batch_size = 8

        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4

        self.data_path = "./Data/binnan.npz"
        self.x_key = "x_train"
        self.y_key = "y_train"
        self.feature_columns = ["pressure"]
        self.selected_channels = [0]
        self.train_split_ratio = 0.6
        self.val_split_ratio = 0.2
        self.split_mode = "sequential"
        self.test_set_mode = "all"

        self.augmentation = augmentations()


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 1.1
        self.jitter_ratio = 0.8
        self.max_seg = 8
