class Config(object):
    def __init__(self):
        self.num_epoch = 20

        self.in_channels = 4
        self.out_channels = 2

        self.train_ratio = 0.4
        self.seq_len = 60
        self.batch_size = 16

        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4

        self.data_path = "./Data/small"
        self.feature_columns = ["pressure1", "pressure2", "flow1", "flow2"]
        self.use_engineered_features = True
        self.class_weights = [1.0, 4.0]
        self.label_column = "label"
        self.time_column = "time"
        self.train_split_ratio = 0.6
        self.val_split_ratio = 0.2
        self.split_mode = "sequential"
        self.test_set_mode = "all"
        self.window_stride = 60
        self.window_label_strategy = "last"

        self.augmentation = augmentations()


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 1.1
        self.jitter_ratio = 0.8
        self.max_seg = 8
