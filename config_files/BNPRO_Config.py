class Config(object):
    def __init__(self):
        # training configs
        self.num_epoch = 20

        # model configs
        self.in_channels = 2
        self.out_channels = 2

        # dataset configs
        self.train_ratio = 1.0
        self.seq_len = 60
        self.batch_size = 8

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4

        # npz runtime configs
        self.data_path = "./Data/binnanpro.npz"
        self.x_key = "x_train"
        self.y_key = "y_train"

        self.augmentation = augmentations()


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 1.1
        self.jitter_ratio = 0.8
        self.max_seg = 8
