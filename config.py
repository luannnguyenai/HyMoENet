import os

# Data paths
DATA_ROOT = os.path.join("data", "data_ent")
TRAIN_CSV = os.path.join(DATA_ROOT, "train", "train.csv")
VAL_CSV = os.path.join(DATA_ROOT, "train", "val.csv")
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "train", "train")
TEST_CSV = os.path.join(DATA_ROOT, "test", "test.csv")
TEST_IMG_DIR = os.path.join(DATA_ROOT, "test", "test")

# Checkpoint paths
CHECKPOINT_ROOT = "checkpoint"
SSL_RESNET152 = os.path.join(CHECKPOINT_ROOT, "ssl_resnet152.pth")
SWINV2T = os.path.join(CHECKPOINT_ROOT, "skipconnection_swinv2t.pth")
RESNET152 = os.path.join(CHECKPOINT_ROOT, "skipconnection_resnet152.pth")

# Training parameters
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
NUM_WORKERS = 4
SEED = 42
MIX_RATIO = 0.5
USE_MIXUP = True
DROPOUT = True
AUGMENT = True
SHUFFLE = True

# Model parameters
NUM_CLASSES = 7
HIDDEN_DIM = 512

# Tuning parameters
EXPERT_VALUES = [4, 6, 8, 10]
TOPK_VALUES = [2, 4, 6, 8]
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
STEP_SIZE = 5
GAMMA = 0.8
EARLY_STOP = 7

# Output
TUNING_CSV = "moe_tuning_results.csv"
