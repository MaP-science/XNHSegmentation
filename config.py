"""All settings in one place. Change these values, then run:  python train.py"""

# ---------------- Data ----------------
# Folder with your volumes and label files (.nii or .nii.gz).
# To access the data used in the paper is not part of this repository; see the "Data" section in README.md
# for how to obtain it, then point DATA_DIR to the folder where you saved it.
DATA_DIR = "./data/"

# Each volume: image and labels (file names inside DATA_DIR). Add or remove entries for your own data.
# In our dataset FOV does not cover the entire slice. It only covers a circular region.We therefore make a foreground mask for each volume, for normalization, parch extraction and evaluation.
# The foreground mask (the circular field of view inside each slice) is made automatically.
# Each volume is normalized with the mean and std of the voxels inside its foreground mask.
VOLUMES = {
    "CC": {"image": "CC.nii", "label": "CC_Labels.nii"},
    "CS": {"image": "CS.nii", "label": "CS_Labels.nii"},
}

# Splitting along the slice axis (last dimension) of each volume:
#   quarter 1 + 2 -> training, quarter 3 -> validation, quarter 4 -> unused (unseen)
# Each part is then chopped into overlapping chunks to get more subjects.
CHUNK_SIZE = 410   # slices per chunk
CHUNK_STEP = 208   # step between chunk starts (smaller step = more overlap)

# ---------------- Patches ----------------
# Patch size (voxels). In the paper: 64, 128 and 140 for the U-Net, 128 for the model comparison.
# Allowed sizes per model:  unet: any (e.g. 140)  |  attention_unet: divisible by 16
#                           segresnet, swinunetr: at least 64 and divisible by 32 (e.g. 64, 96, 128)
PATCH_SIZE = (128, 128, 128)
SAMPLES_PER_VOLUME = 20
QUEUE_LENGTH = 100
BATCH_SIZE = 4

# ---------------- Model ----------------
# Choose one: "unet", "attention_unet", "swinunetr", "segresnet"
MODEL = "segresnet"
NUM_CLASSES = 6  # 0 = Background, 1 = Blood vessels, 2 = Vacuoles, 3 = Cells, 4 = Axons, 5 = Boundary

# Some models return a list of outputs. We use output[N_DIM] as the prediction.
#   segresnet:              0  (output is [segmentation, vae_loss])
#   unet, attention_unet:   3  (output is [1/8, 1/4, 1/2, full size]; 3 = full size)
#   swinunetr:              not used (it returns a single output)
N_DIM = 0

# Deep supervision (unet and attention_unet only): use all 4 outputs in the training loss.
# Each output is compared with the labels resized to its size; the weights go from the
# smallest output (1/8 size) to the full-size output. If False, only output[N_DIM] is used.
DEEP_SUPERVISION = False
DEEP_SUPERVISION_WEIGHTS = (1 / 8, 1 / 4, 1 / 2, 1)

# SegResNetVAE only: weight of the VAE loss added to the segmentation loss
VAE_WEIGHT = 0.1

# ---------------- Loss ----------------
# Choose one: "CE", "GDL", "GDFL"
LOSS = "GDFL"

# ---------------- Training ----------------
LEARNING_RATE = 1e-4     # for different dataset, models and training settings, you may need to adjust the learning rate (e.g. 1e-3 or 1e-5)
LR_POWER = 0.9           # polynomial learning-rate decay: lr = LEARNING_RATE * (1 - epoch/NUM_EPOCHS) ** LR_POWER
NUM_EPOCHS = 1000
MIXED_PRECISION = False  # True: faster training with 16-bit numbers on the GPU (results differ slightly). Never used in the paper. 
PATIENCE = 10            # early stopping: epochs without improvement
EARLY_STOP_START = 800   # early stopping is only checked after this epoch
SEED = 42                # random seed for reproducibility (affects data shuffling,weight initialization,patch sampling, etc.)

# Folder where trained models and loss logs are saved (created if it does not exist)
OUTPUT_DIR = "./results/"

# ---------------- Prediction (predict.py) ----------------
# The model settings above (MODEL, NUM_CLASSES, N_DIM, PATCH_SIZE) must be the same as in training.
# The model used is OUTPUT_DIR/<MODEL>_<LOSS>_best.pt.
PREDICT_CHUNK_SLICES = 100000   # slices predicted at a time; it has been set a large number so in our case the whole volume is processed at once
                                # if you have a memory problem, set it to a smaller number (e.g. 100) and the volume will be processed in chunks of slices
PATCH_OVERLAP = 32           # overlap between neighbouring patches (voxels, must be even). 
                             # if using different patchsizes than those used in the paper, its better to set it to patch size/4.
PREDICT_INPUT_DIR = "./data/volumes/"   # folder with the volumes to segment (.nii or .nii.gz); only images, no label files
PREDICT_OUTPUT_DIR = "./predictions/"   # predictions are saved here as <volume>_pred.nii.gz