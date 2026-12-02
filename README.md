# 3D Segmentation of Brain White Matter Microstructures from Sparsely Annotated X-ray Nano-Holotomography Data

**Authors:** Mahsa Amirrashedi<sup>1,2\*</sup>, Hans Martin Kjer<sup>1</sup>, Miren Lur Barquin Torre<sup>1,2</sup>, Tim B. Dyrby<sup>1,2\*</sup>

<sup>1</sup> Department of Applied Mathematics and Computer Science, Technical University of Denmark, Anker Engelunds Vej 1, Kgs. Lyngby, 2800, Denmark
<sup>2</sup> Danish Research Centre for Magnetic Resonance, Department of Radiology and Nuclear Medicine, Copenhagen University Hospital - Amager and Hvidovre, Kettegård Alle´ 36, Copenhagen, 2650, Denmark

<sup>\*</sup> Corresponding author

DOI : https://doi.org/10.1007/s00429-026-03210-9 

## Regarding Data

Data can be downloaded from here: https://zenodo.org/records/23722083.
Please dont forget to cite the papers included in the data folder.
There are two XNH volumes as presented in the Paper: CC is the extended FOV XNH from splenium region of the Monkey brain and CS presents the XNH volume from semiovale. Information regarding data are given in paper and data folder. Read paper for more detail.

Each volume is split along its slice axis (last dimension) into four quarters:

| Quarter | Use |
|---|---|
| 1 and 2 | Training |
| 3 | Validation |
| 4 | Unseen/External test (not used during training/validation) |

The training and validation parts are cut into overlapping chunks to get more subjects. Patches (size set in `config.py`, default 128×128×128) are sampled mostly from the foreground, and half of the training subjects are augmented (flip, rotation, scaling).

You can choose:

- **Model:** `unet`, `attention_unet`, `swinunetr`, `segresnet` (SegResNetVAE)
- **Loss:** `CE` (cross-entropy), `GDL` (generalized Dice), `GDFL` (generalized Dice + focal)

## Installation

```bash
git clone https://github.com/MaP-science/XNHSegmentation.git
cd XNHSegmentation
pip install -r requirements.txt
```

To check that everything works (uses small fake data, takes a few minutes):

```bash
python test_setup.py
```

## Data

Put these files in `data/`:

```
data/
├── CC.nii   CC_Labels.nii   
└── CS.nii   CS_Labels.nii   
```



## Usage

1. Open `config.py` and choose the settings, for example:
   ```python
   MODEL = "segresnet"   # "unet", "attention_unet", "swinunetr", "segresnet"
   LOSS = "GDFL"         # "CE", "GDL", "GDFL"
   N_DIM = 0             # if the model returns a list, output[N_DIM] is used
                         # (0 for segresnet, 3 for unet and attention_unet)
   DEEP_SUPERVISION = True  # unet and attention_unet: train on all 4 outputs
   ```
2. Run:
   ```bash
   python train.py
   ```

Results go to `results/`: the best model (`*_best.pt`), the last model (`*_last.pt`) and the losses per epoch (`*_losses.csv`).

## Files

| File | Content |
|---|---|
| `config.py` | All settings |
| `data.py` | Loading, normalization, splitting, chopping, patch sampling |
| `models.py` | The four models and three losses |
| `networks/unet.py` | Our U-Net with deep supervision (MONAI's BasicUNet + extra outputs) |
| `networks/attention_unet.py` | Our Attention U-Net with deep supervision |
| `train.py` | Training and validation loop |
| `test_setup.py` | Quick check with syntethic data that all models and losses run |

## Citation

```bibtex
@article{amirrashedi2026segmentation,
  title   = {3D Segmentation of Brain White Matter Microstructures from Sparsely Annotated X-ray Nano-Holotomography Data},
  author  = {Amirrashedi, Mahsa and Kjer, Hans Martin and Barquin Torre, Miren Lur and Dyrby, Tim B.},
  journal = {Brain Structure and Function},
  year    = {2026}
  volume  = {231}
  number  = {9}
  pages   = {182}
  DOI    = {10.1007/s00429-026-03210-9}
}
```
## Important Notes

All settings in this repository follow the paper and were chosen carefully for segmenting the XNH data described only there. If you apply the method to your own dataset, the settings in `config.py`, such as the patch size, the training hyperparameters, model depth SHOULD be adapted to your data to get decent segmentations. you are welcome to contace mahsaa@drcmr.dk in case you have further questions or run into an issue. 

## License 

This code is released under the MIT License (see LICENSE). The files in networks/ are adapted from MONAI and remain under the Apache License 2.0, as stated at the top of each file.