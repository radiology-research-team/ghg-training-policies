"""CheXpert dataset loader with patient-level splitting and uncertain label masking."""

import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CHEXPERT_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size=224):
    """Standard ImageNet normalization transforms."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_and_split_chexpert(data_root, split_seed=42, train_ratio=0.80,
                            val_ratio=0.15, filter_frontal=True):
    """
    Load CheXpert metadata and create patient-level train/val/test splits.

    Patient-level splitting ensures all images from a given patient appear
    in only one partition, preventing data leakage.

    Parameters
    ----------
    data_root : str
        Path to CheXpert dataset root containing train.csv
    split_seed : int
        Random seed for reproducible splitting
    train_ratio : float
        Proportion of patients for training
    val_ratio : float
        Proportion of patients for validation
    filter_frontal : bool
        If True, keep only frontal AP projections

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        DataFrames for each split
    """
    csv_path = os.path.join(data_root, "train.csv")
    df = pd.read_csv(csv_path)

    if filter_frontal:
        df = df[df["Frontal/Lateral"] == "Frontal"]
        df = df[df["AP/PA"] == "AP"]

    # Extract patient ID from path
    df["patient_id"] = df["Path"].apply(lambda x: x.split("/")[2])

    # Patient-level split
    patients = df["patient_id"].unique()
    rng = np.random.RandomState(split_seed)
    rng.shuffle(patients)

    n_train = int(len(patients) * train_ratio)
    n_val = int(len(patients) * val_ratio)

    train_patients = set(patients[:n_train])
    val_patients = set(patients[n_train:n_train + n_val])
    test_patients = set(patients[n_train + n_val:])

    train_df = df[df["patient_id"].isin(train_patients)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_patients)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_patients)].reset_index(drop=True)

    print(f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
    print(f"Patients: {len(train_patients)} train, {len(val_patients)} val, "
          f"{len(test_patients)} test")

    return train_df, val_df, test_df


class CheXpertDataset(Dataset):
    """
    CheXpert dataset with uncertain label masking.

    Uncertain labels (-1) are replaced with NaN and masked during loss
    computation. Positive labels are 1, negative/blank labels are 0.

    Parameters
    ----------
    dataframe : pd.DataFrame
        DataFrame with 'Path' column and label columns
    data_root : str
        Root directory for resolving image paths
    labels : list of str
        Label column names
    transform : callable
        Image transform pipeline
    """

    def __init__(self, dataframe, data_root, labels=None, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.data_root = data_root
        self.labels = labels or CHEXPERT_LABELS
        self.transform = transform or get_transforms()

        # Process labels: uncertain (-1) -> NaN, blank -> 0
        for label in self.labels:
            self.df[label] = self.df[label].fillna(0.0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load image
        img_path = os.path.join(self.data_root, row["Path"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Labels and mask
        labels = np.array([row[l] for l in self.labels], dtype=np.float32)
        # Mask: 1 where label is known (0 or 1), 0 where uncertain (-1)
        mask = np.array([0.0 if row[l] == -1.0 else 1.0
                         for l in self.labels], dtype=np.float32)
        # Replace -1 with 0 for the label tensor (masked in loss anyway)
        labels = np.where(labels == -1.0, 0.0, labels)

        return image, labels, mask
