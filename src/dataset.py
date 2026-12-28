
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset



def preprocess_features(raw_features):
    phage = raw_features[:, :162]
    host = raw_features[:, 162:324]

    def extract_entity(entity):
        entity = entity.reshape(-1, 6, 27)

        chons = entity[:, :, :5].reshape(-1, 30)
        aac = entity[:, :, 6:27].reshape(-1, 126)

        return chons, aac

    phage_chons, phage_aac = extract_entity(phage)
    host_chons, host_aac = extract_entity(host)

    # Match original PredPHI obtainfeature() ordering
    combined_chons = np.concatenate(
        [phage_chons, host_chons], axis=1
    )

    combined_aac = np.concatenate(
        [phage_aac, host_aac], axis=1
    )

    combined = np.concatenate(
        [combined_chons, combined_aac], axis=1
    )

    # Original implementation splits 312 features into
    # two halves of 156 and reshapes each to (6, 26).
    channel_1 = combined[:, :156].reshape(-1, 6, 26)
    channel_2 = combined[:, 156:].reshape(-1, 6, 26)

    return np.stack(
        [channel_1, channel_2], axis=1
    ).astype(np.float32)


# def preprocess_features(raw_features):
#     """
#     Input:
#         raw_features: (N, 324)

#     Output:
#         processed_features: (N, 2, 6, 26)

#     Each entity:
#         6 groups × 27 features
#         Remove molecular weight from every group:
#         6 groups × 26 features
#     """

#     # Separate phage and host features
#     phage = raw_features[:, :162]
#     host = raw_features[:, 162:324]

#     def process_entity(entity):
#         # (N, 162) -> (N, 6, 27)
#         entity = entity.reshape(-1, 6, 27)
#         # First 5 features of each group: CHONS
#         chons = entity[:, :, :5].reshape(-1, 30)

#         # Last 21 features of each group: AAC
#         aac = entity[:, :, 6:27].reshape(-1, 126)

#         # Original order: all CHONS followed by all AAC
#         combined = np.concatenate([chons, aac], axis=1)

#         # (N, 156) -> (N, 6, 26)
#         return combined.reshape(-1, 6, 26)

#     phage_processed = process_entity(phage)
#     host_processed = process_entity(host)

#     # Stack phage and host as two channels
#     # (N, 2, 6, 26)
#     final_features = np.stack(
#         [phage_processed, host_processed],
#         axis=1
#     )

#     return final_features.astype(np.float32)


def load_dataset(csv_path):

    # Read whitespace-separated feature file
    data = pd.read_csv(
        csv_path,
        sep=r"\s+",
        header=None
    ).to_numpy(dtype=np.float32)

    # 324 features + 1 label
    if data.shape[1] != 325:
        raise ValueError(
            f"Expected 325 columns, got {data.shape[1]} "
            f"in {csv_path}"
        )

    raw_features = data[:, :324]
    labels = data[:, 324]

    features = preprocess_features(raw_features)

    # Labels must be 0 or 1
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Unexpected class labels found!")

    return features, labels.astype(np.int64)


class PredPHIDataset(Dataset):

    def __init__(self, csv_path):

        features, labels = load_dataset(csv_path)

        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return self.features[index], self.labels[index]
