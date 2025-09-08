from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset
import numpy as np


def split_data(
    X,
    y,
    test_size,
    val_size=None,
    random_state=None,
    stratify=None,
    return_indices=False,
):
    if not isinstance(X, list):
        X = [X]

    # Split y into train/validation and test sets and get the indices
    y_trainval, y_test, trainval_indices, test_indices = train_test_split(
        y,
        range(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    # Split X into train/validation and test sets using the indices from y
    trainval_data = [data[trainval_indices] for data in X]
    test_data = [data[test_indices] for data in X]

    # If validation size is provided, further split the train/validation set
    if val_size is not None:
        y_train, y_val, train_indices, val_indices = train_test_split(
            y_trainval,
            trainval_indices,
            test_size=val_size,
            random_state=random_state,
            stratify=stratify,
        )
        train_data = [data[train_indices] for data in trainval_data]
        val_data = [data[val_indices] for data in trainval_data]
    else:
        train_data, val_data, y_train, y_val = trainval_data, [], y_trainval, []
        train_indices = trainval_indices
        val_indices = []

    # Convert to TensorDataset
    train_tensor_data = TensorDataset(
        *(torch.tensor(data).float() for data in train_data),
        torch.tensor(y_train).float()
    )
    val_tensor_data = (
        TensorDataset(
            *(torch.tensor(data).float() for data in val_data),
            torch.tensor(y_val).float()
        )
        if val_data
        else None
    )
    test_tensor_data = TensorDataset(
        *(torch.tensor(data).float() for data in test_data),
        torch.tensor(y_test).float()
    )

    return (
        (
            train_tensor_data,
            val_tensor_data,
            test_tensor_data,
            train_indices,
            val_indices,
            test_indices,
        )
        if return_indices
        else (
            train_tensor_data,
            val_tensor_data,
            test_tensor_data,
        )
    )


def create_extended_array(proportion_data, X_target):
    num_rows, num_cols = proportion_data.shape
    extended_shape = (num_rows, num_cols, 27, 5)
    extended_array = np.zeros(extended_shape)
    
    positions = [
        (int(col.split("_")[0]) - 1, int(col.split("_")[1]) - 1)
        for col in proportion_data.columns
    ]

    for j, (first_pos, last_pos) in enumerate(positions):
        base_array = np.zeros((num_rows, 27, 5))
        base_array[:, :, :-1] = X_target
        
        mask = np.zeros_like(base_array, dtype=bool)
        mask[:, first_pos:last_pos+1, -1] = True
        base_array[mask] = 1
        base_array[:, first_pos:last_pos+1, :-1] = 0
        
        extended_array[:, j] = base_array

    return extended_array
