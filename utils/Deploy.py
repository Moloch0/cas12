import yaml
import os
import re
import torch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import StratifiedKFold


def load_model_yaml(file_path):
    with open(os.path.dirname(file_path) + "/hparams.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config


def get_best_vali(
    study, model_class, train_data, n, stratify_train, fold=range(10), seed=123
):

    def extract_loss(path):
        if isinstance(path, str):
            match = re.search(r"loss=(\d+\.\d+)", path)
            if match is not None:
                return float(match.group(1))
            else:
                return None
        else:
            return None

    # Get all trials in a dataframe
    df = study.trials_dataframe()

    results = []
    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    for i, (train_index, val_index) in enumerate(
        kfold.split(range(len(train_data)), stratify_train)
    ):
        if i in fold:
            val_data = train_data[val_index]
            df[f"fold_{i}_loss"] = df[f"user_attrs_fold_{i}_best_model_path"].apply(
                extract_loss
            )
            df.loc[
                ~df[f"user_attrs_fold_{i}_best_model_path"].str.contains(
                    "version", na=False
                ),
                f"fold_{i}_loss",
            ] = None

            trials = df.loc[df[f"fold_{i}_loss"].nsmallest(n).index]
            for _, trial in trials.iterrows():
                # Load the best model
                best_model_path = trial[f"user_attrs_fold_{i}_best_model_path"]

                model = model_class.load_from_checkpoint(
                    best_model_path, **load_model_yaml(best_model_path)
                )

                model.eval()
                with torch.no_grad():
                    device = next(
                        model.parameters()
                    ).device  # Get the device of model parameters
                    inputs = tuple(t.to(device) for t in val_data[:-1])
                    y_pred = model(*inputs).cpu().numpy().reshape(-1)
                # Calculate Pearson correlation coefficient
                pearson_corr, _ = pearsonr(
                    val_data[-1] ** 2, np.clip(y_pred, 0, 1) ** 2
                )

                results.append((trial.number, i, pearson_corr, trial[f"fold_{i}_loss"]))

    # Convert results to a DataFrame
    results_df = pd.DataFrame(
        results, columns=["Trial", "Fold", "Pearson Correlation", "Loss"]
    )

    # Return the DataFrame
    return results_df
