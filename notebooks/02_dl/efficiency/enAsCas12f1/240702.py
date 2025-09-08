#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
import optuna
import pytorch_lightning as pl
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from einops import rearrange
from sklearn.model_selection import StratifiedKFold
import gc
import GPUtil
import re


# In[2]:


seed = 123
pl.seed_everything(seed)


# In[3]:


PROJ_DIR = "/public/home/luoliheng/proj_center/rao_project/cas12"

import sys

sys.path.insert(0, PROJ_DIR)
from utils.Data import split_data
from utils.Train import gpu_with_least_memory_used


del sys.path[0]


# In[4]:


cas = "OsCas12f1"


# In[5]:


# Parameters
cas = "enAsCas12f1"


# In[6]:


import os


CWD = os.path.join(PROJ_DIR, f"notebooks/02_dl/efficiency/{cas}")
os.chdir(CWD)
print(f"Current working directory: {CWD}")


# In[7]:


data = pd.read_csv(
    f"../../../01_stage/01_qc/{cas}/efficiency/raw.csv",
)
stratify = pd.Categorical(data["pam"]).codes
data.head(2)


# In[8]:


one_hot_before = pd.read_csv(
    f"../../../01_stage/01_qc/{cas}/efficiency/before_one_hot.csv"
)
one_hot_pam = pd.read_csv(f"../../../01_stage/01_qc/{cas}/efficiency/pam_one_hot.csv")
one_hot_target = pd.read_csv(
    f"../../../01_stage/01_qc/{cas}/efficiency/target_one_hot.csv"
)
one_hot_ss_sca = pd.read_csv(
    f"../../../01_stage/01_qc/{cas}/efficiency/ss_sca_one_hot.csv"
)
one_hot_ss_g = pd.read_csv(f"../../../01_stage/01_qc/{cas}/efficiency/ss_g_one_hot.csv")
one_hot_after = pd.read_csv(
    f"../../../01_stage/01_qc/{cas}/efficiency/after_one_hot.csv"
)
ind = pd.read_csv(f"../../../01_stage/01_qc/{cas}/efficiency/ind.csv")


# In[9]:


X_before_pam = np.array(pd.concat([one_hot_before, one_hot_pam], axis=1)).reshape(
    -1, 10, 4
)
X_target = np.array(one_hot_target).reshape(-1, 20, 4)
X_ss_sca = np.array(one_hot_ss_sca).reshape(-1, 20, 3)
X_ss_g = np.array(one_hot_ss_g).reshape(-1, 20, 3)
X_sg = np.concatenate((X_target, X_ss_sca, X_ss_g), axis=2)
X_after = np.array(one_hot_after).reshape(-1, 6, 4)
X_ind = np.array(ind).reshape(-1, 1, 31)
y = np.sqrt(data["efficiency"] / 100).to_numpy()


# In[10]:


train_data, val_data, test_data, train_index, val_index, test_index = split_data(
    [X_before_pam, X_sg, X_after, X_ind],
    y,
    stratify=stratify,
    test_size=0.2,
    random_state=seed,
    return_indices=True,
)
stratify_train = stratify[train_index]
train_len = len(train_data)


# In[11]:


train_data.tensors[0].shape, train_data.tensors[1].shape, train_data.tensors[
    2
].shape, train_data.tensors[3].shape, train_data.tensors[4].shape


# In[12]:


class BiGRU(nn.Module):
    def __init__(self, input_dim, seq_len, linear_dim, hidden_dims, hidden_dropout=0):
        super(BiGRU, self).__init__()
        self.linear = nn.Linear(input_dim, linear_dim)
        self.hidden_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()
        self.seq_len = seq_len

        for i, hidden_dim in enumerate(hidden_dims):
            input_size = linear_dim if i == 0 else hidden_dims[i - 1] * 2
            self.norm_layers.append(nn.LayerNorm(input_size))
            gru_layer = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_dim,
                batch_first=True,
                bidirectional=True,
            )
            self.hidden_layers.append(gru_layer)
            self.dropout_layers.append(
                nn.Dropout(hidden_dropout if i != len(hidden_dims) - 1 else 0)
            )
            self._init_weights(gru_layer)

    def _init_weights(self, layer):
        for name, param in layer.named_parameters():
            if "weight_ih" in name or "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias_ih" in name or "bias_hh" in name:
                nn.init.zeros_(param.data)

    def forward(
        self,
        x,
    ):
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected input sequence length of {self.seq_len}, but got {x.shape[1]}"
            )

        x = self.linear(x)
        for hidden_layer, norm_layer, dropout_layer in zip(
            self.hidden_layers, self.norm_layers, self.dropout_layers
        ):
            x = rearrange(x, "b s f -> (b s) f")
            x = norm_layer(x)
            x = rearrange(x, "(b s) f -> b s f", s=self.seq_len)  # Reshape back
            x, _ = hidden_layer(x)
            x = dropout_layer(x)

        return x[:, -1:, :]  # Last timestep


# In[13]:


class FC(nn.Module):
    def __init__(self, input_dim, linear_dims, fc_dropout):
        super(FC, self).__init__()

        if not linear_dims:
            raise ValueError("linear_dims should contain at least one layer dimension.")
        else:
            layers = []
            prev_dim = input_dim
            for i, mid_dim in enumerate(linear_dims):
                layers.append(nn.Linear(prev_dim, mid_dim))
                if (
                    i < len(linear_dims) - 1
                ):  # Apply dropout and activation only to intermediate layers
                    layers.append(nn.Dropout(fc_dropout))
                    layers.append(nn.GELU())
                prev_dim = mid_dim
            self.fc_layers = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.fc_layers(x)
        return x


# In[14]:


class CAS12F(pl.LightningModule):

    def __init__(
        self,
        before_pam_linear,
        before_pam_hidden,
        sg_linear,
        sg_hidden,
        after_linear,
        after_hidden,
        ind_hidden,
        fc_hidden,
        fc_dropout,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.before_pam_model = BiGRU(4, 10, before_pam_linear, before_pam_hidden)

        self.sg_model = BiGRU(
            10,
            20,
            sg_linear,
            sg_hidden,
        )
        self.after_model = BiGRU(
            4,
            6,
            after_linear,
            after_hidden,
        )
        self.ind_model = FC(
            31,
            ind_hidden,
            0,
        )

        fc_input_dim = (
            before_pam_hidden[-1] * 2
            + sg_hidden[-1] * 2
            + after_hidden[-1] * 2
            + ind_hidden[-1]
        )

        self.last_fc = FC(fc_input_dim, fc_hidden, fc_dropout)

        self.loss_fn = nn.MSELoss()

    def forward(self, before_pam, sg, after, ind):
        before_pam = self.before_pam_model(before_pam)
        sg = self.sg_model(sg)
        after = self.after_model(after)
        ind = self.ind_model(ind)
        x = torch.cat([before_pam, sg, after, ind], dim=-1)
        return self.last_fc(x)

    def _calculate_loss(self, batch, mode="train"):
        before_pam, sg, after, ind, y = batch
        y_pred = self(
            before_pam,
            sg,
            after,
            ind,
        ).squeeze()
        loss = self.loss_fn(y_pred, y)
        self.log(
            f"{mode}_loss",
            loss,  # sync_dist=True
        )
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._calculate_loss(batch, mode="train")
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        return loss

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters())
        scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, mode="min", patience=20
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler_plateau, "monitor": "val_loss"},
        }


# In[15]:


study_name = f"{cas}_GRU"
gpu = gpu_with_least_memory_used()


def get_next_version(directory):
    if not os.path.exists(directory):
        return 0
    versions = [
        int(re.search(r"version_(\d+)", d).group(1))
        for d in os.listdir(directory)
        if re.search(r"version_(\d+)", d)
    ]
    return max(versions) + 1 if versions else 0


def extract_loss(path):
    if isinstance(path, str):
        match = re.search(r"loss=(\d+\.\d+)", path)
        if match is not None:
            return float(match.group(1))
        else:
            return None
    else:
        return None


base_model_dir = os.path.join(CWD, "models")


# In[16]:


def objective(trial):
    def suggest_hidden_layers(
        trial, name, min_layers, max_layers, min_dim, max_dim, step
    ):
        hidden_layers = trial.suggest_int(
            f"{name}_hidden_layers", min_layers, max_layers
        )
        hidden_dims = []
        for i in range(hidden_layers):
            hidden_dims.append(
                trial.suggest_int(f"{name}_hidden_dim{i}", min_dim, max_dim, step=step)
            )
        return hidden_dims

    before_pam_linear = trial.suggest_int("before_pam_linear", 1, 256)
    before_pam_hidden = suggest_hidden_layers(trial, "before_pam", 1, 3, 4, 512, 4)

    sg_linear = trial.suggest_int("sg_linear", 1, 512)
    sg_hidden = suggest_hidden_layers(trial, "sg", 1, 3, 4, 2048, 4)

    after_linear = trial.suggest_int("after_linear", 1, 128)
    after_hidden = suggest_hidden_layers(trial, "after", 1, 3, 4, 512, 4)

    ind_hidden = suggest_hidden_layers(trial, "ind", 1, 4, 4, 1024, 4)

    fc_hidden = suggest_hidden_layers(trial, "fc", 1, 3, 4, 2048, 4)
    fc_dropout = trial.suggest_float("fc_dropout", 0, 0.1, step=0.001)

    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    val_losses = []
    for fold, (train_index, val_index) in enumerate(
        kfold.split(range(train_len), stratify_train)
    ):
        fold_model_dir = os.path.join(base_model_dir, f"fold_{fold}")
        version = get_next_version(fold_model_dir)
        model_dir = os.path.join(fold_model_dir, f"version_{version}")

        os.makedirs(model_dir, exist_ok=True)

        # 定义回调
        early_stop_callback = EarlyStopping(
            monitor="val_loss", patience=30, verbose=False, mode="min"
        )
        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            dirpath=model_dir,
            filename="best_model-{epoch:02d}-{val_loss:.5f}",
        )
        tb_logger = TensorBoardLogger(
            save_dir=fold_model_dir,
            name="",
            # version=version,
            version=f"version_{version}",
        )
        train_loader = DataLoader(
            dataset=Subset(train_data, train_index),
            shuffle=True,
            batch_size=144,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
        )
        val_loader = DataLoader(
            dataset=Subset(train_data, val_index),
            batch_size=144,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
        )

        model = CAS12F(
            before_pam_linear,
            before_pam_hidden,
            sg_linear,
            sg_hidden,
            after_linear,
            after_hidden,
            ind_hidden,
            fc_hidden + [1],
            fc_dropout,
        )

        # model = torch.compile(model)

        trainer = pl.Trainer(
            max_epochs=200,
            precision="16",
            callbacks=[early_stop_callback, checkpoint_callback],
            devices=[gpu],
            logger=tb_logger,
            enable_progress_bar=False,
        )

        trainer.fit(model, train_loader, val_loader)

        trial.set_user_attr(
            f"fold_{fold}_best_model_path", checkpoint_callback.best_model_path
        )
        val_loss = extract_loss(checkpoint_callback.best_model_path)

        del model, train_loader, val_loader, trainer
        torch.cuda.empty_cache()
        gc.collect()
        val_losses.append(val_loss)
        if val_loss > 0.05:
            return np.mean(val_losses)

    return np.mean(val_losses)


# In[17]:


study = optuna.create_study(
    study_name=study_name,
    storage=f"sqlite:///{CWD}/{study_name}.db",
    direction="minimize",
    load_if_exists=True,
)


# In[18]:


study.optimize(objective, n_trials=300, n_jobs=1)


# In[ ]:





# In[ ]:




