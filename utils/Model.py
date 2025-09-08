import torch
from torch import nn

# import torch.nn.functional as F
import pytorch_lightning as pl
from einops import rearrange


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
        optimizer = torch.optim.AdamW(self.parameters(), weight_decay=0.1)
        scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler_plateau, "monitor": "val_loss"},
        }
