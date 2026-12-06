
from collections.abc import Sequence

from torch import nn
from omegaconf import DictConfig

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.modules import (
    SpectrogramNorm,
    MultiBandRotationInvariantMLP,
    TDSConvEncoder,
)


class VanillaRNNEncoder(nn.Module):
    """Two-layer bidirectional vanilla RNN."""

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

    def forward(self, x):
        output, _ = self.rnn(x)
        return output


class CNNRNNCTCModule(TDSConvCTCModule):
    """Temporal CNN followed by a bidirectional vanilla RNN."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        # Reuse the original Lightning and CTC training logic
        super().__init__(
            in_features=in_features,
            mlp_features=mlp_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder,
        )

        self.save_hyperparameters({
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
        })

        num_features = self.NUM_BANDS * mlp_features[-1]

        # CNN + Vanilla RNN hybrid architecture
        self.model = nn.Sequential(
            SpectrogramNorm(
                channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS
            ),

            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),

            nn.Flatten(start_dim=2),

            # CNN: extract local temporal patterns
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),

            # Vanilla RNN: model sequence dependencies
            VanillaRNNEncoder(
                input_size=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            ),

            # Character classification
            nn.Linear(
                hidden_size * 2,
                charset().num_classes,
            ),

            nn.LogSoftmax(dim=-1),
        )
