import torch
import torch.nn as nn

from plant_disease.train import train_one_epoch


class TinyBNNet(nn.Module):
    """Small conv net with one BatchNorm layer, enough to observe running stats."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        x = torch.relu(self.bn(self.conv(x)))
        return self.fc(self.pool(x).flatten(1))


def _loader(steps=3, batch_size=4):
    return [
        (torch.randn(batch_size, 3, 16, 16), torch.randint(0, 3, (batch_size,)))
        for _ in range(steps)
    ]


def test_freeze_bn_keeps_running_stats():
    torch.manual_seed(0)
    model = TinyBNNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    mean_before = model.bn.running_mean.clone()
    var_before = model.bn.running_var.clone()

    train_one_epoch(model, _loader(), nn.CrossEntropyLoss(), optimizer, freeze_bn=True)

    assert torch.allclose(model.bn.running_mean, mean_before)
    assert torch.allclose(model.bn.running_var, var_before)


def test_bn_updates_when_not_frozen():
    torch.manual_seed(0)
    model = TinyBNNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    mean_before = model.bn.running_mean.clone()

    train_one_epoch(model, _loader(), nn.CrossEntropyLoss(), optimizer, freeze_bn=False)

    assert not torch.allclose(model.bn.running_mean, mean_before)
