import torch
import torch.nn as nn

def train_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """
    Returns the mean batch loss as a Python float.
    """
    model.train()
    mean, n = 0, 0
    for batch in dataloader:
        X, y = batch[0], batch[1]
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        n += 1
        mean += loss 
        loss.backward()
        optimizer.step()

    return float(mean / n)
