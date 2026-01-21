import torch
import torch.nn as nn

class CatalystOptimizer(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(CatalystOptimizer, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)

    def forward(self, x):
        out = self.fc1(x)
        if out.size(0) > 1:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        if out.size(0) > 1:
            out = self.bn2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out
