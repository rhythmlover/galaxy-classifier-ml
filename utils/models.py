import torch
import torch.nn as nn
import torch.nn.functional as F


class GalaxyClassifier(nn.Module):
    def __init__(self):
        super(GalaxyClassifier, self).__init__()
        # Simple CNN for 3-class classification
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 3)

    def forward(self, x):
        # Forward pass for classifier
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)


class GalaxyRegressor(nn.Module):
    def __init__(self):
        super(GalaxyRegressor, self).__init__()
        # CNN feature extractor
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        # Concatenate classifier logits (3) to features
        self.feature_dim = 32 * 16 * 16 + 3
        self.fc_shared = nn.Linear(self.feature_dim, 128)

        # Multi-task heads for each question group
        self.q2_head = nn.Linear(128, 2)  # Q2: 2 outputs
        self.q7_head = nn.Linear(128, 3)  # Q7: 3 outputs
        self.q6_head = nn.Linear(128, 2)  # Q6: 2 outputs
        self.q8_head = nn.Linear(128, 7)  # Q8: 7 outputs

    def forward(self, x, classifier_logits):
        # Forward pass for regressor, using classifier logits as extra input
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.cat([x, classifier_logits], dim=1)

        x = self.dropout(F.relu(self.fc_shared(x)))

        # Output heads for each group
        q2 = F.softmax(self.q2_head(x), dim=1) * classifier_logits[:, 1].unsqueeze(1)  # Q2 scaled by Class1.2
        q7 = F.softmax(self.q7_head(x), dim=1) * classifier_logits[:, 0].unsqueeze(1)  # Q7 scaled by Class1.1
        q6 = F.softmax(self.q6_head(x), dim=1)  # Q6: oddity
        q8 = torch.sigmoid(self.q8_head(x))     # Q8: multi-label odd features

        # Concatenate all outputs for final regression prediction
        return torch.cat([q2, q7, q6, q8], dim=1)

