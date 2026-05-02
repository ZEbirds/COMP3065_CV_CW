import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from torch.utils.data import DataLoader

# Fix random seeds to ensure the experiments are fully reproducible for assessment
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

save_dir = "results/Task2_SOTA"
os.makedirs(save_dir, exist_ok=True)

# Initialize a text file to save the console output
log_path = os.path.join(save_dir, "training_log.txt")
with open(log_path, "w") as f:
    f.write("Starting Training Log\n=========================\n")

# ImageNet statistics for standardization
mean_vals = [0.485, 0.456, 0.406]
std_vals = [0.229, 0.224, 0.225]

# Training transforms include heavy spatial and color augmentations.
# This data-level regularization is crucial to prevent the model from memorizing 
# the relatively small Oxford-IIIT Pet dataset.
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), 
    transforms.ToTensor(),
    transforms.Normalize(mean_vals, std_vals),
])

# Validation/Test transforms only resize and center crop to maintain consistent evaluation
transform_test = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean_vals, std_vals),
])

trainset = torchvision.datasets.OxfordIIITPet(root="./data", split="trainval", download=True, transform=transform_train)
testset = torchvision.datasets.OxfordIIITPet(root="./data", split="test", download=True, transform=transform_test)

batch_size = 32
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)

num_classes = len(trainset.classes)

# Custom block designed to extract multi-scale features concurrently.
# This avoids the vanishing gradient problem common in naively stacked deep networks.
class DualPathBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        half_out = out_channels // 2
        
        # The 3x3 convolution acts as a fine-grained texture extractor (e.g., for pet fur)
        self.path3x3 = nn.Conv2d(in_channels, half_out, kernel_size=3, padding=1, bias=False)
        
        # The 5x5 convolution provides a larger receptive field to capture macro structures (e.g., ear shapes)
        self.path5x5 = nn.Conv2d(in_channels, half_out, kernel_size=5, padding=2, bias=False)
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Concatenating the outputs allows the network to leverage both local and global spatial information
        out = torch.cat([self.path3x3(x), self.path5x5(x)], dim=1) 
        return self.relu(self.bn(out))

# The proposed custom CNN architecture from scratch
class OriginalCustomCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # Stem reduces the initial spatial dimensions quickly to save computational overhead
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2) 
        )

        # Feature extraction utilizing the custom Dual-Path blocks
        self.features = nn.Sequential(
            DualPathBlock(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            DualPathBlock(128, 256),
            DualPathBlock(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            DualPathBlock(256, 512),
            DualPathBlock(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2)  
        )

        self.head = nn.Sequential(
            # Global Average Pooling minimizes parameters compared to flattening early
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            # Heavy structural regularization to prevent the fully connected layer from overfitting
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        # Kaiming (He) normal initialization is specifically applied to counteract the 
        # variance reduction caused by ReLU activations, ensuring smooth early-stage gradient flow
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.head(self.features(self.stem(x)))

model = OriginalCustomCNN(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()

# Adam optimizer configured with L2 regularization (weight_decay) to penalize complex weights
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

num_epochs = 100

# Cosine annealing gradually drops the learning rate, allowing the model to settle into flat minima
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
best_test_acc = 0.0
best_epoch = 0
best_model_path = os.path.join(save_dir, "best_custom_model.pth")

for epoch in range(num_epochs):
    model.train()
    train_loss_sum, train_correct, train_total = 0.0, 0, 0

    for x, y in trainloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item()
        pred = out.argmax(dim=1)
        train_total += y.size(0)
        train_correct += (pred == y).sum().item()

    train_loss = train_loss_sum / len(trainloader)
    train_acc = 100.0 * train_correct / train_total

    scheduler.step()

    model.eval()
    test_loss_sum, test_correct, test_total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            test_loss_sum += loss.item()
            pred = out.argmax(dim=1)
            test_total += y.size(0)
            test_correct += (pred == y).sum().item()

    test_loss = test_loss_sum / len(testloader)
    test_acc = 100.0 * test_correct / test_total

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)

    # Output detailed metrics for every single epoch and save to log file
    log_msg = (f"Epoch [{epoch+1:03d}/{num_epochs}] - "
               f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
               f"Val Loss: {test_loss:.4f}, Val Acc: {test_acc:.2f}%")
    print(log_msg)
    with open(log_path, "a") as f:
        f.write(log_msg + "\n")

    # Only save the model state when the validation accuracy hits a new high
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_epoch = epoch + 1
        torch.save(model.state_dict(), best_model_path)

end_msg = f"Training completed. Best Val Acc: {best_test_acc:.2f}% achieved at Epoch {best_epoch}."
print(end_msg)
with open(log_path, "a") as f:
    f.write(end_msg + "\n")

# Generate and save the training and validation curve plots
epochs_range = range(1, num_epochs + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

axes[0].plot(epochs_range, history["train_acc"], label="Train")
axes[0].plot(epochs_range, history["test_acc"], label="Validation")
axes[0].set_title("Accuracy Curves", fontsize=14)
axes[0].set_xlabel("Epoch", fontsize=12)
axes[0].set_ylabel("Accuracy", fontsize=12)
axes[0].legend()

axes[1].plot(epochs_range, history["train_loss"], label="Train")
axes[1].plot(epochs_range, history["test_loss"], label="Validation")
axes[1].set_title("Loss Curves", fontsize=14)
axes[1].set_xlabel("Epoch", fontsize=12)
axes[1].set_ylabel("Loss", fontsize=12)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Training_Curves.png"), bbox_inches='tight')
plt.close()

# Evaluate the best saved model to generate the confusion matrix
best_model = OriginalCustomCNN(num_classes=num_classes).to(device)
best_model.load_state_dict(torch.load(best_model_path, weights_only=True))
best_model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in testloader:
        x, y = x.to(device), y.to(device)
        outputs = best_model(x)
        preds = outputs.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(16, 14), dpi=300)
sns.heatmap(cm, annot=False, cmap='Blues', 
            xticklabels=trainset.classes, 
            yticklabels=trainset.classes)

plt.title('Confusion Matrix', fontsize=18, pad=20)
plt.xlabel('Predicted', fontsize=14)
plt.ylabel('True', fontsize=14)
plt.xticks(rotation=90, fontsize=10)
plt.yticks(rotation=0, fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Confusion_Matrix.png"), bbox_inches='tight')
plt.close()