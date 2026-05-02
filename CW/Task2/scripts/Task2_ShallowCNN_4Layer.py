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

def seed_everything(seed=42):
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = "results/Task2_Shallow_Baseline"
    os.makedirs(save_dir, exist_ok=True)

    log_path = os.path.join(save_dir, "training_log.txt")
    with open(log_path, "w") as f:
        f.write("Starting Training Log: 4-Layer Shallow Baseline\n===========================================\n")

    mean_vals = [0.485, 0.456, 0.406]
    std_vals = [0.229, 0.224, 0.225]

    # Standard preprocessing without data augmentation
    transform_basic = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean_vals, std_vals),
    ])

    trainset = torchvision.datasets.OxfordIIITPet(root="data", split="trainval", download=True, transform=transform_basic)
    testset = torchvision.datasets.OxfordIIITPet(root="data", split="test", download=True, transform=transform_basic)

    batch_size = 32
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)

    num_classes = len(trainset.classes)

    # Baseline Option 1: 4-Layer Shallow CNN
    class ShallowCNN_4Layer(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
            
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((7, 7)),
                nn.Flatten(),
                nn.Linear(12544, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            x = self.head(x)
            return x

    # Initialize the 4-layer baseline model
    model = ShallowCNN_4Layer(num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 50

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_test_acc = 0.0
    best_epoch = 0
    best_model_path = os.path.join(save_dir, "best_model_baseline.pth")

    print("\nStarting Baseline Training...")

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

        # Output essential metrics for monitoring
        log_msg = (f"Epoch [{epoch+1:03d}/{num_epochs}] - "
                   f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                   f"Val Loss: {test_loss:.4f}, Val Acc: {test_acc:.2f}%")
        print(log_msg)
        with open(log_path, "a") as f:
            f.write(log_msg + "\n")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)

    end_msg = f"\nTraining completed. Best Val Acc: {best_test_acc:.2f}% achieved at Epoch {best_epoch}."
    print(end_msg)
    with open(log_path, "a") as f:
        f.write(end_msg + "\n")

    # Generate training curves
    epochs_range = range(1, num_epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    axes[0].plot(epochs_range, history["train_acc"], label="Train")
    axes[0].plot(epochs_range, history["test_acc"], label="Validation")
    axes[0].set_title("Accuracy Curves (Shallow Baseline)", fontsize=14)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    axes[0].legend()

    axes[1].plot(epochs_range, history["train_loss"], label="Train")
    axes[1].plot(epochs_range, history["test_loss"], label="Validation")
    axes[1].set_title("Loss Curves (Shallow Baseline)", fontsize=14)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss", fontsize=12)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Training_Curves.png"), bbox_inches='tight')
    plt.close()

    # Generate confusion matrix
    best_model = ShallowCNN_4Layer(num_classes=num_classes).to(device)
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

    plt.title('Confusion Matrix (Shallow Baseline)', fontsize=18, pad=20)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Confusion_Matrix.png"), bbox_inches='tight')
    plt.close()