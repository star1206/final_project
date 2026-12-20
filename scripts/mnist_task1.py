import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

EPOCHS = 10 
BATCH_SIZE = 64
LR = 0.001

# 1. Dataset Preparation
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# Normalize: 0~255 -> 0~1
X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0

# One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

def build_original_mlp():
    """수업에서 준 원래 MLP (비교 기준)"""
    return nn.Sequential(
        nn.Flatten(),                
        nn.Linear(28 * 28, 512),
        nn.Tanh(),
        nn.Linear(512, 10),
        nn.Softmax(dim=1),
    )

def build_deep_mlp():
    """MLP 개선: 은닉층 추가 + ReLU + Dropout"""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.ReLU(),
        nn.Dropout(0.2),            
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 10),
        nn.Softmax(dim=1),
    )

def build_cnn_mlp():
    return nn.Sequential(
        # CNN
        nn.Conv2d(1, 32, kernel_size=3, padding=1),  
        nn.ReLU(),
        nn.MaxPool2d(2),                              
        nn.Conv2d(32, 64, kernel_size=3, padding=1), 
        nn.ReLU(),
        nn.MaxPool2d(2),                            
        # MLP
        nn.Flatten(),                              
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 10),
        nn.Softmax(dim=1),
    )

# 3. Loss, Training, Validation
def cross_entropy(outputs, labels):
    return -torch.sum(labels * torch.log(outputs.clamp_min(1e-8)), dim=1).mean()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_and_evaluate(model, name, epochs=EPOCHS):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print(f"\n===== {name} | Parameters: {count_parameters(model):,} =====")
    start = time.time()

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.unsqueeze(1).to(device)  
            labels = labels.to(device)

            outputs = model(images)                 
            loss = cross_entropy(outputs, labels)

            optimizer.zero_grad()                   
            loss.backward()
            optimizer.step()                      

            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval() 
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.unsqueeze(1).to(device)
                labels = labels.to(device)

                outputs = model(images)
                val_loss += cross_entropy(outputs, labels).item()

                predicted = torch.argmax(outputs, dim=1)
                ground_truth = torch.argmax(labels, dim=1)
                correct += (predicted == ground_truth).sum().item()
                total += labels.size(0)

        val_loss /= len(test_loader)
        val_acc = 100 * correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch + 1}/{epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Accuracy: {val_acc:.2f}%")

    history["time"] = time.time() - start
    history["params"] = count_parameters(model)
    return model, history

# 4. Task 1
experiments = {
    "Baseline MLP": build_original_mlp,
    "Deep MLP": build_deep_mlp,
    "CNN + MLP": build_cnn_mlp,
}

results = {}
trained_models = {}
for name, builder in experiments.items():
    model, history = train_and_evaluate(builder(), name)
    results[name] = history
    trained_models[name] = model

print("\n================ Comparison ================")
print(f"{'Model':<15}{'Params':>12}{'Final Acc':>12}{'Best Acc':>11}{'Time(s)':>10}")
for name, h in results.items():
    print(f"{name:<15}{h['params']:>12,}{h['val_acc'][-1]:>11.2f}%"
          f"{max(h['val_acc']):>10.2f}%{h['time']:>10.1f}")

epochs_axis = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for name, h in results.items():
    axes[0].plot(epochs_axis, h["train_loss"], marker="o", label=name)
    axes[1].plot(epochs_axis, h["val_loss"], marker="o", label=name)
    axes[2].plot(epochs_axis, h["val_acc"], marker="o", label=name)
titles = ["Train Loss", "Validation Loss", "Validation Accuracy"]
ylabels = ["Loss", "Loss", "Accuracy (%)"]
for ax, title, ylabel in zip(axes, titles, ylabels):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
plt.show()

best_name = max(results, key=lambda n: results[n]["val_acc"][-1])
best_model = trained_models[best_name]
torch.save(best_model.state_dict(), "best_model.pth")
print(f"\nBest model: {best_name} -> saved to best_model.pth")

# 5. Prediction Visualization
best_model.eval()
test_images, labels = next(iter(test_loader))
with torch.no_grad():
    outputs = best_model(test_images.unsqueeze(1).to(device))
    predicted = torch.argmax(outputs, dim=1).cpu()
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(test_images[i], cmap="gray")   # 수업 코드는 images[i]라서 그림과 예측이 안 맞았음
    plt.title(f"Predicted: {predicted[i].item()}\nActual: {ground_truth[i].item()}",
              color="green" if predicted[i] == ground_truth[i] else "red")
    plt.axis("off")
plt.suptitle(f"{best_name} Predictions")
plt.tight_layout()
plt.savefig("predictions.png", dpi=150)
plt.show()