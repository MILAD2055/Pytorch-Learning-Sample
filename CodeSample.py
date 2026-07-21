# ============================================================
# 0. Imports
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# If torchmetrics is installed, we use it.
# If not, we calculate accuracy manually.
try:
    import torchmetrics
    TORCHMETRICS_AVAILABLE = True
except ImportError:
    TORCHMETRICS_AVAILABLE = False


# ============================================================
# 1. Reproducibility
# ============================================================

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# 2. Basic Tensor Examples
# ============================================================

print("\n========== Tensor Example ==========")

temperatures = [[72, 75, 78], [70, 73, 76]]
temp_tensor = torch.tensor(temperatures)

print("Tensor:")
print(temp_tensor)
print("Shape:", temp_tensor.shape)
print("Dtype:", temp_tensor.dtype)


# ============================================================
# 3. Activation Function Examples
# ============================================================

print("\n========== Activation Examples ==========")

x = torch.tensor([[-3.0, -1.0, 0.0, 2.0, 5.0]])

relu = nn.ReLU()
leaky_relu = nn.LeakyReLU(negative_slope=0.05)
sigmoid = nn.Sigmoid()
softmax = nn.Softmax(dim=-1)

print("Input:", x)
print("ReLU:", relu(x))
print("Leaky ReLU:", leaky_relu(x))

binary_logit = torch.tensor([[2.4]])
print("Sigmoid probability:", sigmoid(binary_logit))

class_scores = torch.tensor([[1.0, -6.0, 2.5]])
print("Softmax probabilities:", F.softmax(class_scores))
print("Predicted class:", softmax(class_scores).argmax(dim=-1))


# ============================================================
# 4. MSE Loss Example for Regression
# ============================================================

print("\n========== MSE Loss Example ==========")

y_pred = np.array([3, 5.0, 2.5, 7.0])
y_true = np.array([3.0, 4.5, 2.0, 8.0])

mse_numpy = np.mean((y_pred - y_true) ** 2)

mse_criterion = nn.MSELoss()
mse_pytorch = mse_criterion(
    torch.tensor(y_pred, dtype=torch.float32),
    torch.tensor(y_true, dtype=torch.float32)
)

print("MSE NumPy:", mse_numpy)
print("MSE PyTorch:", mse_pytorch.item())


# ============================================================
# 5. Create Synthetic Classification Dataset
# ============================================================

print("\n========== Dataset Creation ==========")

num_samples = 600
num_features = 8
num_classes = 3

# Features: 600 samples, each sample has 8 features
X = torch.randn(num_samples, num_features)

# Create true weights just for making fake labels
true_weights = torch.randn(num_features, num_classes)

# Raw scores
scores = X @ true_weights

# Class index labels: 0, 1, or 2
y_class = scores.argmax(dim=1)

# One-hot labels
y_onehot = F.one_hot(y_class, num_classes=num_classes).float()

print("X shape:", X.shape)
print("y_class shape:", y_class.shape)
print("y_onehot shape:", y_onehot.shape)

print("Example class label:", y_class[0])
print("Example one-hot label:", y_onehot[0])


# ============================================================
# 6. Train / Validation Split
# ============================================================

train_size = int(0.8 * num_samples)

X_train = X[:train_size]
y_train_class = y_class[:train_size]
y_train_onehot = y_onehot[:train_size]

X_val = X[train_size:]
y_val_class = y_class[train_size:]
y_val_onehot = y_onehot[train_size:]


# ============================================================
# 7. Feature Scaling / Normalization
# ============================================================

# We normalize using training data only.
mean = X_train.mean(dim=0)
std = X_train.std(dim=0)

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std

print("\nAfter normalization:")
print("Train mean approx:", X_train.mean().item())
print("Train std approx:", X_train.std().item())


# ============================================================
# 8. TensorDataset and DataLoader
# ============================================================

train_dataset = TensorDataset(X_train, y_train_class, y_train_onehot)
val_dataset = TensorDataset(X_val, y_val_class, y_val_onehot)

trainloader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

validationloader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

print("\n========== DataLoader Example ==========")

for features, labels_class, labels_onehot in trainloader:
    print("Batch features shape:", features.shape)
    print("Batch class labels shape:", labels_class.shape)
    print("Batch one-hot labels shape:", labels_onehot.shape)
    break


# ============================================================
# 9. Create Model
# ============================================================

print("\n========== Model Creation ==========")

layer0 = nn.Linear(8, 16)
layer1 = nn.Linear(16, 8)
layer2 = nn.Linear(8, 3)

# Layer initialization
nn.init.uniform_(layer0.weight, a=-0.1, b=0.1)
nn.init.uniform_(layer1.weight, a=-0.1, b=0.1)
nn.init.uniform_(layer2.weight, a=-0.1, b=0.1)

nn.init.zeros_(layer0.bias)
nn.init.zeros_(layer1.bias)
nn.init.zeros_(layer2.bias)

model = nn.Sequential(
    layer0,
    nn.ReLU(),
    nn.Dropout(p=0.3),
    layer1,
    nn.ReLU(),
    layer2
)

print(model)


# ============================================================
# 10. Count Parameters
# ============================================================

total_params = 0

for p in model.parameters():
    total_params += p.numel()

print("Total number of parameters:", total_params)

print("\nNamed parameters:")
for name, param in model.named_parameters():
    print(name, param.shape, "requires_grad:", param.requires_grad)

    
# ============================================================
# 11. Loss Function and Optimizer
# ============================================================

# For multi-class classification, CrossEntropyLoss is common.
# Important:
# CrossEntropyLoss expects:
# outputs: raw scores, shape [batch_size, num_classes]
# labels: class indices, shape [batch_size]
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=0.001
)


# ============================================================
# 12. Accuracy Helper
# ============================================================

def calculate_accuracy(outputs, labels_class):
    """
    outputs shape: [batch_size, num_classes]
    labels_class shape: [batch_size]
    """
    predictions = outputs.argmax(dim=1)
    correct = (predictions == labels_class).sum().item()
    total = labels_class.size(0)
    return correct, total


# ============================================================
# 13. Training + Validation Loop
# ============================================================

print("\n========== Training ==========")

num_epochs = 10

for epoch in range(num_epochs):

    # ----------------------------
    # Training mode
    # Dropout is active here.
    # ----------------------------
    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for features, labels_class, labels_onehot in trainloader:

        # 1. Clear old gradients
        optimizer.zero_grad()

        # 2. Forward pass
        outputs = model(features)

        # 3. Calculate loss
        loss = criterion(outputs, labels_class)

        # 4. Backward pass
        loss.backward()

        # 5. Update parameters
        optimizer.step()

        # 6. Save training loss
        train_loss += loss.item()

        # 7. Calculate training accuracy
        correct, total = calculate_accuracy(outputs, labels_class)
        train_correct += correct
        train_total += total

    train_loss_epoch = train_loss / len(trainloader)
    train_accuracy_epoch = train_correct / train_total

    # ----------------------------
    # Evaluation mode
    # Dropout is disabled here.
    # ----------------------------
    model.eval()

    validation_loss = 0.0
    validation_correct = 0
    validation_total = 0

    with torch.no_grad():

        for features, labels_class, labels_onehot in validationloader:

            outputs = model(features)
            loss = criterion(outputs, labels_class)

            validation_loss += loss.item()

            correct, total = calculate_accuracy(outputs, labels_class)
            validation_correct += correct
            validation_total += total

    validation_loss_epoch = validation_loss / len(validationloader)
    validation_accuracy_epoch = validation_correct / validation_total

    print(
        f"Epoch [{epoch+1}/{num_epochs}] | "
        f"Train Loss: {train_loss_epoch:.4f} | "
        f"Train Acc: {train_accuracy_epoch:.4f} | "
        f"Val Loss: {validation_loss_epoch:.4f} | "
        f"Val Acc: {validation_accuracy_epoch:.4f}"
    )


# ============================================================
# 14. Accuracy with torchmetrics
# ============================================================

print("\n========== Accuracy Metric ==========")

if TORCHMETRICS_AVAILABLE:

    metric = torchmetrics.Accuracy(
        task="multiclass",
        num_classes=num_classes
    )

    model.eval()

    with torch.no_grad():

        for features, labels_class, labels_onehot in validationloader:
            outputs = model(features)

            # Here we use one-hot labels and convert them back to class index.
            metric.update(outputs, labels_onehot.argmax(dim=-1))

    accuracy = metric.compute()
    print(f"Accuracy from torchmetrics: {accuracy}")

    metric.reset()

else:
    print("torchmetrics is not installed. Manual accuracy was already calculated above.")


# ============================================================
# 15. Dropout Difference: train mode vs eval mode
# ============================================================

print("\n========== Dropout Train vs Eval ==========")

sample_features = X_val[:1]

model.train()
output_train_mode = model(sample_features)

model.eval()
with torch.no_grad():
    output_eval_mode = model(sample_features)

print("Output in train mode:", output_train_mode)
print("Output in eval mode:", output_eval_mode)


# ============================================================
# 16. Save and Load Model Weights
# ============================================================

print("\n========== Save and Load ==========")

torch.save(model.state_dict(), "simple_model_weights.pth")
print("Model weights saved.")

new_model = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 3)
)

new_model.load_state_dict(torch.load("simple_model_weights.pth"))
print("Model weights loaded into new_model.")


# ============================================================
# 17. Freeze Layers for Fine-tuning
# ============================================================

print("\n========== Freeze Layers ==========")

# In new_model:
# layer 0 = Linear(8,16)
# layer 3 = Linear(16,8)
# layer 5 = Linear(8,3)
#
# We freeze first two linear layers: 0 and 3
# We train only the last linear layer: 5

for name, param in new_model.named_parameters():

    if name.startswith("0.") or name.startswith("3."):
        param.requires_grad = False

print("After freezing:")
for name, param in new_model.named_parameters():
    print(name, "requires_grad:", param.requires_grad)


# Optimizer should only receive trainable parameters.
fine_tune_optimizer = optim.SGD(
    filter(lambda p: p.requires_grad, new_model.parameters()),
    lr=0.001,
    momentum=0.9
)

print("Fine-tuning optimizer created.")


# ============================================================
# 18. Random Hyperparameter Search Example
# ============================================================

print("\n========== Random Hyperparameter Search ==========")

values = []

for idx in range(10):

    # Randomly sample factor between 2 and 4
    factor = np.random.uniform(2, 4)

    # Learning rate between 10^-2 and 10^-4
    lr = 10 ** -factor

    # Momentum between 0.85 and 0.99
    momentum = np.random.uniform(0.85, 0.99)

    values.append((lr, momentum))

print("Random hyperparameter values:")
for lr, momentum in values:
    print(f"lr: {lr:.6f}, momentum: {momentum:.4f}")


# ============================================================
# 19. Final Prediction Example
# ============================================================

print("\n========== Final Prediction ==========")

model.eval()

with torch.no_grad():
    sample = X_val[:5]
    raw_outputs = model(sample)

    probabilities = softmax(raw_outputs)
    predicted_classes = probabilities.argmax(dim=1)

print("Raw outputs:")
print(raw_outputs)

print("Probabilities:")
print(probabilities)

print("Predicted classes:")
print(predicted_classes)

print("True classes:")
print(y_val_class[:5])