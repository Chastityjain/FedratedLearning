import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import medmnist
from medmnist import INFO
from torchvision.models import resnet18

DATA_FLAG = 'bloodmnist'
info = INFO[DATA_FLAG]
N_CLASSES = len(info['label'])

def get_model():
    # Modern ResNet18 implementation for 2026
    model = resnet18(weights='DEFAULT')
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    return model

def load_data(partition_id: int):
    DataClass = getattr(medmnist, info['python_class'])
    transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize(mean=[.5], std=[.5])
    ])
    
    # Load and partition data
    train_dataset = DataClass(split='train', transform=transform, download=True)
    partition_size = len(train_dataset) // 3  # Simulating 3 institutions
    indices = list(range(partition_id * partition_size, (partition_id + 1) * partition_size))
    subset = torch.utils.data.Subset(train_dataset, indices)
    
    return DataLoader(subset, batch_size=32, shuffle=True)

def train(net, trainloader, epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    net.train()
    for _ in range(epochs):
        for images, labels in trainloader:
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels.squeeze().long())
            loss.backward()
            optimizer.step()