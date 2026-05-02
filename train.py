import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from model import CNN
classes = dataset.classes
def train():
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.ImageFolder("dataset_img", transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    model = CNN(num_classes=len(dataset.classes))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        total_loss = 0

        for images, labels in loader:
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "best_model.pth")
    print("Model saved!")

if __name__ == "__main__":
    train()