import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# ==========================================
# 1. HARDWARE & HYPERPARAMETER CONFIG
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using processing hardware: {device}")

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5

# EMNIST 'Balanced' split mapping array (contains 47 classes: 0-9, A-Z, and some lowercase letters)
EMNIST_MAPPING = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
]
NUM_CLASSES = len(EMNIST_MAPPING)

# ==========================================
# 2. DATA PREPROCESSING & ALIGNMENT
# ==========================================
# EMNIST dataset images are natively stored transposed (rotated and mirrored).
# We fix this alignment using a custom lambda transform.
emnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda img: img.transpose(1, 2)), 
    transforms.Normalize((0.1736,), (0.3317,))
])

print("\nDownloading and preparing EMNIST (Balanced split) dataset...")
train_dataset = datasets.EMNIST(root='./data', split='balanced', train=True, download=True, transform=emnist_transform)
test_dataset = datasets.EMNIST(root='./data', split='balanced', train=False, download=True, transform=emnist_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. CNN MODEL ARCHITECTURE
# ==========================================
class CharacterCNN(nn.Module):
    def __init__(self, num_classes):
        super(CharacterCNN, self).__init__()
        # Input image: 1 channel x 28 x 28 pixels
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) 
        self.pool = nn.MaxPool2d(2, 2)                           
        
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        # Two max pooling operations shrink spatial size from 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        x = self.dropout1(x)
        
        # Safely flatten features while preserving the batch dimension
        x = torch.flatten(x, 1) 
        
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

model = CharacterCNN(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. TRAINING EXECUTION LOOP
# ==========================================
print("\nTraining the network architecture...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = (100 * correct) / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] -> Loss: {epoch_loss:.4f} | Training Accuracy: {epoch_acc:.2f}%")

# Evaluate baseline split
model.eval()
test_correct = 0
test_total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

print(f"\nFinal Test Validation Split Accuracy: {(100 * test_correct / test_total):.2f}%")

# ==========================================
# 5. USER HANDWRITING TESTING UTILITY
# ==========================================
def predict_custom_image(image_path, model_engine):
    """
    Loads a custom user character image, matches its preprocessing 
    format to EMNIST standards, and infers the character.
    """
    if not os.path.exists(image_path):
        print(f"[Error] File not found at path: '{image_path}'")
        return

    try:
        # 1. Open image, convert to Grayscale ('L')
        raw_img = Image.open(image_path).convert('L')
        
        # 2. Resize exactly to 28x28 pixels
        raw_img = raw_img.resize((28, 28), Image.Resampling.LANCZOS)
        
        # 3. EMNIST features a bright character on a pure dark background.
        # Check if user image has a light background (like black ink on white paper) and invert it.
        # We sample a tiny edge pixel matrix to guess background color intensity.
        edge_pixels = [raw_img.getpixel((0,0)), raw_img.getpixel((27,0)), raw_img.getpixel((0,27))]
        if sum(edge_pixels) / 3 > 127:
            raw_img = ImageOps.invert(raw_img)
            
        # 4. Convert processed image into a normalized Tensor matching EMNIST data format
        eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1736,), (0.3317,))
        ])
        img_tensor = eval_transform(raw_img).unsqueeze(0).to(device) # Shape: [1, 1, 28, 28]

        # 5. Model execution
        model_engine.eval()
        with torch.no_grad():
            output = model_engine(img_tensor)
            probabilities = F.softmax(output, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()
            
        predicted_char = EMNIST_MAPPING[predicted_idx]
        confidence_score = probabilities[predicted_idx].item() * 100

        print("\n" + "="*45)
        print(f" CHARACTER DETECTED: {predicted_char}")
        print(f" PREDICTION CONFIDENCE: {confidence_score:.2f}%")
        print("="*45)
        
    except Exception as e:
        print(f"Error handling custom handwriting matrix transformation: {e}")

# ==========================================
# 6. INTERACTIVE CONSOLE ENVIRONMENT
# ==========================================
print("\n" + "="*60)
print("LIVE HANDWRITTEN CHARACTER RECOGNITION SANDBOX ACTIVE")
print("="*60)
print("Instructions to verify your handwriting:")
print("1. Write a single letter or digit on paper (or draw it digitally).")
print("2. Crop the image closely around the single character.")
print("3. Save it as an image file (e.g., 'test_letter.png').")
print("4. Drop it into this script's directory and type the filename below.")
print("="*60)

while True:
    user_file_path = input("\nEnter image filename to test (or type 'exit' to quit): ").strip()
    if user_file_path.lower() == 'exit':
        print("Closing sandbox platform pipelines.")
        break
    predict_custom_image(user_file_path, model)