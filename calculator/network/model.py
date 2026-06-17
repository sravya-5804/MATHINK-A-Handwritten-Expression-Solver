# ==========================================
# IMPORTS
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import os
from PIL import Image
import torchvision.transforms as transforms

# ==========================================
# DATASET
# ==========================================
class MathDataset(Dataset):
    def __init__(self, image_folder, label_file, vocab, transform=None):
        self.image_folder = image_folder
        self.transform = transform
        self.vocab = vocab
        self.samples = []

        with open(label_file, "r") as f:
            for line in f:
                img, expr = line.strip().split("\t")
                self.samples.append((img, expr))

    def __len__(self):
        return len(self.samples)

    def encode(self, expr):
        return [self.vocab[c] for c in expr]

    def __getitem__(self, idx):
        img_name, expr = self.samples[idx]
        img_path = os.path.join(self.image_folder, img_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.encode(expr), dtype=torch.long)
        return image, label


# ==========================================
# TRANSFORMS
# ==========================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# ==========================================
# VOCAB
# ==========================================
vocab = {
    '0':0,'1':1,'2':2,'3':3,'4':4,
    '5':5,'6':6,'7':7,'8':8,'9':9,
    '+':10,'-':11,'*':12,'/':13,
    'x':14,'=':15,'(':16,')':17
}

vocab_size = len(vocab)

# ==========================================
# LOAD DATA
# ==========================================
dataset = MathDataset(
    image_folder="dataset/images",
    label_file="dataset/labels.txt",
    vocab=vocab,
    transform=transform
)

loader = DataLoader(dataset, batch_size=16, shuffle=True)

# ==========================================
# CNN ENCODER
# ==========================================
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        x = self.conv(x)
        b, c, h, w = x.size()
        x = x.view(b, c, h*w).permute(0, 2, 1)  # (batch, seq_len, features)
        return x


# ==========================================
# TRANSFORMER DECODER (WITH ATTENTION)
# ==========================================
class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead
        )

        self.transformer = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory):
        tgt = self.embedding(tgt)

        tgt = tgt.permute(1, 0, 2)
        memory = memory.permute(1, 0, 2)

        output = self.transformer(tgt, memory)
        output = self.fc(output)

        return output.permute(1, 0, 2)


# ==========================================
# FULL MODEL
# ==========================================
class MathModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.encoder = CNNEncoder()
        self.decoder = TransformerDecoder(vocab_size)

    def forward(self, images, tgt):
        features = self.encoder(images)
        output = self.decoder(tgt, features)
        return output


# ==========================================
# TRAINING SETUP
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MathModel(vocab_size).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# TRAINING LOOP
# ==========================================
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # Teacher forcing
        input_seq = labels[:, :-1]
        target_seq = labels[:, 1:]

        outputs = model(images, input_seq)

        loss = criterion(
            outputs.reshape(-1, vocab_size),
            target_seq.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ==========================================
# SAVE MODEL
# ==========================================
torch.save(model.state_dict(), "math_model.pth")

print("Model training complete!")