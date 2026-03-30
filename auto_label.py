import tlc
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

project_name = config["tlc"]["project_name"]
dataset_name = config["tlc"]["dataset_name"]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Build EXACT same model as train.py
class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNet18Classifier, self).__init__()
        self.resnet = models.resnet18(weights=None)
        resnet_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(resnet_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        features = self.resnet(x)
        return self.classifier(features)

model = ResNet18Classifier(num_classes=2).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
print("Model loaded successfully!")

transform = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

table = tlc.Table.from_names(
    project_name=project_name,
    dataset_name=dataset_name,
    table_name="train"
).latest()

print(f"Loaded table with {len(table)} rows")

new_labels = []
new_weights = []

for i, row in enumerate(table):
    current_label = row["label"]
    if hasattr(current_label, 'name'):
        current_label = current_label.name
    current_label = str(current_label)

    if current_label == "undefined":
        try:
            img_path = str(row["image"])
            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = torch.argmax(model(x), dim=1).item()
            new_labels.append(pred)
            new_weights.append(1.0)
        except Exception as e:
            print(f"Error on row {i}: {e}")
            new_labels.append(2)
            new_weights.append(0.0)
    elif current_label == "chihuahua":
        new_labels.append(0)
        new_weights.append(1.0)
    else:
        new_labels.append(1)
        new_weights.append(1.0)

    if i % 200 == 0:
        print(f"Processed {i}/{len(table)}")

print(f"Done! Chihuahua: {new_labels.count(0)}, Muffin: {new_labels.count(1)}")
table.update_rows({"label": new_labels, "weight": new_weights})
print("Table updated! Now run: python train.py")
