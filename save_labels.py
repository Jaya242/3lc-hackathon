import tlc
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import yaml
import csv

with open("config.yaml") as f:
    config = yaml.safe_load(f)

project_name = config["tlc"]["project_name"]
dataset_name = config["tlc"]["dataset_name"]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.resnet(x))

model = ResNet18Classifier(2).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
print("Model loaded!")

transform = transforms.Compose([
    transforms.Resize(128), transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

table = tlc.Table.from_names(
    project_name=project_name,
    dataset_name=dataset_name,
    table_name="train"
).latest()

print(f"Table rows: {len(table)}")

results = []
for i, row in enumerate(table):
    current_label = row["label"]
    if hasattr(current_label, 'name'):
        current_label = current_label.name
    current_label = str(current_label)

    img_path = str(row["image"])

    if current_label == "undefined" or current_label == "2":
        try:
            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = torch.argmax(model(x), dim=1).item()
            results.append({"image": img_path, "label": pred, "weight": 1.0})
        except:
            results.append({"image": img_path, "label": 2, "weight": 0.0})
    elif current_label == "chihuahua" or current_label == "0":
        results.append({"image": img_path, "label": 0, "weight": 1.0})
    elif current_label == "muffin" or current_label == "1":
        results.append({"image": img_path, "label": 1, "weight": 1.0})
    else:
        results.append({"image": img_path, "label": 2, "weight": 0.0})

    if i % 500 == 0:
        print(f"Processed {i}/{len(table)}")

labels = [r["label"] for r in results]
print(f"Chihuahua: {labels.count(0)}, Muffin: {labels.count(1)}")

# Save to CSV
with open("autolabels.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["image", "label", "weight"])
    writer.writeheader()
    writer.writerows(results)

print("Saved to autolabels.csv!")
print("Now run: python train_csv.py")
