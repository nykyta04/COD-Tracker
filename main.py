# --------------------------------------
# Main - Imported Libraries
# --------------------------------------

# Other files in project
import mobilenet_videodetector_model as vmnet

# PyTorch
import torch
import torch.nn as nn

# --------------------------------------
# Main - Preprocessing
# --------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# !todo implement cuda checks (file just runs off of CPU right now) if there is time
print(f"Using device: {device}")

# Load and preprocess video data
print("Loading data. (main)")
dataloader, num_classes = vmnet.load_preprocess_video('./data', batch_size=16)
print(f"Number of classes detected: {num_classes}")
print("Data loaded! (main)")

# --------------------------------------
# Main - Model Definition and Training
# --------------------------------------

# Initialize model
print("Initializing model.")
MobileNet = vmnet.FasterRCNNMobileNet(num_classes=num_classes + 1)
# change num_classes if train function has index errors and/or
# check COCODataset for number of classes if needed

# Send to device
MobileNet = MobileNet.to(device)
print("Model initialized.")

# Define loss and optimizer
#criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    [p for p in MobileNet.parameters() if p.requires_grad],
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0005
)
#decay_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# Train model
print("Beginning training. (main)")
trained_model = vmnet.train_model(MobileNet, device, dataloader, optimizer, num_epochs=10)
print("Training complete! (main)")

# Save trained model
torch.save(trained_model.state_dict(), 'mobilenet_video_classifier.pth')
print("Model saved as mobilenet_video_classifier.pth")