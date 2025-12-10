# --------------------------------------
# Imported Libraries
# --------------------------------------
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision
import torchvision.transforms.v2 as transforms

from pycocotools.coco import COCO
import os
from PIL import Image
import cv2
import numpy as np
import re

from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor



# --------------------------------------
# Data Loading and Preprocessing
# --------------------------------------
class VideoFrameReader:
    """Simple video frame reader using OpenCV.

    get_frame(frame_idx) -> PIL.Image in RGB
    """
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not (self.cap and self.cap.isOpened()):
            raise RuntimeError(f"Failed to open video: {video_path}")
        # cache frame count if available
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def get_frame(self, frame_idx: int):
        if frame_idx < 0:
            raise ValueError("frame_idx must be non-negative")
        # clamp to available frames if frame_count is known
        if self.frame_count and frame_idx >= self.frame_count:
            raise IndexError(f"frame_idx {frame_idx} out of range (0..{self.frame_count-1})")

        # seek to the frame and read
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Could not read frame {frame_idx} from video {self.video_path}")
        # convert BGR -> RGB and to PIL
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame)

class COCODataset(torch.utils.data.Dataset):
    def __init__(self, root: str, annotation: str, transforms=None):
        self.coco = COCO(annotation)
        self.root = root
        self.transforms = transforms


        cats = self.coco.loadCats(self.coco.getCatIds())
        # build mapping: original COCO category_id -> contiguous label (1..N)
        self.catid2label = {c['id']: i+1 for i, c in enumerate(sorted(cats, key=lambda x: x['id']))}
        # number of object classes (without background)
        self.num_object_classes = len(self.catid2label)
        #print(f"COCODataset: {self.num_object_classes} object classes found.")

        # Keep all image ids (we may fall back to extracting frames from a video)
        self.ids = list(sorted(self.coco.imgs.keys()))

        # Track missing image files for logging
        self._missing_files = []
        for img_id in list(self.ids):
            try:
                file_name = self.coco.loadImgs(img_id)[0]['file_name']
            except Exception:
                self._missing_files.append((img_id, None))
                continue
            img_path = os.path.join(self.root, file_name)
            if not os.path.exists(img_path):
                self._missing_files.append((img_id, file_name))

        if self._missing_files:
            print(f"COCODataset: {len(self._missing_files)} image files are missing on disk — video fallback may be used.")
            for mid, fname in self._missing_files[:10]:
                print(f" - missing: id={mid}, file={fname}")
            if len(self._missing_files) > 10:
                print(f"   ...and {len(self._missing_files)-10} more\n")

        # Try to locate a video file in the same folder to fallback to frame extraction
        possible_videos = ['video.mp4', 'video.avi', 'input.mp4']
        self.video_reader = None
        for vn in possible_videos:
            vp = os.path.join(self.root, vn)
            if os.path.exists(vp):
                try:
                    self.video_reader = VideoFrameReader(vp)
                    print(f"COCODataset: using video fallback {vp}")
                    break
                except Exception as e:
                    print(f"COCODataset: failed to open video {vp}: {e}")
                    self.video_reader = None
        # If no known-named video found, look for any common video file in the folder
        if self.video_reader is None:
            for fname in os.listdir(self.root):
                if fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    vp = os.path.join(self.root, fname)
                    try:
                        self.video_reader = VideoFrameReader(vp)
                        print(f"COCODataset: using discovered video fallback {vp}")
                        break
                    except Exception as e:
                        print(f"COCODataset: failed to open discovered video {vp}: {e}")
                        self.video_reader = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        img_id = self.ids[idx]
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        path = self.coco.loadImgs(img_id)[0]['file_name']
        img_path = os.path.join(self.root, path)

        # Load image from disk when available, otherwise attempt video fallback
        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
        elif self.video_reader is not None:
            # try to parse a frame index from the filename (e.g. frame_000038.png -> 38)
            m = re.search(r"(\d+)", path)
            if m:
                frame_idx = int(m.group(1).lstrip('0') or '0')
            else:
                # fallback to using COCO image id (use id-1 as 0-based index)
                frame_idx = max(0, int(img_id) - 1)
            try:
                img = self.video_reader.get_frame(frame_idx)
            except Exception as e:
                raise FileNotFoundError(f"Could not obtain frame {frame_idx} for image {path}: {e}")
        else:
            raise FileNotFoundError(f"Image file not found and no video fallback available: {img_path}")

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        labels = []
        for a in anns:
            xtl, ytl, w, h = a['bbox']
            xbr = xtl + w
            ybr = ytl + h
            mapped = self.catid2label.get(a['category_id'])
            if mapped is None:
                # optional: skip annotation or raise
                continue
            boxes.append([xtl, ytl, xbr, ybr])
            labels.append(mapped)
            areas.append(w * h)
            iscrowd.append(a.get('iscrowd', 0))
        # then convert to tensor dtype=torch.int64
        labels = torch.as_tensor(labels, dtype=torch.int64)
            
        if boxes:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_id]),
            'area': areas,
            'iscrowd': iscrowd,
        }

        if self.transforms:
            img = self.transforms(img)

        return img, target



def load_preprocess_video(data_path: str = None, batch_size: int = 4):
    # define video frames transforms
    transform = transforms.Compose([
        #transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(),
        #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f"Gathering data...")

    combined_dataset = []
    highest_num_classes = 0
    for name in sorted(os.listdir(data_path)):
        folder_path = os.path.join(data_path, name)
        if os.path.isdir(folder_path):
            try:
                dataset = COCODataset(folder_path, os.path.join(folder_path, 'instances_default.json'), transforms=transform)
                if dataset.num_object_classes > highest_num_classes:
                    highest_num_classes = dataset.num_object_classes
                combined_dataset.append(dataset)
                print(f"Loaded dataset from {folder_path} with {len(dataset)} samples.")
            except Exception as e:
                print(f"Failed to load dataset from {folder_path}: {e}")
    if not combined_dataset:
        raise RuntimeError(f"No valid datasets found in {data_path}")
    
    data = torch.utils.data.ConcatDataset(combined_dataset)
    
    print("Loading data...")
    #data = COCODataset(data_path, os.path.join(data_path, 'instances_default.json'), transforms=transform)
    dataloader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
    print("Data loaded.")

    return dataloader, highest_num_classes



# --------------------------------------
# Model Definition & Transfer Learning
# --------------------------------------
class FasterRCNNMobileNet(torch.nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        # load a pretrained MobileNet-based Faster R-CNN
        model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=True)

        # replace the head for our number of classes (including background)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        self.model = model

    def forward(self, images, targets=None):
        return self.model(images, targets)



# --------------------------------------
# Model Training
# --------------------------------------
def train_model(model, device, dataloader, optimizer, num_epochs=10):
    model.to(device)
    model.train()
    print('Beginning detection training...')

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()

        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}')

    print('Training complete')
    return model



# --------------------------------------
# Model Evaluation
# --------------------------------------
def eval_model(model, device, dataloader, score_thresh: float = 0.5):
    model.to(device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            preds = model(images)
            for p in preds:
                mask = p['scores'] >= score_thresh
                predictions.append({
                    'boxes': p['boxes'][mask].cpu(),
                    'labels': p['labels'][mask].cpu(),
                    'scores': p['scores'][mask].cpu(),
                })
    return predictions