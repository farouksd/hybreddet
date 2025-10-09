import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import yaml

class YOLOHybridDataset(Dataset):
    def __init__(self, root, img_size=640, split='train', transform=None):
        self.root = os.path.join(root)
        self.img_size = img_size
        self.split = split
        self.transform = transform
        
        # Load image and label paths
        self.img_dir = './train/images'
        self.label_dir = './train/labels'
        self.img_files = [f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))]
        
        # Load class names from dataset.yaml
        with open('dataset.yaml') as f:
            self.classes = yaml.safe_load(f)['names']

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Load labels
        label_path = os.path.join(self.label_dir, self.img_files[idx].replace('.jpg', '.txt'))
        boxes, labels = [], []
        
        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f.readlines():
                    class_id, xc, yc, w, h = map(float, line.strip().split())
                    
                    # Convert YOLO to COCO format (xywh to xyxy)
                    x1 = (xc - w/2) * img.shape[1]
                    y1 = (yc - h/2) * img.shape[0]
                    x2 = (xc + w/2) * img.shape[1]
                    y2 = (yc + h/2) * img.shape[0]
                    
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(class_id))
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
            
        return img, {'boxes': boxes, 'labels': labels}