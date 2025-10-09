
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from hybreddet import HybridDet2
from yolo_dataset import YOLOHybridDataset
from metrics import calculate_map
from tqdm import tqdm
import numpy as np
import time
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
model= HybridDet2(num_classes=20)
model = model.cuda()
class HybridDetTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.setup_datasets()
        self.setup_model()
        self.setup_optimizer()
        
    def setup_datasets(self):
        """Initialize train and validation datasets"""
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.config['img_size'], self.config['img_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.train_dataset = YOLOHybridDataset(
            root=self.config['data_root'],
            img_size=self.config['img_size'],
            split='train',
            transform=transform
        )
        
        self.val_dataset = YOLOHybridDataset(
            root=self.config['data_root'],
            img_size=self.config['img_size'],
            split='val',
            transform=transform
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,
            collate_fn=self.collate_fn
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=2,
            collate_fn=self.collate_fn
        )
    
    def collate_fn(self, batch):
        """Custom collate function for variable-sized boxes"""
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        
        images = torch.stack(images, 0)
        return images, targets
    
    def setup_model(self):
        """Initialize model and loss function"""
        self.model = HybridDet2(
            num_classes=len(self.train_dataset.classes),
            tracking=self.config['use_tracking']
        ).to(self.device)
        
        # Loss weights
        self.loss_weights = {
            'cls': 1.0,
            'box': 1.2,
            'obj': 0.8,
            'track': 0.5 if self.config['use_tracking'] else 0.0
        }
    
    def setup_optimizer(self):
        """Configure optimizer and scheduler"""
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(
            params,
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config['lr'],
            steps_per_epoch=len(self.train_loader),
            epochs=self.config['epochs']
        )
    
    def compute_loss(self, predictions, targets):
        """Calculate all loss components"""
        # Classification loss (Focal Loss)
        cls_loss = self.focal_loss(predictions['class_logits'], targets['labels'])
        
        # Box regression loss (CIoU)
        box_loss = self.ciou_loss(predictions['boxes'], targets['boxes'])
        
        # Objectness loss (if using)
        obj_loss = torch.tensor(0.0).to(self.device)
        if 'objectness' in predictions:
            obj_loss = F.binary_cross_entropy_with_logits(
                predictions['objectness'],
                torch.ones_like(predictions['objectness'])
            )
        
        # Tracking loss (if enabled)
        track_loss = torch.tensor(0.0).to(self.device)
        if self.config['use_tracking'] and 'reid_features' in predictions:
            track_loss = self.triplet_loss(
                predictions['reid_features'],
                targets['track_ids']
            )
        
        # Total loss
        total_loss = (
            self.loss_weights['cls'] * cls_loss +
            self.loss_weights['box'] * box_loss +
            self.loss_weights['obj'] * obj_loss +
            self.loss_weights['track'] * track_loss
        )
        
        return {
            'total': total_loss,
            'cls': cls_loss,
            'box': box_loss,
            'obj': obj_loss,
            'track': track_loss
        }
    
    def train_epoch(self, epoch):
        """Single training epoch"""
        self.model.train()
        epoch_losses = {
            'total': 0.0,
            'cls': 0.0,
            'box': 0.0,
            'obj': 0.0,
            'track': 0.0
        }
        
        progress_bar = tqdm(self.train_loader, desc=f"Training Epoch {epoch}")
        for batch_idx, (images, targets) in enumerate(progress_bar):
            # Move data to device
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(images)
            
            # Compute loss
            losses = self.compute_loss(predictions, targets)
            losses['total'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            
            # Update losses
            for k in epoch_losses:
                epoch_losses[k] += losses[k].item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': losses['total'].item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        # Average losses
        for k in epoch_losses:
            epoch_losses[k] /= len(self.train_loader)
        
        return epoch_losses
    
    def validate(self):
        """Validation with mAP calculation"""
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc="Validating"):
                images = images.to(self.device)
                predictions = self.model(images)
                
                # Convert predictions to evaluation format
                batch_preds = self.process_predictions(predictions)
                all_preds.extend(batch_preds)
                all_targets.extend(targets)
        
        # Calculate mAP
        map50, map95 = calculate_map(all_preds, all_targets, len(self.train_dataset.classes))
        return map50, map95
    
    def process_predictions(self, predictions):
        """Convert model outputs to evaluation format"""
        processed = []
        for i in range(len(predictions['boxes'])):
            boxes = predictions['boxes'][i].cpu().numpy()
            scores = predictions['scores'][i].cpu().numpy()
            labels = predictions['labels'][i].cpu().numpy()
            
            for box, score, label in zip(boxes, scores, labels):
                processed.append({
                    'bbox': box.tolist(),
                    'score': float(score),
                    'category_id': int(label)
                })
        
        return processed
    
    def save_checkpoint(self, epoch, map50, is_best=False):
        """Save model checkpoint"""
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'map50': map50,
            'config': self.config
        }
        
        filename = f"checkpoints/{self.config['exp_name']}_epoch{epoch}.pth"
        torch.save(state, filename)
        
        if is_best:
            best_path = f"checkpoints/{self.config['exp_name']}_best.pth"
            torch.save(state, best_path)
    
    def train(self):
        """Main training loop"""
        best_map50 = 0.0
        
        for epoch in range(1, self.config['epochs'] + 1):
            # Train epoch
            train_losses = self.train_epoch(epoch)
            
            # Validate every N epochs
            if epoch % self.config['val_interval'] == 0:
                map50, map95 = self.validate()
                
                # Save checkpoint
                is_best = map50 > best_map50
                if is_best:
                    best_map50 = map50
                
                self.save_checkpoint(epoch, map50, is_best)
                
                print(f"\nEpoch {epoch} Metrics:")
                print(f"  mAP@0.5: {map50:.4f}, mAP@0.5:0.95: {map95:.4f}")
                print(f"  Losses - Total: {train_losses['total']:.4f}, "
                      f"Cls: {train_losses['cls']:.4f}, "
                      f"Box: {train_losses['box']:.4f}")

if __name__ == "__main__":
    config = {
        'data_root': 'dataset',
        'img_size': 640,
        'batch_size': 8,
        'epochs': 100,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'val_interval': 5,
        'use_tracking': True,
        'exp_name': 'hybriddet2'
    }
    
    trainer = HybridDetTrainer(config)
    trainer.train()