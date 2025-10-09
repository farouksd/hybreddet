import numpy as np
from collections import defaultdict

def calculate_map(predictions, targets, num_classes, iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]):
    """
    Calculate mean Average Precision (mAP) for object detection
    
    Args:
        predictions: List of dicts with 'bbox', 'score', 'category_id'
        targets: List of dicts with 'boxes', 'labels'
        num_classes: Number of classes
        iou_thresholds: IoU thresholds for mAP calculation
    
    Returns:
        tuple: (mAP@0.5, mAP@0.5:0.95)
    """
    # Organize predictions by image and class
    pred_boxes = defaultdict(list)
    for pred in predictions:
        img_id = pred.get('image_id', 0)  #modifiable 
        pred_boxes[(img_id, pred['category_id'])].append({
            'bbox': pred['bbox'],
            'score': pred['score']
        })
    
    # Organize ground truths by image and class
    gt_boxes = defaultdict(list)
    for i, target in enumerate(targets):
        img_id = i   #modifiable 
        for box, label in zip(target['boxes'], target['labels']):
            gt_boxes[(img_id, label.item())].append({
                'bbox': box.tolist(),
                'detected': False
            })
    
    #ap calculation for each class
    aps = {thresh: [] for thresh in iou_thresholds}
    
    for class_id in range(num_classes):
        #get all predictions and ground truths for this class
        class_preds = []
        class_gts = []
        
        for (img_id, cid), boxes in pred_boxes.items():
            if cid == class_id:
                class_preds.extend([(img_id, box) for box in boxes])
        
        for (img_id, cid), boxes in gt_boxes.items():
            if cid == class_id:
                class_gts.extend([(img_id, box) for box in boxes])
        
        # Sort predictions by confidence
        class_preds.sort(key=lambda x: x[1]['score'], reverse=True)
        
        # Calculate precision/recall at each threshold
        for thresh in iou_thresholds:
            tp = np.zeros(len(class_preds))
            fp = np.zeros(len(class_preds))
            gt_count = len(class_gts)
            
            if gt_count == 0:
                continue
                
            # Mark which GT boxes have been detected
            gt_detected = {i: False for i in range(len(class_gts))}
            
            for i, (img_id, pred) in enumerate(class_preds):
                # Find matching GT box
                best_iou = 0.0
                best_gt = -1
                
                for j, (gt_img_id, gt) in enumerate(class_gts):
                    if img_id != gt_img_id:
                        continue
                        
                    iou = calculate_iou(pred['bbox'], gt['bbox'])
                    if iou > best_iou and iou >= thresh and not gt_detected[j]:
                        best_iou = iou
                        best_gt = j
                
                if best_gt >= 0:
                    tp[i] = 1
                    gt_detected[best_gt] = True
                else:
                    fp[i] = 1
            
            # Compute precision-recall curve
            fp = np.cumsum(fp)
            tp = np.cumsum(tp)
            
            recall = tp / gt_count
            precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
            
            # Compute AP (area under PR curve)
            ap = compute_ap(recall, precision)
            aps[thresh].append(ap)
    
    # Calculate mAP for each threshold
    map50 = np.mean(aps[0.5]) if aps[0.5] else 0.0
    map95 = np.mean([np.mean(aps[thresh]) for thresh in iou_thresholds]) if aps[iou_thresholds[0]] else 0.0
    
    return map50, map95

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) between two boxes"""
    # Convert boxes to x1,y1,x2,y2 format
    box1 = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
    box2 = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]
    
    # Calculate intersection area
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Calculate union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area

def compute_ap(recall, precision):
    """Compute the average precision, given the recall and precision curves"""
    # Append sentinel values
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    
    # Compute precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    
    # Find points where recall changes
    i = np.where(mrec[1:] != mrec[:-1])[0]
    
    # Sum areas
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap