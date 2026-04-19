import torch
import torchvision
from torchvision import transforms
from PIL import Image
import numpy as np
from torchvision.ops import nms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ObjectExtractor:
    def __init__(self, max_objects=16, score_thresh=0.2, nms_thresh=0.7):
        self.max_objects = max_objects
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh

        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
        self.model.eval().to(device)
        self.transform = transforms.ToTensor()

    @torch.no_grad()
    def process_frame(self, image_path):
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).to(device)

        images, _ = self.model.transform([tensor], None)
        features = self.model.backbone(images.tensors)
        proposals, _ = self.model.rpn(images, features, None)
        detections, _ = self.model.roi_heads(features, proposals, images.image_sizes, None)

        det = detections[0]
        boxes = det["boxes"]
        scores = det["scores"]
        labels = det["labels"]

        keep = scores >= self.score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        if len(boxes) == 0:
            return (
                np.zeros((self.max_objects, 2048), dtype=np.float32),
                np.zeros((self.max_objects,), dtype=np.float32),
                np.zeros((self.max_objects,), dtype=np.int64),
            )

        keep_idx = nms(boxes, scores, self.nms_thresh)
        boxes = boxes[keep_idx][:self.max_objects]
        scores = scores[keep_idx][:self.max_objects]
        labels = labels[keep_idx][:self.max_objects]

        roi_features = self.model.roi_heads.box_roi_pool(features, [boxes], images.image_sizes)
        roi_features = self.model.roi_heads.box_head(roi_features)

        roi_features = roi_features.detach().cpu().numpy()
        feat_dim = roi_features.shape[1]

        if feat_dim < 2048:
            padded = np.zeros((roi_features.shape[0], 2048), dtype=np.float32)
            padded[:, :feat_dim] = roi_features
            roi_features = padded
        elif feat_dim > 2048:
            roi_features = roi_features[:, :2048]

        out_feat = np.zeros((self.max_objects, 2048), dtype=np.float32)
        out_conf = np.zeros((self.max_objects,), dtype=np.float32)
        out_ids = np.zeros((self.max_objects,), dtype=np.int64)

        n = roi_features.shape[0]
        out_feat[:n] = roi_features
        out_conf[:n] = scores.detach().cpu().numpy()
        out_ids[:n] = labels.detach().cpu().numpy()

        return out_feat, out_conf, out_ids