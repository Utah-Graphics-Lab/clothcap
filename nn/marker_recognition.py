import numpy as np
import torch
import torch.nn as nn
import torchvision
import os
from typing import Tuple, Union
from pathlib import Path
from torch.utils.data import Dataset
import torchvision.transforms.v2.functional as F
from PIL import Image
import datetime
import kornia.geometry.transform as KGT
import h5py


class MarkerRecogResNet50(nn.Module):
    def __init__(self, n_class: int):
        super(MarkerRecogResNet50, self).__init__()
        # use resnet_n_layers as the backbone
        # img shape is (B, 3, 96, 96)
        self.n_class = n_class
        resnet = torchvision.models.resnet.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.image_encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, self.n_class),
            nn.Softmax(dim=1),
        )
        # initialize the weights
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _apply(self, fn):
        super(MarkerRecogResNet50, self)._apply(fn)
        self.mean = fn(self.mean)
        self.std = fn(self.std)

    def forward(self, x):
        img = (x - self.mean) / self.std
        img_feature = self.image_encoder(img)
        output = self.classifier(img_feature)
        return output


class MarkerRecognitionInference:
    def __init__(
        self,
        model_path: str,
        cuda: int,
        markerW: int = 24,
        markerH: int = 24,
        inner_scale: int = 3,
        outer_scale: int = 8,
    ):
        if cuda >= 0:
            assert torch.cuda.is_available()
            num_devices = torch.cuda.device_count()
            assert cuda < num_devices
            self.device = torch.device("cuda:{}".format(cuda))
        else:
            self.device = torch.device("cpu")

        model_state_dict = torch.load(
            model_path, map_location=self.device, weights_only=True
        )["model"]
        self.n_markers = model_state_dict["classifier.2.weight"].shape[0]
        self.model = MarkerRecogResNet50(self.n_markers)
        self.model.load_state_dict(model_state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.markerW = markerW
        self.markerH = markerH
        self.inner_scale = inner_scale
        self.outer_scale = outer_scale

        self.crop_size = (
            self.markerW * self.outer_scale,
            self.markerH * self.outer_scale,
        )
        self.center = (self.crop_size[0] // 2, self.crop_size[1] // 2)
        dx = self.inner_scale * self.markerW / 2
        dy = self.inner_scale * self.markerH / 2
        self.target = np.array(
            [
                [self.center[0] - dx, self.center[1] - dy],
                [self.center[0] + dx, self.center[1] - dy],
                [self.center[0] - dx, self.center[1] + dy],
                [self.center[0] + dx, self.center[1] + dy],
            ],
            dtype=np.float32,
        )

    @torch.inference_mode()
    def recognize_marker(self, detection_results, batch_size=256):
        t0 = datetime.datetime.now()
        results = []
        for i in range(len(detection_results)):
            detection_result = detection_results[i]
            camera, frame, markers, image = detection_result
            src = markers[:, 1:5, :].astype(np.float32)
            src = torch.from_numpy(src).to(self.device)
            N = src.shape[0]
            dst = (
                torch.from_numpy(self.target)
                .to(self.device)
                .unsqueeze(0)
                .expand(N, -1, -1)
            )
            M = KGT.get_perspective_transform(src, dst)
            img_batched = image.unsqueeze(0).expand(N, -1, -1, -1)  # [N, 3, H, W]
            warped_imgs = KGT.warp_perspective(img_batched, M, dsize=self.crop_size)

            outputs = torch.zeros(
                (len(warped_imgs), self.n_markers),
                dtype=torch.float32,
                device=self.device,
            )
            for j in range(0, len(warped_imgs), batch_size):
                end = min(j + batch_size, len(warped_imgs))
                outputs[j:end] = self.model.forward(warped_imgs[j:end])

            confidence, labels = torch.max(outputs, dim=1)
            results.append(
                (
                    labels.cpu().numpy(),
                    confidence.cpu().numpy(),
                )
            )
        t1 = datetime.datetime.now()
        print("Marker recognition time:", t1 - t0)
        return results


def load_marker_info(marker_info_path: str, n_markers: int):
    with h5py.File(marker_info_path, "r") as f:
        if "markerId" in f:
            markerId = f["markerId"][:]
        else:
            markerId = np.arange(n_markers)
    marker_mapping = np.ones(n_markers, dtype=np.int32) * -1
    for i, id in enumerate(markerId):
        marker_mapping[id] = i
    return markerId, marker_mapping


def gen_garment_labels(
    detection_results, all_recog_results, all_marker_mappings, threshold=0.98
):
    n_garments = len(all_recog_results)
    n_images = len(all_recog_results[0])
    garment_recog_results = [[] for _ in range(n_garments)]
    for i in range(n_images):
        all_confidences = [all_recog_results[g][i][1] for g in range(n_garments)]
        all_confidences = np.stack(all_confidences, axis=0)  # [n_garments, n_markers]
        max_g = np.argmax(all_confidences, axis=0)  # [n_markers]
        max_conf = np.max(all_confidences, axis=0)  # [n_markers]
        mask = max_conf >= threshold
        camera = detection_results[i][0]
        frame = detection_results[i][1]
        markers = detection_results[i][2]
        for g in range(n_garments):
            labels, confidences = all_recog_results[g][i]
            garment_mask = mask & (max_g == g)
            garment_labels = labels[garment_mask]
            garment_confidences = confidences[garment_mask]
            garment_markers = markers[garment_mask]

            label_mask = all_marker_mappings[g][garment_labels] >= 0
            garment_labels = all_marker_mappings[g][garment_labels[label_mask]]
            garment_confidences = garment_confidences[label_mask]
            garment_markers = garment_markers[label_mask]

            # remove duplicate markers, keep the one with highest confidence
            unique_mask = np.ones(len(garment_labels), dtype=bool)
            _, unique_indices = np.unique(garment_labels, return_index=True)
            for idx in range(len(garment_labels)):
                if idx not in unique_indices:
                    duplicate_indices = np.where(garment_labels == garment_labels[idx])[
                        0
                    ]
                    best_idx = duplicate_indices[
                        np.argmax(garment_confidences[duplicate_indices])
                    ]
                    if best_idx != idx:
                        unique_mask[idx] = False
            garment_labels = garment_labels[unique_mask]
            garment_confidences = garment_confidences[unique_mask]
            garment_markers = garment_markers[unique_mask]

            garment_recog_results[g].append(
                (
                    camera,
                    frame,
                    garment_markers,
                    garment_labels,
                    garment_confidences,
                )
            )

    return garment_recog_results
