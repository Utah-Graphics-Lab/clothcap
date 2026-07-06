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


class ImageDataset(Dataset):
    """Dataset for loading multi-camera capture sequences.

    This dataset loads images from a multi-camera setup where images are
    organized in subdirectories by camera ID. Each camera captures a
    sequence of frames that are processed together.

    Directory structure expected:
        img_dir/
        ├── A/
        │   ├── A00000.png
        │   ├── A00001.png
        │   └── ...
        ├── B/
        │   ├── B00000.png
        │   ├── B00001.png
        │   └── ...
        └── ...

    Args:
        img_dir: Root directory containing camera subdirectories
        start_frame: First frame index to load (inclusive)
        end_frame: Last frame index to load (exclusive)
        cameras: String of camera IDs (e.g., "ABCDEFGH")

    Attributes:
        img_dir: Root image directory
        start_frame: Starting frame index
        end_frame: Ending frame index
        cameras: Camera ID string
        n_cameras: Number of cameras

    Example:
        >>> dataset = ImageDataset("data/captures", 0, 100, "ABCD")
        >>> print(len(dataset))  # 400 (100 frames * 4 cameras)
        >>> img, camera, frame = dataset[0]
        >>> print(camera, frame)  # 'A', 0
    """

    def __init__(
        self,
        img_dir: str,
        start_frame: int,
        end_frame: int,
        cameras: str = "ABCDEFGHIJKLMNOP",
    ):
        """Initialize the image dataset.

        Args:
            img_dir: Root directory containing camera subdirectories
            start_frame: First frame index (inclusive)
            end_frame: Last frame index (exclusive)
            cameras: String of camera IDs

        Raises:
            ValueError: If start_frame >= end_frame or cameras is empty
            FileNotFoundError: If img_dir doesn't exist
        """
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        if start_frame >= end_frame:
            raise ValueError(
                f"start_frame ({start_frame}) must be less than end_frame ({end_frame})"
            )

        if not cameras or len(cameras) == 0:
            raise ValueError("cameras string cannot be empty")

        self.img_dir = Path(img_dir)
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.cameras = cameras
        self.n_cameras = len(cameras)

    def __len__(self) -> int:
        """Return total number of images (frames * cameras)."""
        return (self.end_frame - self.start_frame) * self.n_cameras

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        """Load a single image by index.

        Images are indexed by flattening the (frame, camera) grid:
        - idx 0 = frame start_frame, camera 0
        - idx 1 = frame start_frame, camera 1
        - ...
        - idx n_cameras = frame start_frame+1, camera 0

        Args:
            idx: Image index (0 to len(dataset)-1)

        Returns:
            Tuple of (image_tensor, camera_id, frame_number):
                - image_tensor: RGB image as float32 tensor (C, H, W)
                - camera_id: Camera ID character (e.g., 'A')
                - frame_number: Frame index

        Raises:
            IndexError: If idx is out of range
            FileNotFoundError: If image file doesn't exist
            RuntimeError: If image cannot be loaded
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"Index {idx} out of range for dataset of size {len(self)}"
            )

        # Compute camera and frame from flat index
        camera_idx = idx % self.n_cameras
        frame = self.start_frame + idx // self.n_cameras
        camera = self.cameras[camera_idx]

        # Construct image path
        stem = f"{camera}{frame:05d}"
        img_path = self.img_dir / camera / f"{stem}.png"

        # Load and validate image
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image {img_path}: {e}")

        # Convert to tensor
        img_tensor = F.to_image(img)
        img_tensor = F.convert_image_dtype(img_tensor, dtype=torch.float32)

        return img_tensor, camera, frame


class MarkerDetNoiseResNet(nn.Module):
    def __init__(self, n_output: int = 11):
        super(MarkerDetNoiseResNet, self).__init__()
        resnet = torchvision.models.resnet.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
        )
        layer2_dilation = (2, 2)
        for b in resnet.layer2.children():
            for m in b.modules():
                if isinstance(m, nn.Conv2d):
                    if m.stride == (2, 2):
                        m.stride = (1, 1)
                    elif m.stride == (1, 1):
                        m.dilation = layer2_dilation
                        m.padding = layer2_dilation
                    else:
                        raise ValueError("unexpected stride")

        layer3_dilation = (4, 4)
        for b in resnet.layer3.children():
            for m in b.modules():
                if isinstance(m, nn.Conv2d):
                    if m.stride == (2, 2):
                        m.stride = (1, 1)
                    elif m.stride == (1, 1):
                        m.dilation = layer3_dilation
                        m.padding = layer3_dilation
                    else:
                        raise ValueError("unexpected stride")

        self.img_features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )

        self.output = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, padding="same", bias=False),
            nn.ReLU(),
            nn.Conv2d(128, n_output, kernel_size=1, padding="same"),
        )

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        # initialize the weights
        for m in self.output.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _apply(self, fn):
        super(MarkerDetNoiseResNet, self)._apply(fn)
        self.mean = fn(self.mean)
        self.std = fn(self.std)

    def forward(self, x):
        x = (x - self.mean) / self.std
        features = self.img_features(x)
        result = self.output(features)
        # use the sigmoid of the first output as the confidence
        result[:, 0] = torch.sigmoid(result[:, 0])
        return result


class MarkerDetectionInference:
    def __init__(self, model_path: str, cuda: int):
        if cuda >= 0:
            assert torch.cuda.is_available()
            num_devices = torch.cuda.device_count()
            assert cuda < num_devices
            self.device = torch.device("cuda:{}".format(cuda))
        else:
            self.device = torch.device("cpu")
        self.model = MarkerDetNoiseResNet(n_output=11)
        model_state_dict = torch.load(
            model_path, map_location=self.device, weights_only=True
        )["model"]
        self.model.load_state_dict(model_state_dict)
        self.model.to(self.device)
        self.model.eval()

    def load_images(
        self, img_dir: str, start_frame: int, end_frame: int, cameras: str
    ) -> ImageDataset:
        self.dataset = ImageDataset(
            img_dir=img_dir,
            start_frame=start_frame,
            end_frame=end_frame,
            cameras=cameras,
        )

    @torch.inference_mode()
    def infer_markers(self, batch_size: int = 16) -> dict:
        dataloader = torch.utils.data.DataLoader(
            self.dataset, batch_size=batch_size, shuffle=False, num_workers=4
        )
        all_results = []
        t0 = datetime.datetime.now()
        for imgs, cameras, frames in dataloader:
            imgs = imgs.to(self.device)
            outputs = self.model(imgs)
            outputs = outputs.cpu().numpy()
            markers = []
            for output in outputs:
                marker = label_to_marker(
                    output,
                    boundary_threshold=1,
                )
                marker = np.array([m for m in marker if marker_is_proper(m)])
                markers.append(marker)
            for i in range(len(cameras)):
                all_results.append((cameras[i], frames[i], markers[i], imgs[i]))
        t1 = datetime.datetime.now()
        print("Marker Detection time:", t1 - t0)
        return all_results


def label_to_marker(
    label: Union[torch.Tensor, np.ndarray],
    threshold: float = 0.5,
    grid_size: int = 8,
    valid_grids=None,
    remove_out_of_bound=True,
    boundary_threshold: float = 0.0,
    remove_duplicate: bool = True,
):
    if isinstance(label, torch.Tensor):
        label = label.numpy()
    if label.ndim == 4:
        # only support batch size 1
        label = label[0]
    if valid_grids is None:
        if remove_out_of_bound:
            if remove_duplicate:
                valid = (
                    (label[0] >= threshold)
                    & (label[1] >= -boundary_threshold)
                    & (label[1] < grid_size + boundary_threshold)
                    & (label[2] >= -boundary_threshold)
                    & (label[2] < grid_size + boundary_threshold)
                )
                left_valid_grids = np.where(
                    valid & (label[1] < 0) & (label[2] >= 0) & (label[2] < grid_size)
                )
                right_valid_grids = np.where(
                    valid
                    & (label[1] >= grid_size)
                    & (label[2] >= 0)
                    & (label[2] < grid_size)
                )
                up_valid_grids = np.where(
                    valid & (label[2] < 0) & (label[1] >= 0) & (label[1] < grid_size)
                )
                down_valid_grids = np.where(
                    valid
                    & (label[2] >= grid_size)
                    & (label[1] >= 0)
                    & (label[1] < grid_size)
                )
                up_left_valid_grids = np.where(valid & (label[1] < 0) & (label[2] < 0))
                up_right_valid_grids = np.where(
                    valid & (label[1] >= grid_size) & (label[2] < 0)
                )
                down_left_valid_grids = np.where(
                    valid & (label[1] < 0) & (label[2] >= grid_size)
                )
                down_right_valid_grids = np.where(
                    valid & (label[1] >= grid_size) & (label[2] >= grid_size)
                )
                candidate_grids = [
                    left_valid_grids,
                    right_valid_grids,
                    up_valid_grids,
                    down_valid_grids,
                    up_left_valid_grids,
                    up_right_valid_grids,
                    down_left_valid_grids,
                    down_right_valid_grids,
                ]
                grid_offsets = [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ]
                for i in range(8):
                    xs = candidate_grids[i][1]
                    ys = candidate_grids[i][0]
                    for x, y in zip(xs, ys):
                        new_x = x + grid_offsets[i][0]
                        new_y = y + grid_offsets[i][1]
                        if label[0, y, x] > label[0, new_y, new_x]:
                            label[0, new_y, new_x] = label[0, y, x]
                            label[1:, new_y, new_x] = (
                                label[1:, y, x]
                                - np.tile(np.array(grid_offsets[i]), 5) * grid_size
                            )
                valid_grids = np.where(
                    (label[0] >= threshold)
                    & (label[1] >= 0)
                    & (label[1] < grid_size)
                    & (label[2] >= 0)
                    & (label[2] < grid_size)
                )
                valid_x = []
                valid_y = []
                for x, y in zip(valid_grids[1], valid_grids[0]):
                    keep = True
                    center = label[1:3, y, x] + np.array([x * grid_size, y * grid_size])
                    for i in range(8):
                        new_x = x + grid_offsets[i][0]
                        new_y = y + grid_offsets[i][1]
                        if (
                            new_x < 0
                            or new_x >= label.shape[2]
                            or new_y < 0
                            or new_y >= label.shape[1]
                        ):
                            continue
                        new_center = label[1:3, new_y, new_x] + np.array(
                            [new_x * grid_size, new_y * grid_size]
                        )
                        if (
                            label[0, y, x] < label[0, new_y, new_x]
                            and np.linalg.norm(center - new_center) < grid_size
                        ):
                            keep = False
                            break
                    if keep:
                        valid_x.append(x)
                        valid_y.append(y)
                valid_grids = (np.array(valid_y), np.array(valid_x))
            else:
                valid_grids = np.where(
                    (label[0] >= threshold)
                    & (label[1] >= -boundary_threshold)
                    & (label[1] < grid_size + boundary_threshold)
                    & (label[2] >= -boundary_threshold)
                    & (label[2] < grid_size + boundary_threshold)
                )
        else:
            valid_grids = np.where(label[0] >= threshold)
    if valid_grids[0].size == 0:
        return np.zeros((0, 5, 2))
    grid_top_left = np.stack([valid_grids[1], valid_grids[0]], axis=1) * grid_size
    markers = np.stack(
        [
            grid_top_left + label[1:3, valid_grids[0], valid_grids[1]].T,
            grid_top_left + label[3:5, valid_grids[0], valid_grids[1]].T,
            grid_top_left + label[5:7, valid_grids[0], valid_grids[1]].T,
            grid_top_left + label[7:9, valid_grids[0], valid_grids[1]].T,
            grid_top_left + label[9:11, valid_grids[0], valid_grids[1]].T,
        ],
        axis=1,
    )
    return markers


def marker_is_proper(
    marker: np.ndarray,
    min_short_edge: float = 6,
    max_short_edge: float = 100,
    min_long_edge: float = 6,
    max_long_edge: float = 100,
    max_cos: float = 0.9,
) -> bool:
    assert marker.shape == (5, 2), "Marker has 5 points"
    e1 = marker[1] - marker[0]
    e2 = marker[2] - marker[0]
    e3 = marker[3] - marker[0]
    e4 = marker[4] - marker[0]
    a1 = np.array([e1[0], e1[1], 0])
    a2 = np.array([e2[0], e2[1], 0])
    a3 = np.array([e3[0], e3[1], 0])
    a4 = np.array([e4[0], e4[1], 0])
    o = np.array([0, 0, -1])
    sin_1 = np.dot(np.cross(a1, a3), o)
    sin_2 = np.dot(np.cross(a2, a1), o)
    sin_3 = np.dot(np.cross(a3, a4), o)
    sin_4 = np.dot(np.cross(a4, a2), o)
    l1 = np.linalg.norm(e1)
    l2 = np.linalg.norm(e2)
    l3 = np.linalg.norm(e3)
    l4 = np.linalg.norm(e4)
    cos_1 = np.dot(e1, e3) / (l1 * l3)
    cos_2 = np.dot(e1, e2) / (l1 * l2)
    cos_3 = np.dot(e3, e4) / (l3 * l4)
    cos_4 = np.dot(e2, e4) / (l2 * l4)
    return (
        min_short_edge < l1 < max_short_edge
        and min_short_edge < l2 < max_short_edge
        and min_long_edge < l3 < max_long_edge
        and min_long_edge < l4 < max_long_edge
        and -max_cos < cos_1 < max_cos
        and -max_cos < cos_2 < max_cos
        and -max_cos < cos_3 < max_cos
        and -max_cos < cos_4 < max_cos
        and sin_1 > 0
        and sin_2 > 0
        and sin_3 > 0
        and sin_4 > 0
    )
