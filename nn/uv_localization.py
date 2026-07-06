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


def in_line(a, b, c):
    # return if three 2D points are in a line
    return (
        np.abs(np.cross(b - a, c - a) / np.linalg.norm(b - a) / np.linalg.norm(c - a))
        < 1e-6
    )


class UVResNet50_atrous(nn.Module):
    def __init__(self):
        super(UVResNet50_atrous, self).__init__()
        # use resnet_n_layers as the backbone
        # img shape is (B, 3, 160, 96)
        resnet = torchvision.models.resnet.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
            replace_stride_with_dilation=[False, True, True],
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.image_encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.stacker = nn.Conv2d(64 + 3, 64, kernel_size=1, stride=1, bias=False)
        # initialize the weights
        nn.init.kaiming_normal_(
            self.stacker.weight, mode="fan_out", nonlinearity="relu"
        )
        self.stack_encoder = nn.Sequential(
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(2048, 512, kernel_size=2, stride=2, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(512),
        )
        # initialize the weights
        for m in self.upsampler.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        self.output_layer = nn.Sequential(
            nn.Conv2d(512, 64, kernel_size=4, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 3, kernel_size=1),
        )
        # initialize the weights
        for m in self.output_layer.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _apply(self, fn):
        super(UVResNet50_atrous, self)._apply(fn)
        self.mean = fn(self.mean)
        self.std = fn(self.std)

    def forward(self, x):
        img, tmpl = x
        img = (img - self.mean) / self.std
        tmpl = (tmpl - self.mean) / self.std
        img_feature = self.image_encoder(img)
        stacked_feature = torch.cat([img_feature, tmpl], dim=1)
        stacked_feature = self.stacker(stacked_feature)
        final_feature = self.stack_encoder(stacked_feature)
        final_feature = self.upsampler(final_feature)
        output = self.output_layer(final_feature)
        output[:, 0] = torch.sigmoid(output[:, 0])
        return output


class UVLocalizationInference:
    def __init__(
        self,
        model_path: str,
        crop_info_path: str,
        cuda: int,
        markerW: int = 24,
        markerH: int = 24,
        inner_scale: float = 3,
        outer_scale: float = 4.6667,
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
        self.model = UVResNet50_atrous()
        self.model.load_state_dict(model_state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.A = (
            torch.from_numpy(
                np.array(
                    [
                        [1, 0, -0.5],
                        [0, 1, -0.5],
                        [0, 0, 1],
                    ],
                    np.float32,
                )
            )
            .unsqueeze(0)
            .to(self.device)
        )

        self.B = (
            torch.from_numpy(
                np.array(
                    [
                        [1, 0, 0.5],
                        [0, 1, 0.5],
                        [0, 0, 1],
                    ],
                    np.float32,
                )
            )
            .unsqueeze(0)
            .to(self.device)
        )

        self.markerW = markerW
        self.markerH = markerH
        self.inner_scale = inner_scale
        self.outer_scale = outer_scale

        self.crop_size = (
            int(self.markerW * self.outer_scale),
            int(self.markerH * self.outer_scale),
        )

        self.margin_w = (self.crop_size[0] - markerW * self.inner_scale) / 2
        self.margin_h = (self.crop_size[1] - markerH * self.inner_scale) / 2
        self.offset_xs = np.arange(
            self.margin_w,
            self.crop_size[0] - self.margin_w + 1,
            self.inner_scale,
            dtype=np.float32,
        )
        self.offset_ys = np.arange(
            self.margin_h,
            self.crop_size[1] - self.margin_h + 1,
            self.inner_scale,
            dtype=np.float32,
        )
        self.offset_xs_t = (
            torch.from_numpy(self.offset_xs).unsqueeze(0).unsqueeze(0).to(self.device)
        )
        self.offset_ys_t = (
            torch.from_numpy(self.offset_ys).unsqueeze(0).unsqueeze(-1).to(self.device)
        )

        self.load_crop_info(crop_info_path)

    def load_crop_info(self, crop_info_path: str):
        with h5py.File(crop_info_path, "r") as f:
            self.crop_types = f["crop_types"][:]
            self.n_crops = len(self.crop_types)
            self.noise_2d = f["noise_2d"][:]
            self.noise_availables = f["noise_availables"][:]
            self.neighbor_ids = f["marker_ids"][:]
            self.textures = f["textures"][:]
        self.textures = self.textures.transpose(0, 3, 1, 2).astype(np.float32) / 255
        self.textures = torch.from_numpy(self.textures).to(self.device)
        self.noise_availables = self.noise_availables.reshape(
            self.noise_availables.shape[0], -1
        )

    @torch.inference_mode()
    def localize_uv(self, recognition_results, detection_results, batch_size=256):
        t0 = datetime.datetime.now()
        results = []
        for i in range(len(recognition_results)):
            recognition_result = recognition_results[i]
            detection_result = detection_results[i]
            camera, frame, markers, labels, confidences = recognition_result
            _, _, _, image = detection_result
            crop_ids, srcs, dsts = self.get_crop_ids(marker_ids=labels, markers=markers)
            src = torch.from_numpy(srcs.astype(np.float32)).to(self.device)
            dst = torch.from_numpy(
                (
                    dsts * self.inner_scale + np.array([self.margin_w, self.margin_h])
                ).astype(np.float32)
            ).to(self.device)
            N = src.shape[0]

            M = KGT.get_perspective_transform(src, dst)
            M_inv = KGT.get_perspective_transform(dst, src)
            M = torch.matmul(torch.matmul(self.A, M), self.B)
            M_inv = torch.matmul(torch.matmul(self.A, M_inv), self.B)
            img_batched = image.unsqueeze(0).expand(N, -1, -1, -1)  # [N, 3, H, W]
            warped_imgs = KGT.warp_perspective(img_batched, M, dsize=self.crop_size)

            textures = self.textures[crop_ids]
            outputs = torch.zeros(
                (N, 3, self.markerH + 1, self.markerW + 1),
                dtype=torch.float32,
                device=self.device,
            )
            for j in range(0, N, batch_size):
                end = min(j + batch_size, N)
                outputs[j:end] = self.model.forward(
                    [warped_imgs[j:end], textures[j:end]]
                )
            outputs = outputs.permute(0, 2, 3, 1).contiguous()
            outputs[:, :, :, 1] += self.offset_xs_t
            outputs[:, :, :, 2] += self.offset_ys_t
            results.append((camera, frame, outputs, warped_imgs, crop_ids, M_inv))

        t1 = datetime.datetime.now()
        print("UV localization time:", t1 - t0)
        return results

    def get_crop_ids(self, marker_ids, markers):
        markerH = self.markerH
        markerW = self.markerW
        hMarkerW = markerW // 2
        hMarkerH = markerH // 2
        markerW2 = markerW * 2
        markerH2 = markerH * 2
        outer_neighbor_mapping = np.array(
            [
                [4, 0, 1, 7, 8],
                [5, 1, 2, 8, 9],
                [6, 2, 3, 9, 10],
                [11, 7, 8, 13, 14],
                [12, 9, 10, 15, 16],
                [17, 13, 14, 20, 21],
                [18, 14, 15, 21, 22],
                [19, 15, 16, 22, 23],
            ]
        )
        outer_orders = [
            8,
            9,
            14,
            15,
            5,
            11,
            12,
            18,
            4,
            6,
            17,
            19,
            1,
            2,
            7,
            10,
            13,
            16,
            21,
            22,
            0,
            3,
            20,
            23,
        ]
        outer_dsts = np.array(
            [
                [-markerW, -markerH],
                [0, -markerH],
                [markerW, -markerH],
                [markerW2, -markerH],
                [-hMarkerW, -hMarkerH],
                [hMarkerW, -hMarkerH],
                [hMarkerW + markerW, -hMarkerH],
                [-markerW, 0],
                [0, 0],
                [markerW, 0],
                [markerW2, 0],
                [-hMarkerW, hMarkerH],
                [hMarkerW + markerW, hMarkerH],
                [-markerW, markerH],
                [0, markerH],
                [markerW, markerH],
                [markerW2, markerH],
                [-hMarkerW, hMarkerH + markerH],
                [hMarkerW, hMarkerH + markerH],
                [hMarkerW + markerW, hMarkerH + markerH],
                [-markerW, markerH2],
                [0, markerH2],
                [markerW, markerH2],
                [markerW2, markerH2],
            ]
        )
        crop_ids = []
        srcs = []
        dsts = []
        marker_dict = {
            marker_id: marker for marker_id, marker in zip(marker_ids, markers)
        }
        for crop_id in range(len(self.crop_types)):
            crop_type = self.crop_types[crop_id]
            neighbor_ids = self.neighbor_ids[crop_id]
            if crop_type == 0:
                neighbor_id = neighbor_ids[0]
                assert neighbor_id == crop_id
                if crop_id in marker_dict:
                    srcs.append(marker_dict[crop_id][1:])
                    dsts.append(
                        np.array(
                            [
                                [0, 0],
                                [markerW, 0],
                                [0, markerH],
                                [markerW, markerH],
                            ]
                        )
                    )
                    crop_ids.append(crop_id)
            elif crop_type == -1:
                chosen_neighbors = []
                neighbor_ids = self.neighbor_ids[crop_id]
                outer_point_count = np.zeros((24,), dtype=np.int32)
                outer_point_coord = np.zeros((24, 2), dtype=np.float32)
                for n, neighbor_id in enumerate(neighbor_ids):
                    if neighbor_id in marker_dict:
                        outer_point_count[outer_neighbor_mapping[n]] += 1
                        outer_point_coord[outer_neighbor_mapping[n]] += marker_dict[
                            neighbor_id
                        ]
                for outer_point_id in outer_orders:
                    if outer_point_count[outer_point_id] > 0:
                        if len(chosen_neighbors) >= 2:
                            valid = True
                            for j in range(len(chosen_neighbors) - 1):
                                for k in range(j + 1, len(chosen_neighbors)):
                                    if in_line(
                                        outer_dsts[chosen_neighbors[j]],
                                        outer_dsts[chosen_neighbors[k]],
                                        outer_dsts[outer_point_id],
                                    ):
                                        valid = False
                                        break
                                    if not valid:
                                        break
                                if not valid:
                                    break
                            if not valid:
                                continue
                        chosen_neighbors.append(outer_point_id)
                        if len(chosen_neighbors) == 3:
                            break
                if len(chosen_neighbors) == 3:
                    src_0 = (
                        outer_point_coord[chosen_neighbors[0]]
                        / outer_point_count[chosen_neighbors[0]]
                    )
                    src_1 = (
                        outer_point_coord[chosen_neighbors[1]]
                        / outer_point_count[chosen_neighbors[1]]
                    )
                    src_2 = (
                        outer_point_coord[chosen_neighbors[2]]
                        / outer_point_count[chosen_neighbors[2]]
                    )
                    src_3 = (src_0 + src_1 + src_2) / 3
                    srcs.append(np.array([src_0, src_1, src_2, src_3]))
                    dst_0 = outer_dsts[chosen_neighbors[0]]
                    dst_1 = outer_dsts[chosen_neighbors[1]]
                    dst_2 = outer_dsts[chosen_neighbors[2]]
                    dst_3 = (dst_0 + dst_1 + dst_2) / 3
                    dsts.append(
                        np.array(
                            [
                                dst_0,
                                dst_1,
                                dst_2,
                                dst_3,
                            ]
                        )
                    )
                    crop_ids.append(crop_id)
            elif crop_type == 1:
                finished = False
                neighbor_id = [
                    neighbor_ids[0],
                    neighbor_ids[1],
                ]
                if neighbor_id[0] in marker_dict and neighbor_id[1] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                    ]
                    src = np.array(
                        [
                            marker[0][0],
                            0.5 * (marker[0][2] + marker[1][1]),
                            0.5 * (marker[0][4] + marker[1][3]),
                            marker[1][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, hMarkerH],
                            [hMarkerW, 0],
                            [hMarkerW, markerH],
                            [markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[0] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                    ]
                    src = marker[0][1:]
                    dst = np.array(
                        [
                            [-hMarkerW, 0],
                            [hMarkerW, 0],
                            [-hMarkerW, markerH],
                            [hMarkerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[1] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[1]],
                    ]
                    src = marker[0][1:]
                    dst = np.array(
                        [
                            [hMarkerW, 0],
                            [hMarkerW + markerW, 0],
                            [hMarkerW, markerH],
                            [hMarkerW + markerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                if finished:
                    crop_ids.append(crop_id)
                    srcs.append(src)
                    dsts.append(dst)
            elif crop_type == 2:
                finished = False
                neighbor_id = [
                    neighbor_ids[0],
                    neighbor_ids[1],
                ]
                if neighbor_id[0] in marker_dict and neighbor_id[1] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                    ]
                    src = np.array(
                        [
                            0.5 * (marker[0][3] + marker[1][1]),
                            marker[0][0],
                            marker[1][0],
                            0.5 * (marker[0][4] + marker[1][2]),
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, hMarkerH],
                            [hMarkerW, 0],
                            [hMarkerW, markerH],
                            [markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[0] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                    ]
                    src = marker[0][1:]
                    dst = np.array(
                        [
                            [0, -hMarkerH],
                            [markerW, -hMarkerH],
                            [0, hMarkerH],
                            [markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[1] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[1]],
                    ]
                    src = marker[0][1:]
                    dst = np.array(
                        [
                            [0, hMarkerH],
                            [markerW, hMarkerH],
                            [0, hMarkerH + markerH],
                            [markerW, hMarkerH + markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                if finished:
                    crop_ids.append(crop_id)
                    srcs.append(src)
                    dsts.append(dst)
            elif crop_type == 3:
                finished = False
                neighbor_id = [
                    neighbor_ids[0],
                    neighbor_ids[1],
                    neighbor_ids[2],
                    neighbor_ids[3],
                ]
                if (
                    neighbor_id[0] in marker_dict
                    and neighbor_id[1] in marker_dict
                    and neighbor_id[2] in marker_dict
                    and neighbor_id[3] in marker_dict
                ):
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                        marker_dict[neighbor_id[2]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            marker[0][0],
                            marker[1][0],
                            marker[2][0],
                            marker[3][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, 0],
                            [markerW, 0],
                            [0, markerH],
                            [markerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif (
                    neighbor_id[0] in marker_dict
                    and neighbor_id[1] in marker_dict
                    and neighbor_id[2] in marker_dict
                ):
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                        marker_dict[neighbor_id[2]],
                    ]
                    src = np.array(
                        [
                            0.5 * (marker[0][3] + marker[2][1]),
                            0.5 * (marker[0][2] + marker[1][1]),
                            marker[2][0],
                            marker[1][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [-hMarkerW, hMarkerH],
                            [hMarkerW, -hMarkerH],
                            [0, markerH],
                            [markerW, 0],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif (
                    neighbor_id[0] in marker_dict
                    and neighbor_id[1] in marker_dict
                    and neighbor_id[3] in marker_dict
                ):
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            marker[0][0],
                            0.5 * (marker[0][2] + marker[1][1]),
                            marker[2][0],
                            0.5 * (marker[1][4] + marker[2][2]),
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, 0],
                            [hMarkerW, -hMarkerH],
                            [markerW, markerH],
                            [hMarkerW + markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif (
                    neighbor_id[0] in marker_dict
                    and neighbor_id[2] in marker_dict
                    and neighbor_id[3] in marker_dict
                ):
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[2]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            0.5 * (marker[0][3] + marker[1][1]),
                            marker[0][0],
                            0.5 * (marker[1][4] + marker[2][3]),
                            marker[2][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [-hMarkerW, hMarkerH],
                            [0, 0],
                            [hMarkerW, hMarkerH + markerH],
                            [markerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif (
                    neighbor_id[1] in marker_dict
                    and neighbor_id[2] in marker_dict
                    and neighbor_id[3] in marker_dict
                ):
                    marker = [
                        marker_dict[neighbor_id[1]],
                        marker_dict[neighbor_id[2]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            marker[1][0],
                            marker[0][0],
                            0.5 * (marker[1][4] + marker[2][3]),
                            0.5 * (marker[0][4] + marker[2][2]),
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, markerH],
                            [markerW, 0],
                            [hMarkerW, hMarkerH + markerH],
                            [hMarkerW + markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[0] in marker_dict and neighbor_id[1] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[1]],
                    ]
                    src = np.array(
                        [
                            marker[0][0],
                            marker[1][0],
                            0.5 * (marker[0][3] + marker[0][4]),
                            0.5 * (marker[1][3] + marker[1][4]),
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, 0],
                            [markerW, 0],
                            [0, hMarkerH],
                            [markerW, hMarkerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[0] in marker_dict and neighbor_id[2] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[0]],
                        marker_dict[neighbor_id[2]],
                    ]
                    src = np.array(
                        [
                            marker[0][0],
                            0.5 * (marker[0][2] + marker[0][4]),
                            marker[1][0],
                            0.5 * (marker[1][2] + marker[1][4]),
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, 0],
                            [hMarkerW, 0],
                            [0, markerH],
                            [hMarkerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[1] in marker_dict and neighbor_id[3] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[1]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            0.5 * (marker[0][1] + marker[0][3]),
                            marker[0][0],
                            0.5 * (marker[1][1] + marker[1][3]),
                            marker[1][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [hMarkerW, 0],
                            [markerW, 0],
                            [hMarkerW, markerH],
                            [markerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                elif neighbor_id[2] in marker_dict and neighbor_id[3] in marker_dict:
                    marker = [
                        marker_dict[neighbor_id[2]],
                        marker_dict[neighbor_id[3]],
                    ]
                    src = np.array(
                        [
                            0.5 * (marker[0][1] + marker[0][2]),
                            0.5 * (marker[1][1] + marker[1][2]),
                            marker[0][0],
                            marker[1][0],
                        ]
                    ).astype(np.float32)
                    dst = np.array(
                        [
                            [0, hMarkerH],
                            [markerW, hMarkerH],
                            [0, markerH],
                            [markerW, markerH],
                        ]
                    ).astype(np.float32)
                    finished = True
                if finished:
                    crop_ids.append(crop_id)
                    srcs.append(src)
                    dsts.append(dst)
            else:
                raise ValueError("Invalid crop type")
        crop_ids = np.array(crop_ids)
        srcs = np.array(srcs)
        dsts = np.array(dsts)
        return crop_ids, srcs, dsts
