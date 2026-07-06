import warp as wp
import numpy as np
import torch
import h5py
import os


class RecoverMesh2DPipeline:

    def __init__(
        self,
        markerW: int,
        markerH: int,
        crop_info_path: str,
        mesh_crop_info_path: str,
        mesh_npz_path: str,
        cuda: int = 0,
    ):
        self.markerW = markerW
        self.markerH = markerH
        if cuda >= 0:
            assert torch.cuda.is_available()
            num_devices = torch.cuda.device_count()
            assert cuda < num_devices
            self.device = torch.device("cuda:{}".format(cuda))
            self.warp_device = "cuda:{}".format(cuda)
        else:
            self.device = torch.device("cpu")
            self.warp_device = "cpu"

        self.load_crop_info(crop_info_path)
        self.load_mesh_crop_info(mesh_crop_info_path, mesh_npz_path)

    def load_crop_info(self, crop_info_path: str):
        with h5py.File(crop_info_path, "r") as f:
            self.noise_availables = f["noise_availables"][:]
            self.n_crops = len(self.noise_availables)

        self.noise_availables_wp = wp.from_numpy(
            self.noise_availables,
            dtype=bool,
            device=self.warp_device,
            shape=self.noise_availables.shape,
        )

    def load_mesh_crop_info(
        self,
        mesh_crop_info_path: str,
        mesh_npz_path: str,
    ):
        with h5py.File(mesh_crop_info_path, "r") as f:
            self.corners_info = f["corners_info"][:]
            self.corners_indices = f["corners_indices"][:]
            self.edges_info = f["edges_info"][:]
            self.edges_indices = f["edges_indices"][:]
            self.inners_info = f["inners_info"][:]
            self.inners_indices = f["inners_indices"][:]

        self.corners_indices_wp = wp.from_numpy(
            self.corners_indices,
            shape=(len(self.corners_indices)),
            dtype=wp.int32,
            device=self.warp_device,
        )
        self.corners_info_wp = wp.from_numpy(
            self.corners_info,
            shape=(len(self.corners_indices), 9),
            dtype=wp.vec3i,
            device=self.warp_device,
        )

        self.edges_indices_wp = wp.from_numpy(
            self.edges_indices,
            shape=(len(self.edges_indices)),
            dtype=wp.int32,
            device=self.warp_device,
        )
        self.edges_info_wp = wp.from_numpy(
            self.edges_info,
            shape=(len(self.edges_indices), 6),
            dtype=wp.vec3i,
            device=self.warp_device,
        )

        self.inners_indices_wp = wp.from_numpy(
            self.inners_indices,
            shape=(len(self.inners_indices)),
            dtype=wp.int32,
            device=self.warp_device,
        )
        self.inners_info_wp = wp.from_numpy(
            self.inners_info,
            shape=(len(self.inners_indices), 4),
            dtype=wp.vec3i,
            device=self.warp_device,
        )

        data = np.load(mesh_npz_path)
        self.n_vert = len(data["V"])

    @wp.kernel
    def get_crop_info(
        crop_ids: wp.array1d(dtype=wp.int32),
        predicteds: wp.array3d(dtype=wp.vec3f),
        noise_availables: wp.array3d(dtype=bool),
        M_invs: wp.array1d(dtype=wp.mat33f),
        crop_noise_2d: wp.array3d(dtype=wp.vec2f),
        crop_noise_availables: wp.array3d(dtype=bool),
        crop_scores: wp.array3d(dtype=wp.float32),
        threshold: wp.float32,
    ):

        # get thread index
        id, y, x = wp.tid()

        crop_id = crop_ids[id]
        M_inv = M_invs[id]
        predicted = predicteds[id, y, x]
        noise_available = noise_availables[crop_id, y, x]
        valid = predicted[0] > threshold and noise_available

        if valid:
            projected = wp.vec3f(predicted[1], predicted[2], 1.0)
            projected = M_inv * projected
            crop_noise_2d[crop_id, y, x] = wp.vec2f(
                projected[0] / projected[2], projected[1] / projected[2]
            )
            crop_noise_availables[crop_id, y, x] = True
            crop_scores[crop_id, y, x] = predicted[0]

    @wp.kernel
    def recover_corner_vert_2d(
        crop_noise_2d: wp.array3d(dtype=wp.vec2f),
        crop_noise_availables: wp.array3d(dtype=bool),
        crop_scores: wp.array3d(dtype=wp.float32),
        indices: wp.array1d(dtype=wp.int32),
        infos: wp.array2d(dtype=wp.vec3i),
        threshold: wp.float32,
        valid: wp.array2d(dtype=bool),
        w: wp.array2d(dtype=wp.float32),
        p: wp.array2d(dtype=wp.vec2f),
        recovered: wp.array1d(dtype=bool),
        coord2D: wp.array1d(dtype=wp.vec2f),
        score: wp.array1d(dtype=wp.float32),
        need_filter: wp.array1d(dtype=bool),
    ):
        hMarkerH = wp.static(12.0)
        hMarkerW = wp.static(12.0)
        n_candidates = wp.static(9)
        # get thread index
        id = wp.tid()
        vi = indices[id]
        info = infos[id]

        wp_sum = wp.vec2f(0.0, 0.0)
        p_sum = wp.vec2f(0.0, 0.0)
        w_sum = 0.0
        wscore_sum = 0.0
        count = 0

        # calculate mean
        for i in range(n_candidates):
            valid[id, i] = (info[i].x != -1) and (
                crop_noise_availables[info[i].x, info[i].y, info[i].z]
            )
            count += wp.int32(valid[id, i])
            # p[id, i] = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     crop_noise_2d[info[i].x, info[i].y, info[i].z],
            # )
            p[id, i] = wp.where(
                valid[id, i],
                crop_noise_2d[info[i].x, info[i].y, info[i].z],
                wp.vec2f(0.0, 0.0),
            )
            # w[id, i] = wp.select(
            #     valid[id, i],
            #     wp.float32(0.0),
            #     wp.float32(
            #         (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
            #         * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
            #     ),
            # )
            w[id, i] = wp.where(
                valid[id, i],
                wp.float32(
                    (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
                    * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
                ),
                wp.float32(0.0),
            )
            wp_sum += w[id, i] * p[id, i]
            wscore_sum += w[id, i] * crop_scores[info[i].x, info[i].y, info[i].z]
            w_sum += w[id, i]
            p_sum += p[id, i]

        wp_mean = wp_sum / w_sum
        wscore_mean = wscore_sum / w_sum
        p_mean = p_sum / wp.float32(count)

        # calculate var
        s_sum = wp.vec2f(0.0, 0.0)
        for i in range(n_candidates):
            d = p[id, i] - p_mean
            # s = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     wp.vec2f(d.x * d.x, d.y * d.y),
            # )
            s = wp.where(
                valid[id, i],
                wp.vec2f(d.x * d.x, d.y * d.y),
                wp.vec2f(0.0, 0.0),
            )
            s_sum += s
        std = wp.sqrt(s_sum.x / wp.float32(count - 1) + s_sum.y / wp.float32(count - 1))
        need_filter[id] = count >= 2 and std > threshold
        recovered[vi] = count > 0
        coord2D[vi] = wp_mean
        score[vi] = wscore_mean

    @wp.kernel
    def recover_edge_vert_2d(
        crop_noise_2d: wp.array3d(dtype=wp.vec2f),
        crop_noise_availables: wp.array3d(dtype=bool),
        crop_scores: wp.array3d(dtype=wp.float32),
        indices: wp.array1d(dtype=wp.int32),
        infos: wp.array2d(dtype=wp.vec3i),
        threshold: wp.float32,
        valid: wp.array2d(dtype=bool),
        w: wp.array2d(dtype=wp.float32),
        p: wp.array2d(dtype=wp.vec2f),
        recovered: wp.array1d(dtype=bool),
        coord2D: wp.array1d(dtype=wp.vec2f),
        score: wp.array1d(dtype=wp.float32),
        need_filter: wp.array1d(dtype=bool),
    ):
        hMarkerH = wp.static(12.0)
        hMarkerW = wp.static(12.0)
        n_candidates = wp.static(6)
        # get thread index
        id = wp.tid()
        vi = indices[id]
        info = infos[id]

        wp_sum = wp.vec2f(0.0, 0.0)
        p_sum = wp.vec2f(0.0, 0.0)
        w_sum = 0.0
        wscore_sum = 0.0
        count = 0

        # calculate mean
        for i in range(n_candidates):
            valid[id, i] = (info[i].x != -1) and (
                crop_noise_availables[info[i].x, info[i].y, info[i].z]
            )
            count += wp.int32(valid[id, i])
            # p[id, i] = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     crop_noise_2d[info[i].x, info[i].y, info[i].z],
            # )
            p[id, i] = wp.where(
                valid[id, i],
                crop_noise_2d[info[i].x, info[i].y, info[i].z],
                wp.vec2f(0.0, 0.0),
            )
            # w[id, i] = wp.select(
            #     valid[id, i],
            #     wp.float32(0.0),
            #     wp.float32(
            #         (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
            #         * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
            #     ),
            # )
            w[id, i] = wp.where(
                valid[id, i],
                wp.float32(
                    (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
                    * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
                ),
                wp.float32(0.0),
            )
            wp_sum += w[id, i] * p[id, i]
            wscore_sum += w[id, i] * crop_scores[info[i].x, info[i].y, info[i].z]
            w_sum += w[id, i]
            p_sum += p[id, i]

        wp_mean = wp_sum / w_sum
        wscore_mean = wscore_sum / w_sum
        p_mean = p_sum / wp.float32(count)

        # calculate var
        s_sum = wp.vec2f(0.0, 0.0)
        for i in range(n_candidates):
            d = p[id, i] - p_mean
            # s = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     wp.vec2f(d.x * d.x, d.y * d.y),
            # )
            s = wp.where(
                valid[id, i],
                wp.vec2f(d.x * d.x, d.y * d.y),
                wp.vec2f(0.0, 0.0),
            )
            s_sum += s
        std = wp.sqrt(s_sum.x / wp.float32(count - 1) + s_sum.y / wp.float32(count - 1))
        need_filter[id] = count >= 2 and std > threshold
        recovered[vi] = count > 0
        coord2D[vi] = wp_mean
        score[vi] = wscore_mean

    @wp.kernel
    def recover_inner_vert_2d(
        crop_noise_2d: wp.array3d(dtype=wp.vec2f),
        crop_noise_availables: wp.array3d(dtype=bool),
        crop_scores: wp.array3d(dtype=wp.float32),
        indices: wp.array1d(dtype=wp.int32),
        infos: wp.array2d(dtype=wp.vec3i),
        threshold: wp.float32,
        valid: wp.array2d(dtype=bool),
        w: wp.array2d(dtype=wp.float32),
        p: wp.array2d(dtype=wp.vec2f),
        recovered: wp.array1d(dtype=bool),
        coord2D: wp.array1d(dtype=wp.vec2f),
        score: wp.array1d(dtype=wp.float32),
        need_filter: wp.array1d(dtype=bool),
    ):
        hMarkerH = wp.static(12.0)
        hMarkerW = wp.static(12.0)
        n_candidates = wp.static(4)
        # get thread index
        id = wp.tid()
        vi = indices[id]
        info = infos[id]

        wp_sum = wp.vec2f(0.0, 0.0)
        p_sum = wp.vec2f(0.0, 0.0)
        w_sum = 0.0
        wscore_sum = 0.0
        count = 0

        # calculate mean
        for i in range(n_candidates):
            valid[id, i] = (info[i].x != -1) and (
                crop_noise_availables[info[i].x, info[i].y, info[i].z]
            )
            count += wp.int32(valid[id, i])
            # p[id, i] = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     crop_noise_2d[info[i].x, info[i].y, info[i].z],
            # )
            p[id, i] = wp.where(
                valid[id, i],
                crop_noise_2d[info[i].x, info[i].y, info[i].z],
                wp.vec2f(0.0, 0.0),
            )
            # w[id, i] = wp.select(
            #     valid[id, i],
            #     wp.float32(0.0),
            #     wp.float32(
            #         (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
            #         * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
            #     ),
            # )
            w[id, i] = wp.where(
                valid[id, i],
                wp.float32(
                    (1.0 + hMarkerH - abs(wp.float32(info[i].y) - hMarkerH))
                    * (1.0 + hMarkerW - abs(wp.float32(info[i].z) - hMarkerW))
                ),
                wp.float32(0.0),
            )
            wp_sum += w[id, i] * p[id, i]
            wscore_sum += w[id, i] * crop_scores[info[i].x, info[i].y, info[i].z]
            w_sum += w[id, i]
            p_sum += p[id, i]

        wp_mean = wp_sum / w_sum
        wscore_mean = wscore_sum / w_sum
        p_mean = p_sum / wp.float32(count)

        # calculate var
        s_sum = wp.vec2f(0.0, 0.0)
        for i in range(n_candidates):
            d = p[id, i] - p_mean
            # s = wp.select(
            #     valid[id, i],
            #     wp.vec2f(0.0, 0.0),
            #     wp.vec2f(d.x * d.x, d.y * d.y),
            # )
            s = wp.where(
                valid[id, i],
                wp.vec2f(d.x * d.x, d.y * d.y),
                wp.vec2f(0.0, 0.0),
            )
            s_sum += s
        std = wp.sqrt(s_sum.x / wp.float32(count - 1) + s_sum.y / wp.float32(count - 1))
        need_filter[id] = count >= 2 and std > threshold
        recovered[vi] = count > 0
        coord2D[vi] = wp_mean
        score[vi] = wscore_mean

    def recover_mesh_2d_warp(
        self, uv_result, threshold: float = 0.9, std_threshold: float = 1.0
    ):
        markerW = self.markerW
        markerH = self.markerH
        camera, frame, outputs, warped_imgs, crop_ids, M_invs = uv_result
        crop_ids = wp.from_numpy(crop_ids, dtype=wp.int32, device=self.warp_device)

        crop_noise_2d = wp.zeros(
            (self.n_crops, markerH + 1, markerW + 1),
            dtype=wp.vec2f,
            device=self.warp_device,
        )
        crop_noise_availables = wp.zeros(
            (self.n_crops, markerH + 1, markerW + 1),
            dtype=bool,
            device=self.warp_device,
        )
        crop_scores = wp.zeros(
            (self.n_crops, markerH + 1, markerW + 1),
            dtype=wp.float32,
            device=self.warp_device,
        )

        crop_ids = wp.from_numpy(crop_ids, dtype=wp.int32, device=self.warp_device)
        predicted = wp.from_torch(outputs, dtype=wp.vec3f)
        M_invs = wp.from_torch(
            M_invs,
            dtype=wp.mat33f,
        )
        wp.launch(
            self.get_crop_info,
            dim=(len(crop_ids), markerH + 1, markerW + 1),
            inputs=[
                crop_ids,
                predicted,
                self.noise_availables_wp,
                M_invs,
                crop_noise_2d,
                crop_noise_availables,
                crop_scores,
                threshold,
            ],
            device=self.warp_device,
        )

        recovered = wp.zeros(self.n_vert, dtype=bool, device=self.warp_device)
        coord2D = wp.zeros(self.n_vert, dtype=wp.vec2f, device=self.warp_device)
        score = wp.zeros(self.n_vert, dtype=wp.float32, device=self.warp_device)
        corner_need_filter = wp.zeros(
            len(self.corners_indices), dtype=bool, device=self.warp_device
        )
        corner_valid = wp.zeros(
            (len(self.corners_indices), 9), dtype=bool, device=self.warp_device
        )
        corner_w = wp.zeros(
            (len(self.corners_indices), 9),
            dtype=wp.float32,
            device=self.warp_device,
        )
        corner_p = wp.zeros(
            (len(self.corners_indices), 9), dtype=wp.vec2f, device=self.warp_device
        )
        wp.launch(
            self.recover_corner_vert_2d,
            dim=len(self.corners_indices),
            inputs=[
                crop_noise_2d,
                crop_noise_availables,
                crop_scores,
                self.corners_indices_wp,
                self.corners_info_wp,
                wp.float32(std_threshold),
                corner_valid,
                corner_w,
                corner_p,
                recovered,
                coord2D,
                score,
                corner_need_filter,
            ],
            device=self.warp_device,
        )

        edge_need_filter = wp.zeros(
            len(self.edges_indices), dtype=bool, device=self.warp_device
        )
        edge_valid = wp.zeros(
            (len(self.edges_indices), 6), dtype=bool, device=self.warp_device
        )
        edge_w = wp.zeros(
            (len(self.edges_indices), 6), dtype=wp.float32, device=self.warp_device
        )
        edge_p = wp.zeros(
            (len(self.edges_indices), 6), dtype=wp.vec2f, device=self.warp_device
        )
        wp.launch(
            self.recover_edge_vert_2d,
            dim=len(self.edges_indices),
            inputs=[
                crop_noise_2d,
                crop_noise_availables,
                crop_scores,
                self.edges_indices_wp,
                self.edges_info_wp,
                wp.float32(std_threshold),
                edge_valid,
                edge_w,
                edge_p,
                recovered,
                coord2D,
                score,
                edge_need_filter,
            ],
            device=self.warp_device,
        )

        inner_need_filter = wp.zeros(
            len(self.inners_indices), dtype=bool, device=self.warp_device
        )
        inner_valid = wp.zeros(
            (len(self.inners_indices), 4), dtype=bool, device=self.warp_device
        )
        inner_w = wp.zeros(
            (len(self.inners_indices), 4), dtype=wp.float32, device=self.warp_device
        )
        inner_p = wp.zeros(
            (len(self.inners_indices), 4), dtype=wp.vec2f, device=self.warp_device
        )
        wp.launch(
            self.recover_inner_vert_2d,
            dim=len(self.inners_indices),
            inputs=[
                crop_noise_2d,
                crop_noise_availables,
                crop_scores,
                self.inners_indices_wp,
                self.inners_info_wp,
                wp.float32(std_threshold),
                inner_valid,
                inner_w,
                inner_p,
                recovered,
                coord2D,
                score,
                inner_need_filter,
            ],
            device=self.warp_device,
        )

        recovered = recovered.numpy()
        coord2D = coord2D.numpy()
        score = score.numpy()
        recovered_coord2D = coord2D[recovered]
        recovered_vert = np.where(recovered)[0]
        recovered_score = score[recovered]
        return camera, frame, recovered_coord2D, recovered_vert, recovered_score

    def output_coords_2d(self, recover_result: tuple, output_dir: str):
        camera, frame, recovered_coord2D, recovered_vert, recovered_score = (
            recover_result
        )
        filename = os.path.join(output_dir, f"{camera}{frame:05d}.npz")
        np.savez(
            filename,
            coords=recovered_coord2D.astype(np.float64),
            recovered_vert=recovered_vert.astype(np.int32),
            recovered_score=recovered_score.astype(np.float32),
        )
