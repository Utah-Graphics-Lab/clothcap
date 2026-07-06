import ctypes
import os

def _preload_libstdcxx():
    for path in [
        "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
        "/usr/lib64/libstdc++.so.6",
        "/usr/local/lib/libstdc++.so.6",
    ]:
        if os.path.exists(path):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                continue

_preload_libstdcxx()


def _add_windows_dll_dirs():
    # Since Python 3.8 the loader no longer searches PATH for an extension's
    # dependent DLLs. A CUDA-enabled _triangulate (built against an external
    # Ceres) links the CUDA runtime (cusparse/cusolver/cublas/cudart), which
    # lives in the toolkit's bin rather than next to the .pyd, so make it
    # discoverable explicitly. Other runtime DLLs are deployed beside the .pyd.
    if os.name != "nt":
        return
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cuda_bin = os.path.join(cuda_path, "bin")
        if os.path.isdir(cuda_bin):
            os.add_dll_directory(cuda_bin)


_add_windows_dll_dirs()

from _triangulate import triangulate_frame as _triangulate_frame

import argparse
import json

import numpy as np
import yaml


def run_triangulation(
    camera_params_file: str,
    mesh_neighbor_file: str,
    coords_2d_dir: str,
    coords_3d_dir: str,
    start_frame: int,
    end_frame: int,
    cameras: str = "ABCDEFGHIJKLMNOP",
    thres2: float = 0.5,
    thres3: float = 1.0,
    n_threads: int = 16,
    smooth_scale: float = 100.0,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
    smooth_thres: float = 1000.0,
):
    os.makedirs(coords_3d_dir, exist_ok=True)

    with open(camera_params_file) as f:
        data = json.load(f)
    camera_params = np.array([data[c][:15] for c in cameras], dtype=np.float64)
    neighbor_matrix = np.load(mesh_neighbor_file).astype(np.int32)

    for frame in range(start_frame, end_frame):
        print(f"Triangulating frame {frame}...")
        coords_list, vert_list, score_list = [], [], []
        for cam in cameras:
            d = np.load(os.path.join(coords_2d_dir, f"{cam}{frame:05d}.npz"))
            coords_list.append(d["coords"].astype(np.float64))
            vert_list.append(d["recovered_vert"].astype(np.int32))
            score_list.append(d["recovered_score"].astype(np.float32))
        verts_3d, recovered = _triangulate_frame(
            camera_params, coords_list, vert_list, score_list, neighbor_matrix,
            thres2=thres2, thres3=thres3, n_threads=n_threads,
            smooth_scale=smooth_scale, min_scale=min_scale, max_scale=max_scale,
            smooth_thres=smooth_thres,
        )
        np.savez(os.path.join(coords_3d_dir, f"{frame:05d}.npz"), V=verts_3d, recovered=recovered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClothCap stage 5: multi-view triangulation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sequence", default=None, metavar="NAME")
    parser.add_argument("--garment", default=None, metavar="NAME")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.sequence is not None:
        sequences = cfg.get("sequences", {})
        if args.sequence not in sequences:
            raise SystemExit(f"Unknown sequence '{args.sequence}'. Available: {list(sequences)}")
        cfg["pipeline"].update(sequences[args.sequence])

    pipeline_cfg = cfg["pipeline"]
    tri_cfg = cfg.get("triangulation", {})
    output_root = pipeline_cfg["output_root"]

    garment_names = [args.garment] if args.garment else pipeline_cfg["garments"]
    for name in garment_names:
        if name not in cfg["garments"]:
            raise SystemExit(f"Unknown garment '{name}'. Available: {list(cfg['garments'])}")
        garment_cfg = cfg["garments"][name]
        print(f"Triangulating garment: {name}")
        run_triangulation(
            camera_params_file=pipeline_cfg.get(
                "camera_params_file",
                tri_cfg.get("camera_params_file", "data/camera_params_1.json"),
            ),
            mesh_neighbor_file=garment_cfg["mesh_neighbor_file"],
            coords_2d_dir=f"{output_root}/coords_2d/{name}",
            coords_3d_dir=f"{output_root}/coords_3d/{name}",
            start_frame=pipeline_cfg["start_frame"],
            end_frame=pipeline_cfg["end_frame"],
            cameras=pipeline_cfg["cameras"],
            **{k: tri_cfg[k] for k in ("thres2", "thres3") if k in tri_cfg},
        )

    print("Done.")
