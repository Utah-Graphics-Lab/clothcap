import ctypes
import os
import sys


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

import argparse
import time

import numpy as np
import yaml


def _has_display():
    # Windows and macOS always have a window-capable display; the EGL backend is
    # a headless-Linux-only build and isn't shipped in their polyscope wheels.
    if os.name == "nt" or sys.platform == "darwin":
        return True
    # On Linux, fall back to the windowed GLFW backend only if an X11/Wayland
    # display is present; otherwise use headless EGL for offscreen screenshots.
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _load_faces(mesh_npz_path: str) -> np.ndarray:
    return np.load(mesh_npz_path)["F"].astype(np.int32)


def _garment_color(index, total):
    if total <= 1:
        return (0.75, 0.75, 0.75)
    palette = [
        (0.18, 0.42, 0.95),
        (0.95, 0.55, 0.18),
        (0.15, 0.65, 0.38),
        (0.75, 0.35, 0.85),
        (0.90, 0.30, 0.35),
        (0.25, 0.70, 0.85),
    ]
    return palette[index % len(palette)]


def _load_mesh_faces(path: str) -> np.ndarray:
    if path.endswith(".npz"):
        return np.load(path)["F"].astype(np.int32)
    if path.endswith(".obj"):
        import igl

        _, F = igl.read_triangle_mesh(path)
        return F.astype(np.int32)
    raise ValueError(f"Unsupported mesh format: {path}")


def _normalize_suffix(suffix: str | None) -> str:
    if not suffix:
        raise SystemExit("--suffix is required when --source inpainted")
    return suffix if suffix.startswith("_") else f"_{suffix}"


def _level_from_suffix(suffix: str) -> str:
    parts = suffix.strip("_").split("_")
    if len(parts) < 2 or not parts[0]:
        raise SystemExit(f"Bad inpaint suffix '{suffix}'. Expected forms like _1_5 or _3_3.")
    return parts[0]


def _load_recovered_faces(cfg, garment_names):
    return {name: _load_faces(cfg["garments"][name]["mesh_npz_path"]) for name in garment_names}


def _load_inpainted_faces(cfg, sequence, garment_names, suffix):
    if not sequence:
        raise SystemExit("--sequence is required when --source inpainted")
    level = _level_from_suffix(suffix)
    seq_recover = cfg.get("recover_3d", {}).get(sequence, {})
    faces = {}
    for name in garment_names:
        garment_cfg = seq_recover.get(name)
        if not garment_cfg:
            raise SystemExit(f"No recover_3d config for garment '{name}' in sequence '{sequence}'.")
        level_cfg = garment_cfg.get("levels", {}).get(level)
        if not level_cfg:
            raise SystemExit(f"No level '{level}' recover_3d config for garment '{name}'.")
        faces[name] = _load_mesh_faces(level_cfg["rest_shape_file"])
    return faces


def _frame_path(output_root, garment_name, fr, source, suffix):
    if source == "recovered":
        return os.path.join(output_root, "coords_3d", garment_name, f"{fr:05d}.npz")
    return os.path.join(output_root, "dense", garment_name, f"{fr:05d}{suffix}.npy")


def _frame_range_label(frames):
    if not frames:
        return "none"
    if len(frames) == 1:
        return f"{frames[0]} (1)"

    contiguous = all(next_fr == fr + 1 for fr, next_fr in zip(frames, frames[1:]))
    label = f"{frames[0]}..{frames[-1]} ({len(frames)})"
    if not contiguous:
        label += ", with gaps"
    return label


def _missing_frame_paths(output_root, garment_names, fr, source, suffix):
    missing = []
    for name in garment_names:
        path = _frame_path(output_root, name, fr, source, suffix)
        if not os.path.exists(path):
            missing.append(path)
    return missing


def _resolve_available_frames(output_root, garment_names, requested_frames, source, suffix):
    if not requested_frames:
        raise SystemExit("No frames requested.")

    complete_frames = []
    missing_by_frame = {}
    for fr in requested_frames:
        missing = _missing_frame_paths(output_root, garment_names, fr, source, suffix)
        if missing:
            missing_by_frame[fr] = missing
        else:
            complete_frames.append(fr)

    source_label = "recovered" if source == "recovered" else f"inpainted {suffix}"
    print(f"Source: {source_label}")
    print(f"Requested frames: {_frame_range_label(requested_frames)}")
    print(f"Available complete frames: {_frame_range_label(complete_frames)}")

    if missing_by_frame:
        print(f"Frames with missing files: {len(missing_by_frame)}")
        for fr, paths in list(missing_by_frame.items())[:10]:
            print(f"  Frame {fr}:")
            for path in paths:
                print(f"    Missing: {path}")
        if len(missing_by_frame) > 10:
            print(f"  ... {len(missing_by_frame) - 10} more frame(s) omitted")

    if not complete_frames:
        raise SystemExit("No complete frame files found.")

    if len(requested_frames) == 1 and missing_by_frame:
        raise SystemExit("Requested frame is incomplete.")

    return complete_frames


def _register_garment(
    ps,
    garment_name: str,
    V: np.ndarray,
    recovered: np.ndarray,
    F: np.ndarray,
    color,
):
    # Surface mesh — only triangles where all 3 vertices are recovered
    face_mask = recovered[F[:, 0]] & recovered[F[:, 1]] & recovered[F[:, 2]]
    F_rec = F[face_mask]
    mesh = ps.register_surface_mesh(f"{garment_name}_mesh", V, F_rec, smooth_shade=False)
    mesh.set_color(color)
    mesh.set_transparency(0.4)
    mesh.set_edge_width(1.0)
    mesh.set_edge_color((0.2, 0.2, 0.2))

    return face_mask.sum()


def _show_frame(ps, output_root, garment_names, faces, fr, source, suffix):
    ps.remove_all_structures()
    any_shown = False

    for i, name in enumerate(garment_names):
        F = faces[name]
        if source == "recovered":
            path = _frame_path(output_root, name, fr, source, suffix)
            data = np.load(path)
            V, recovered = data["V"], data["recovered"]
            source_label = "recovered"
        else:
            path = _frame_path(output_root, name, fr, source, suffix)
            V = np.load(path)
            recovered = np.ones(len(V), dtype=bool)
            source_label = f"inpainted {suffix}"

        color = _garment_color(i, len(garment_names))
        n_faces_rec = _register_garment(ps, name, V, recovered, F, color)
        any_shown = True
        print(
            f"{name} {source_label} frame {fr}: "
            f"{recovered.sum()}/{len(recovered)} verts recovered, "
            f"{n_faces_rec}/{len(F)} faces recovered"
        )

    return any_shown


def _show_interactive(ps, output_root, garment_names, faces, frames, source, suffix, fps=12.0):
    import polyscope.imgui as psim

    state = {
        "index": 0,
        "paused": True,
        "last_update": 0.0,
        "shown_index": None,
    }
    frame_interval = 1.0 / fps if fps > 0 else 0.0

    def set_index(index):
        if not frames:
            return
        index = max(0, min(index, len(frames) - 1))
        if state["shown_index"] == index:
            state["index"] = index
            return
        state["index"] = index
        state["shown_index"] = index
        _show_frame(ps, output_root, garment_names, faces, frames[index], source, suffix)

    set_index(0)

    def callback():
        if not frames:
            return

        if psim.IsKeyPressed(psim.ImGuiKey_Escape, False):
            ps.unshow()
            ps.shutdown(allow_mid_frame_shutdown=True)
            return

        if psim.IsKeyPressed(psim.ImGuiKey_R, False):
            state["paused"] = True
            state["last_update"] = 0.0
            set_index(0)
            return

        psim.TextUnformatted(
            f"Frame {frames[state['index']]} ({state['index'] + 1}/{len(frames)})"
        )
        changed, slider_index = psim.SliderInt("Frame", state["index"], 0, len(frames) - 1)
        if changed:
            state["paused"] = True
            state["last_update"] = 0.0
            set_index(slider_index)

        if psim.IsKeyPressed(psim.ImGuiKey_Space, False):
            state["paused"] = not state["paused"]
            state["last_update"] = 0.0

        if state["paused"]:
            if psim.IsKeyPressed(psim.ImGuiKey_LeftArrow, False):
                set_index(state["index"] - 1)
            elif psim.IsKeyPressed(psim.ImGuiKey_RightArrow, False):
                set_index(state["index"] + 1)
            return

        now = time.monotonic()
        if state["last_update"] and now - state["last_update"] < frame_interval:
            return
        state["last_update"] = now

        if state["index"] >= len(frames) - 1:
            state["paused"] = True
            return

        set_index(state["index"] + 1)

    ps.set_user_callback(callback)
    ps.show()


def visualize(
    cfg,
    sequence=None,
    garment_name=None,
    frame=None,
    output_dir=None,
    source="recovered",
    suffix=None,
):
    pipeline_cfg = dict(cfg["pipeline"])
    if sequence:
        pipeline_cfg.update(cfg["sequences"][sequence])

    output_root = pipeline_cfg["output_root"]
    garment_names = [garment_name] if garment_name else pipeline_cfg["garments"]
    frames = list(
        [frame]
        if frame is not None
        else range(pipeline_cfg["start_frame"], pipeline_cfg["end_frame"])
    )
    interactive = _has_display()

    suffix = _normalize_suffix(suffix) if source == "inpainted" else None
    if source == "recovered":
        faces = _load_recovered_faces(cfg, garment_names)
    elif source == "inpainted":
        faces = _load_inpainted_faces(cfg, sequence, garment_names, suffix)
    else:
        raise SystemExit(f"Unknown source '{source}'")
    frames = _resolve_available_frames(output_root, garment_names, frames, source, suffix)

    import polyscope as ps

    ps.init(backend="openGL3_glfw" if interactive else "openGL3_egl")
    ps.set_program_name("ClothCap 3D")
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("none")

    if interactive:
        _show_interactive(ps, output_root, garment_names, faces, frames, source, suffix)
    else:
        for fr in frames:
            if not _show_frame(ps, output_root, garment_names, faces, fr, source, suffix):
                continue
            default_dir = "vis_3d" if source == "recovered" else f"vis_3d_inpainted{suffix}"
            out_dir = output_dir or os.path.join(output_root, default_dir)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{fr:05d}.png")
            ps.screenshot(out_path, transparent_bg=False)
            print(f"Saved {out_path}")

    ps.remove_all_structures()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClothCap: visualize 3D triangulation results")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--sequence", default=None, metavar="NAME",
                        help="Sequence name from the config's sequences block")
    parser.add_argument("--garment", default=None, metavar="NAME",
                        help="Garment to visualize (default: all garments in the sequence)")
    parser.add_argument("--frame", type=int, default=None, metavar="N",
                        help="Single frame to visualize (default: full frame range)")
    parser.add_argument("--source", choices=("recovered", "inpainted"), default="recovered",
                        help="Data source: raw 3D recovered coords or inpainted dense outputs")
    parser.add_argument("--suffix", default=None, metavar="SUFFIX",
                        help="Inpainted output suffix, e.g. _1_5, _3_3, or _6_1")
    parser.add_argument("--output-dir", default=None, metavar="DIR",
                        help="Override screenshot output directory")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.sequence is not None and args.sequence not in cfg.get("sequences", {}):
        raise SystemExit(
            f"Unknown sequence '{args.sequence}'. Available: {list(cfg.get('sequences', {}))}"
        )

    visualize(
        cfg,
        sequence=args.sequence,
        garment_name=args.garment,
        frame=args.frame,
        output_dir=args.output_dir,
        source=args.source,
        suffix=args.suffix,
    )
