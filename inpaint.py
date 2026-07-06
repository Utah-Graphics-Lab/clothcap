"""Physics-based 3D cloth inpainting for CaptuRe/ClothCap outputs.

The script runs one multigrid level at a time. Each level has one non-smooth
pass followed by optional temporal smooth passes. The CLI path runs all selected
garments for a sequence together so collisions and contacts are solved in one
Newton scene, while outputs are still saved per garment.
"""

import argparse
import os
import sys
from collections import deque
from dataclasses import dataclass

import h5py
import igl
import newton
import newton.examples
import numpy as np
import tqdm
import warp as wp
import yaml
from newton._src.geometry import ParticleFlags
from newton._src.solvers.vbd import particle_vbd_kernels as particle_vbd
from newton._src.solvers.vbd.particle_vbd_kernels import (
    ParticleForceElementAdjacencyInfo,
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    VBD_DEBUG_PRINTING_OPTIONS,
    accumulate_particle_body_contact_force_and_hessian,
    accumulate_self_contact_force_and_hessian,
    accumulate_spring_force_and_hessian,
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_volumetric_neo_hookean_force_and_hessian,
    get_vertex_adjacent_edge_id_order,
    get_vertex_adjacent_face_id_order,
    get_vertex_adjacent_tet_id_order,
    get_vertex_num_adjacent_edges,
    get_vertex_num_adjacent_faces,
    get_vertex_num_adjacent_tets,
)
from newton.solvers import SolverVBD


# ── Warp kernels ──────────────────────────────────────────────────────────────

@wp.kernel
def update_rest_angle(
    V_target: wp.array(dtype=wp.vec3),
    recovered: wp.array(dtype=wp.int32),
    edge_indices: wp.array2d(dtype=wp.int32),
    angle: wp.array(dtype=wp.float32),
):
    i_e = wp.tid()
    i = edge_indices[i_e, 0]
    j = edge_indices[i_e, 1]
    k = edge_indices[i_e, 2]
    l = edge_indices[i_e, 3]
    if i == -1 or j == -1:
        return
    # In the non-smooth pass, fully observed edge stencils take their rest angle
    # from current triangulated targets. Any mixed/unobserved stencil stays flat.
    if recovered[i] and recovered[j] and recovered[k] and recovered[l]:
        x1 = V_target[i]
        x2 = V_target[j]
        x3 = V_target[k]
        x4 = V_target[l]
        n1 = wp.normalize(wp.cross(x3 - x1, x4 - x1))
        n2 = wp.normalize(wp.cross(x4 - x2, x3 - x2))
        e = wp.normalize(x4 - x3)
        cos_theta = wp.clamp(wp.dot(n1, n2), -1.0, 1.0)
        sin_theta = wp.dot(wp.cross(n1, n2), e)
        angle[i_e] = wp.atan2(sin_theta, cos_theta)
    else:
        angle[i_e] = 0.0


@wp.kernel
def update_rest_angle_smooth(
    V_target: wp.array(dtype=wp.vec3),
    V_prev: wp.array(dtype=wp.vec3),
    V_next: wp.array(dtype=wp.vec3),
    recovered: wp.array(dtype=wp.int32),
    edge_indices: wp.array2d(dtype=wp.int32),
    angle: wp.array(dtype=wp.float32),
):
    i_e = wp.tid()
    i = edge_indices[i_e, 0]
    j = edge_indices[i_e, 1]
    k = edge_indices[i_e, 2]
    l = edge_indices[i_e, 3]
    if i == -1 or j == -1:
        return
    # Smooth passes keep observed geometry tied to the current target and use
    # neighboring-frame geometry only where observations are missing.
    if recovered[i] and recovered[j] and recovered[k] and recovered[l]:
        x1 = V_target[i]
        x2 = V_target[j]
        x3 = V_target[k]
        x4 = V_target[l]
        n1 = wp.normalize(wp.cross(x3 - x1, x4 - x1))
        n2 = wp.normalize(wp.cross(x4 - x2, x3 - x2))
        e = wp.normalize(x4 - x3)
        cos_theta = wp.clamp(wp.dot(n1, n2), -1.0, 1.0)
        sin_theta = wp.dot(wp.cross(n1, n2), e)
        angle[i_e] = wp.atan2(sin_theta, cos_theta)
    else:
        x1_prev = V_prev[i]; x2_prev = V_prev[j]; x3_prev = V_prev[k]; x4_prev = V_prev[l]
        x1_next = V_next[i]; x2_next = V_next[j]; x3_next = V_next[k]; x4_next = V_next[l]
        n1_prev = wp.normalize(wp.cross(x3_prev - x1_prev, x4_prev - x1_prev))
        n2_prev = wp.normalize(wp.cross(x4_prev - x2_prev, x3_prev - x2_prev))
        e_prev = wp.normalize(x4_prev - x3_prev)
        angle_prev = wp.atan2(wp.dot(wp.cross(n1_prev, n2_prev), e_prev),
                              wp.clamp(wp.dot(n1_prev, n2_prev), -1.0, 1.0))
        n1_next = wp.normalize(wp.cross(x3_next - x1_next, x4_next - x1_next))
        n2_next = wp.normalize(wp.cross(x4_next - x2_next, x3_next - x2_next))
        e_next = wp.normalize(x4_next - x3_next)
        angle_next = wp.atan2(wp.dot(wp.cross(n1_next, n2_next), e_next),
                              wp.clamp(wp.dot(n1_next, n2_next), -1.0, 1.0))
        angle[i_e] = 0.5 * (angle_prev + angle_next)


@wp.kernel
def update_tri_pose(
    V_target: wp.array(dtype=wp.vec3),
    recovered: wp.array(dtype=wp.int32),
    tri_indices: wp.array2d(dtype=wp.int32),
    old_tri_poses: wp.array(dtype=wp.mat22),
    tri_poses: wp.array(dtype=wp.mat22),
):
    i_t = wp.tid()
    i = tri_indices[i_t, 0]; j = tri_indices[i_t, 1]; k = tri_indices[i_t, 2]
    # For mixed/unobserved triangles, fall back to the mesh rest pose captured
    # when the Newton model was built from the configured rest_shape_file.
    if recovered[i] and recovered[j] and recovered[k]:
        p = V_target[i]; q = V_target[j]; r = V_target[k]
        qp = q - p; rp = r - p
        n = wp.normalize(wp.cross(qp, rp))
        e1 = wp.normalize(qp)
        e2 = wp.normalize(wp.cross(n, e1))
        R = wp.matrix_from_rows(e1, e2)
        M = wp.matrix_from_rows(qp, rp)
        tri_poses[i_t] = wp.inverse(R @ wp.transpose(M))
    else:
        tri_poses[i_t] = old_tri_poses[i_t]


@wp.kernel
def update_tri_pose_smooth(
    V_target: wp.array(dtype=wp.vec3),
    V_prev: wp.array(dtype=wp.vec3),
    V_next: wp.array(dtype=wp.vec3),
    recovered: wp.array(dtype=wp.int32),
    tri_indices: wp.array2d(dtype=wp.int32),
    tri_poses: wp.array(dtype=wp.mat22),
):
    i_t = wp.tid()
    i = tri_indices[i_t, 0]; j = tri_indices[i_t, 1]; k = tri_indices[i_t, 2]
    # In smooth mode, observed triangles use current data; the rest pose for
    # mixed/unobserved triangles is interpolated from temporal neighbors.
    if recovered[i] and recovered[j] and recovered[k]:
        p = V_target[i]; q = V_target[j]; r = V_target[k]
        qp = q - p; rp = r - p
        n = wp.normalize(wp.cross(qp, rp))
        e1 = wp.normalize(qp)
        e2 = wp.normalize(wp.cross(n, e1))
        R = wp.matrix_from_rows(e1, e2)
        M = wp.matrix_from_rows(qp, rp)
        tri_poses[i_t] = wp.inverse(R @ wp.transpose(M))
    else:
        p_prev = V_prev[i]; q_prev = V_prev[j]; r_prev = V_prev[k]
        p_next = V_next[i]; q_next = V_next[j]; r_next = V_next[k]
        qp_prev = q_prev - p_prev; rp_prev = r_prev - p_prev
        qp_next = q_next - p_next; rp_next = r_next - p_next
        n_prev = wp.normalize(wp.cross(qp_prev, rp_prev))
        e1_prev = wp.normalize(qp_prev)
        e2_prev = wp.normalize(wp.cross(n_prev, e1_prev))
        D_prev = wp.matrix_from_rows(e1_prev, e2_prev) @ wp.transpose(wp.matrix_from_rows(qp_prev, rp_prev))
        n_next = wp.normalize(wp.cross(qp_next, rp_next))
        e1_next = wp.normalize(qp_next)
        e2_next = wp.normalize(wp.cross(n_next, e1_next))
        D_next = wp.matrix_from_rows(e1_next, e2_next) @ wp.transpose(wp.matrix_from_rows(qp_next, rp_next))
        tri_poses[i_t] = wp.inverse(0.5 * (D_prev + D_next))


# ── ClothCap-specific VBD solver ──────────────────────────────────────────────

@wp.kernel
def _capture_forward_step(
    dt: float,
    gravity: wp.array(dtype=wp.vec3),
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    external_force: wp.array(dtype=wp.vec3),
    particle_flags: wp.array(dtype=wp.int32),
    is_recovered: wp.array(dtype=wp.int32),
    target_pos: wp.array(dtype=wp.vec3),
    inertia_out: wp.array(dtype=wp.vec3),
    displacements_out: wp.array(dtype=wp.vec3),
):
    particle = wp.tid()

    pos_prev[particle] = pos[particle]
    if not particle_flags[particle] & ParticleFlags.ACTIVE or inv_mass[particle] == 0.0:
        inertia_out[particle] = pos_prev[particle]
        if displacements_out:
            displacements_out[particle] = wp.vec3(0.0)
        return

    vel_new = vel[particle] + (gravity[0] + external_force[particle] * inv_mass[particle]) * dt
    if is_recovered[particle]:
        inertia = target_pos[particle]
    else:
        inertia = pos[particle] + vel_new * dt

    inertia_out[particle] = inertia
    if displacements_out:
        if is_recovered[particle]:
            displacements_out[particle] = wp.vec3(0.0)
        else:
            displacements_out[particle] = vel_new * dt


@wp.kernel
def _capture_solve_elasticity_tile(
    dt: float,
    particle_ids_in_color: wp.array(dtype=wp.int32),
    pos_prev: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=wp.vec3),
    particle_flags: wp.array(dtype=wp.int32),
    tri_indices: wp.array(dtype=wp.int32, ndim=2),
    tri_poses: wp.array(dtype=wp.mat22),
    tri_materials: wp.array(dtype=float, ndim=2),
    tri_areas: wp.array(dtype=float),
    edge_indices: wp.array(dtype=wp.int32, ndim=2),
    edge_rest_angles: wp.array(dtype=float),
    edge_rest_length: wp.array(dtype=float),
    edge_bending_properties: wp.array(dtype=float, ndim=2),
    tet_indices: wp.array(dtype=wp.int32, ndim=2),
    tet_poses: wp.array(dtype=wp.mat33),
    tet_materials: wp.array(dtype=float, ndim=2),
    adjacency: ParticleForceElementAdjacencyInfo,
    particle_forces: wp.array(dtype=wp.vec3),
    particle_hessians: wp.array(dtype=wp.mat33),
    inertia_scale: wp.array(dtype=float),
    particle_displacements: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    block_idx = tid // TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
    thread_idx = tid % TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
    particle_index = particle_ids_in_color[block_idx]

    if not particle_flags[particle_index] & ParticleFlags.ACTIVE or mass[particle_index] == 0.0:
        if thread_idx == 0:
            particle_displacements[particle_index] = wp.vec3(0.0)
        return

    dt_sqr_reciprocal = 1.0 / (dt * dt)

    num_adj_faces = get_vertex_num_adjacent_faces(adjacency, particle_index)
    f = wp.vec3(0.0)
    h = wp.mat33(0.0)
    batch_counter = wp.int32(0)

    if tri_indices:
        while batch_counter + thread_idx < num_adj_faces:
            adj_tri_counter = thread_idx + batch_counter
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            tri_index, vertex_order = get_vertex_adjacent_face_id_order(adjacency, particle_index, adj_tri_counter)

            if wp.static("connectivity" in VBD_DEBUG_PRINTING_OPTIONS):
                wp.printf(
                    "particle: %d | num_adj_faces: %d | ",
                    particle_index,
                    get_vertex_num_adjacent_faces(adjacency, particle_index),
                )
                wp.printf("i_face: %d | face id: %d | v_order: %d | ", adj_tri_counter, tri_index, vertex_order)
                wp.printf(
                    "face: %d %d %d\n",
                    tri_indices[tri_index, 0],
                    tri_indices[tri_index, 1],
                    tri_indices[tri_index, 2],
                )

            if tri_materials[tri_index, 0] > 0.0 or tri_materials[tri_index, 1] > 0.0:
                f_tri, h_tri = evaluate_neo_hookean_membrane_force_hessian(
                    tri_index,
                    vertex_order,
                    pos,
                    pos_prev,
                    tri_indices,
                    tri_poses[tri_index],
                    tri_areas[tri_index],
                    tri_materials[tri_index, 0],
                    tri_materials[tri_index, 1],
                    tri_materials[tri_index, 2],
                    dt,
                )
                f += f_tri
                h += h_tri

    if edge_indices:
        batch_counter = wp.int32(0)
        num_adj_edges = get_vertex_num_adjacent_edges(adjacency, particle_index)
        while batch_counter + thread_idx < num_adj_edges:
            adj_edge_counter = batch_counter + thread_idx
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            nei_edge_index, vertex_order_on_edge = get_vertex_adjacent_edge_id_order(
                adjacency, particle_index, adj_edge_counter
            )
            if edge_bending_properties[nei_edge_index, 0] > 0.0:
                f_edge, h_edge = evaluate_dihedral_angle_based_bending_force_hessian(
                    nei_edge_index,
                    vertex_order_on_edge,
                    pos,
                    pos_prev,
                    edge_indices,
                    edge_rest_angles,
                    edge_rest_length,
                    edge_bending_properties[nei_edge_index, 0],
                    edge_bending_properties[nei_edge_index, 1],
                    dt,
                )
                f += f_edge
                h += h_edge

    if tet_indices:
        batch_counter = wp.int32(0)
        num_adj_tets = get_vertex_num_adjacent_tets(adjacency, particle_index)
        while batch_counter + thread_idx < num_adj_tets:
            adj_tet_counter = batch_counter + thread_idx
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            nei_tet_index, vertex_order_on_tet = get_vertex_adjacent_tet_id_order(
                adjacency, particle_index, adj_tet_counter
            )
            if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                f_tet, h_tet = evaluate_volumetric_neo_hookean_force_and_hessian(
                    nei_tet_index,
                    vertex_order_on_tet,
                    pos_prev,
                    pos,
                    tet_indices,
                    tet_poses[nei_tet_index],
                    tet_materials[nei_tet_index, 0],
                    tet_materials[nei_tet_index, 1],
                    tet_materials[nei_tet_index, 2],
                    dt,
                )
                f += f_tet
                h += h_tet

    f_tile = wp.tile(f, preserve_type=True)
    h_tile = wp.tile(h, preserve_type=True)
    f_total = wp.tile_reduce(wp.add, f_tile)[0]
    h_total = wp.tile_reduce(wp.add, h_tile)[0]

    if thread_idx == 0:
        h_total = (
            h_total
            + mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)
            + particle_hessians[particle_index]
        )
        if abs(wp.determinant(h_total)) > 1e-8:
            h_inv = wp.inverse(h_total)
            f_inertia = (
                mass[particle_index]
                * (inertia[particle_index] - pos[particle_index])
                * inertia_scale[particle_index]
                * dt_sqr_reciprocal
            )
            f_total = f_total + f_inertia + particle_forces[particle_index]
            particle_displacements[particle_index] = particle_displacements[particle_index] + h_inv * f_total


class CaptuReSolverVBD(SolverVBD):
    """VBD variant that keeps CaptuRe target constraints out of Newton core.

    The upstream VBD solver predicts inertia from velocity. CaptuRe inpainting
    needs recovered vertices to use the observed target as inertia, while
    unrecovered vertices can opt out of the inertia term through inertia_scale.
    Those hooks are intentionally contained in this subclass and the two kernels
    above instead of patching newton._src.solvers.vbd.solver_vbd directly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_pos = wp.clone(self.model.particle_q)
        self.is_recovered = wp.zeros(self.model.particle_count, dtype=wp.int32, device=self.device)
        self.inertia_scale = wp.ones(self.model.particle_count, dtype=wp.float32, device=self.device)

    def set_inpaint_constraints(self, target_pos, recovered, inertia_scale):
        """Upload per-frame target/mask/inertia data used by the overridden solve."""
        self.target_pos = wp.array(np.asarray(target_pos, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.is_recovered = wp.array(np.asarray(recovered, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.inertia_scale = wp.array(np.asarray(inertia_scale, dtype=np.float32), dtype=wp.float32, device=self.device)

    def _initialize_particles(self, state_in, state_out, dt):
        """Initialize particles with CaptuRe targets as recovered-vertex inertia."""
        model = self.model
        if model.particle_count == 0:
            return

        if self.particle_enable_self_contact:
            self._collision_detection_penetration_free(state_in)
        else:
            self.pos_prev_collision_detection.assign(state_in.particle_q)
            self.particle_displacements.zero_()

        wp.launch(
            kernel=_capture_forward_step,
            inputs=[
                dt,
                model.gravity,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                model.particle_inv_mass,
                state_in.particle_f,
                model.particle_flags,
                self.is_recovered,
                self.target_pos,
            ],
            outputs=[
                self.inertia,
                self.particle_displacements,
            ],
            dim=model.particle_count,
            device=self.device,
        )

        self._penetration_free_truncation(state_in.particle_q)

    def _solve_particle_iteration(self, state_in, state_out, contacts, dt, iter_num):
        """Solve one mainline VBD particle iteration with ClothCap inertia scaling."""
        model = self.model
        if model.particle_count == 0:
            return

        if self.integrate_with_external_rigid_solver:
            body_q_for_particles = state_out.body_q
            body_q_prev_for_particles = state_in.body_q
            body_qd_for_particles = state_out.body_qd
        else:
            body_q_for_particles = state_in.body_q
            body_q_prev_for_particles = self.body_q_prev if model.body_count > 0 else None
            body_qd_for_particles = state_in.body_qd

        if self.particle_enable_self_contact:
            if (self.particle_collision_detection_interval == 0 and iter_num == 0) or (
                self.particle_collision_detection_interval >= 1
                and iter_num % self.particle_collision_detection_interval == 0
            ):
                self._collision_detection_penetration_free(state_in)

        self.particle_forces.zero_()
        self.particle_hessians.zero_()

        for color in range(len(model.particle_color_groups)):
            if contacts is not None:
                wp.launch(
                    kernel=accumulate_particle_body_contact_force_and_hessian,
                    dim=contacts.soft_contact_max,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        model.particle_colors,
                        self.friction_epsilon,
                        model.particle_radius,
                        contacts.soft_contact_particle,
                        contacts.soft_contact_count,
                        contacts.soft_contact_max,
                        self.body_particle_contact_penalty_k,
                        self.body_particle_contact_material_ke,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        model.shape_material_mu,
                        model.shape_body,
                        body_q_for_particles,
                        body_q_prev_for_particles,
                        body_qd_for_particles,
                        model.body_com,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                    ],
                    outputs=[
                        self.particle_forces,
                        self.particle_hessians,
                    ],
                    device=self.device,
                )

            if model.spring_count:
                wp.launch(
                    kernel=accumulate_spring_force_and_hessian,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        model.particle_colors,
                        model.spring_count,
                        model.spring_indices,
                        model.spring_rest_length,
                        model.spring_stiffness,
                        model.spring_damping,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    dim=model.spring_count,
                    device=self.device,
                )

            if self.particle_enable_self_contact:
                wp.launch(
                    kernel=accumulate_self_contact_force_and_hessian,
                    dim=self.particle_self_contact_evaluation_kernel_launch_size,
                    inputs=[
                        dt,
                        color,
                        self.particle_q_prev,
                        state_in.particle_q,
                        model.particle_colors,
                        model.tri_indices,
                        model.edge_indices,
                        self.trimesh_collision_info,
                        self.particle_self_contact_radius,
                        model.soft_contact_ke,
                        model.soft_contact_kd,
                        model.soft_contact_mu,
                        self.friction_epsilon,
                        self.trimesh_collision_detector.edge_edge_parallel_epsilon,
                    ],
                    outputs=[self.particle_forces, self.particle_hessians],
                    device=self.device,
                    max_blocks=model.device.sm_count,
                )

            if not self.use_particle_tile_solve:
                raise RuntimeError("CaptuReSolverVBD requires CUDA tile solve on current Newton main.")

            wp.launch(
                kernel=_capture_solve_elasticity_tile,
                dim=model.particle_color_groups[color].size * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                block_dim=TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                inputs=[
                    dt,
                    model.particle_color_groups[color],
                    self.particle_q_prev,
                    state_in.particle_q,
                    model.particle_mass,
                    self.inertia,
                    model.particle_flags,
                    model.tri_indices,
                    model.tri_poses,
                    model.tri_materials,
                    model.tri_areas,
                    model.edge_indices,
                    model.edge_rest_angle,
                    model.edge_rest_length,
                    model.edge_bending_properties,
                    model.tet_indices,
                    model.tet_poses,
                    model.tet_materials,
                    self.particle_adjacency,
                    self.particle_forces,
                    self.particle_hessians,
                    self.inertia_scale,
                ],
                outputs=[
                    self.particle_displacements,
                ],
                device=self.device,
            )

            self._penetration_free_truncation(state_in.particle_q)

        wp.copy(state_out.particle_q, state_in.particle_q)

    def simulate_one_step_no_self_contact(self, state_in, state_out, control, contacts, dt):
        self._initialize_particles(state_in, state_out, dt)
        for iter_num in range(self.iterations):
            self._solve_particle_iteration(state_in, state_out, contacts, dt, iter_num)
        self._finalize_particles(state_out, dt)
        return

        model = self.model

        wp.launch(
            kernel=_capture_forward_step,
            inputs=[
                dt,
                model.gravity,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                self.model.particle_inv_mass,
                state_in.particle_f,
                self.model.particle_flags,
                self.is_recovered,
                self.target_pos,
            ],
            outputs=[
                self.inertia,
                state_in.particle_q,
            ],
            dim=self.model.particle_count,
            device=self.device,
        )

        for _iter in range(self.iterations):
            self.particle_forces.zero_()
            self.particle_hessians.zero_()

            for color in range(len(self.model.particle_color_groups)):
                if contacts is not None:
                    wp.launch(
                        kernel=vbd.accumulate_particle_body_contact_force_and_hessian,
                        dim=self.collision_evaluation_kernel_launch_size,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_colors,
                            self.model.soft_contact_ke,
                            self.model.soft_contact_kd,
                            self.model.soft_contact_mu,
                            self.friction_epsilon,
                            self.model.particle_radius,
                            contacts.soft_contact_particle,
                            contacts.soft_contact_count,
                            contacts.soft_contact_max,
                            self.model.shape_material_mu,
                            self.model.shape_body,
                            state_out.body_q if self.integrate_with_external_rigid_solver else state_in.body_q,
                            state_in.body_q if self.integrate_with_external_rigid_solver else None,
                            self.model.body_qd,
                            self.model.body_com,
                            contacts.soft_contact_shape,
                            contacts.soft_contact_body_pos,
                            contacts.soft_contact_body_vel,
                            contacts.soft_contact_normal,
                        ],
                        outputs=[self.particle_forces, self.particle_hessians],
                        device=self.device,
                    )

                if model.spring_count:
                    wp.launch(
                        kernel=vbd.accumulate_spring_force_and_hessian,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_color_groups[color],
                            self.adjacency,
                            self.model.spring_indices,
                            self.model.spring_rest_length,
                            self.model.spring_stiffness,
                            self.model.spring_damping,
                        ],
                        outputs=[self.particle_forces, self.particle_hessians],
                        dim=self.model.particle_color_groups[color].size,
                        device=self.device,
                    )

                if self.use_tile_solve:
                    wp.launch(
                        kernel=vbd.solve_trimesh_no_self_contact_tile,
                        inputs=[
                            dt,
                            self.model.particle_color_groups[color],
                            self.particle_q_prev,
                            state_in.particle_q,
                            state_in.particle_qd,
                            self.model.particle_mass,
                            self.inertia,
                            self.model.particle_flags,
                            self.model.tri_indices,
                            self.model.tri_poses,
                            self.model.tri_materials,
                            self.model.tri_areas,
                            self.model.edge_indices,
                            self.model.edge_rest_angle,
                            self.model.edge_rest_length,
                            self.model.edge_bending_properties,
                            self.model.tet_indices,
                            self.model.tet_poses,
                            self.model.tet_materials,
                            self.adjacency,
                            self.particle_forces,
                            self.particle_hessians,
                        ],
                        outputs=[
                            state_out.particle_q,
                        ],
                        dim=self.model.particle_color_groups[color].size * vbd.TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                        block_dim=vbd.TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                        device=self.device,
                    )
                else:
                    wp.launch(
                        kernel=vbd.solve_trimesh_no_self_contact,
                        inputs=[
                            dt,
                            self.model.particle_color_groups[color],
                            self.particle_q_prev,
                            state_in.particle_q,
                            state_in.particle_qd,
                            self.model.particle_mass,
                            self.inertia,
                            self.model.particle_flags,
                            self.model.tri_indices,
                            self.model.tri_poses,
                            self.model.tri_materials,
                            self.model.tri_areas,
                            self.model.edge_indices,
                            self.model.edge_rest_angle,
                            self.model.edge_rest_length,
                            self.model.edge_bending_properties,
                            self.model.tet_indices,
                            self.model.tet_poses,
                            self.model.tet_materials,
                            self.adjacency,
                            self.particle_forces,
                            self.particle_hessians,
                        ],
                        outputs=[
                            state_out.particle_q,
                        ],
                        dim=self.model.particle_color_groups[color].size,
                        device=self.device,
                    )

                wp.launch(
                    kernel=vbd.copy_particle_positions_back,
                    inputs=[self.model.particle_color_groups[color], state_in.particle_q],
                    outputs=[state_out.particle_q],
                    dim=self.model.particle_color_groups[color].size,
                    device=self.device,
                )

        wp.launch(
            kernel=vbd.update_velocity,
            inputs=[dt, self.particle_q_prev, state_out.particle_q],
            outputs=[state_out.particle_qd],
            dim=self.model.particle_count,
            device=self.device,
        )

    def simulate_one_step_tile(self, state_in, state_out, control, contacts, dt):
        self.simulate_one_step_no_self_contact(state_in, state_out, control, contacts, dt)
        return

        self.collision_detection_penetration_free(state_in)

        model = self.model

        wp.launch(
            kernel=_capture_forward_step,
            inputs=[
                dt,
                model.gravity,
                self.particle_q_prev,
                state_in.particle_q,
                state_in.particle_qd,
                self.model.particle_inv_mass,
                state_in.particle_f,
                self.model.particle_flags,
                self.is_recovered,
                self.target_pos,
            ],
            outputs=[
                self.inertia,
                self.particle_displacements,
            ],
            dim=self.model.particle_count,
            device=self.device,
        )

        self.penetration_free_truncation_tile(state_in.particle_q)

        for _iter in range(self.iterations):
            if (self.collision_detection_interval == 0 and _iter == 0) or (
                self.collision_detection_interval >= 1 and _iter % self.collision_detection_interval == 0
            ):
                self.collision_detection_penetration_free(state_in)

            self.particle_forces.zero_()
            self.particle_hessians.zero_()

            for color in range(len(self.model.particle_color_groups)):
                if contacts is not None:
                    wp.launch(
                        kernel=vbd.accumulate_particle_body_contact_force_and_hessian,
                        dim=self.collision_evaluation_kernel_launch_size,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_colors,
                            self.model.soft_contact_ke,
                            self.model.soft_contact_kd,
                            self.model.soft_contact_mu,
                            self.friction_epsilon,
                            self.model.particle_radius,
                            contacts.soft_contact_particle,
                            contacts.soft_contact_count,
                            contacts.soft_contact_max,
                            self.model.shape_material_mu,
                            self.model.shape_body,
                            state_out.body_q if self.integrate_with_external_rigid_solver else state_in.body_q,
                            state_in.body_q if self.integrate_with_external_rigid_solver else None,
                            self.model.body_qd,
                            self.model.body_com,
                            contacts.soft_contact_shape,
                            contacts.soft_contact_body_pos,
                            contacts.soft_contact_body_vel,
                            contacts.soft_contact_normal,
                        ],
                        outputs=[self.particle_forces, self.particle_hessians],
                        device=self.device,
                        max_blocks=self.model.device.sm_count,
                    )

                if model.spring_count:
                    wp.launch(
                        kernel=vbd.accumulate_spring_force_and_hessian,
                        inputs=[
                            dt,
                            color,
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_color_groups[color],
                            self.adjacency,
                            self.model.spring_indices,
                            self.model.spring_rest_length,
                            self.model.spring_stiffness,
                            self.model.spring_damping,
                        ],
                        outputs=[self.particle_forces, self.particle_hessians],
                        dim=self.model.particle_color_groups[color].size,
                        device=self.device,
                    )

                if self.handle_self_contact:
                    wp.launch(
                        kernel=vbd.accumulate_self_contact_force_and_hessian_tile,
                        dim=self.model.particle_color_groups[color].size * vbd.TILE_SIZE_SELF_CONTACT_SOLVE,
                        block_dim=vbd.TILE_SIZE_SELF_CONTACT_SOLVE,
                        inputs=[
                            dt,
                            self.model.particle_color_groups[color],
                            self.particle_q_prev,
                            state_in.particle_q,
                            self.model.particle_flags,
                            self.model.tri_indices,
                            self.model.edge_indices,
                            self.adjacency,
                            self.trimesh_collision_info,
                            self.self_contact_radius,
                            self.model.soft_contact_ke,
                            self.model.soft_contact_kd,
                            self.model.soft_contact_mu,
                            self.friction_epsilon,
                            self.trimesh_collision_detector.edge_edge_parallel_epsilon,
                            self.particle_forces,
                            self.particle_hessians,
                        ],
                        device=self.device,
                        max_blocks=self.model.device.sm_count,
                    )

                wp.launch(
                    kernel=_capture_solve_elasticity_tile,
                    dim=self.model.particle_color_groups[color].size * vbd.TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    block_dim=vbd.TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
                    inputs=[
                        dt,
                        self.model.particle_color_groups[color],
                        self.particle_q_prev,
                        state_in.particle_q,
                        self.model.particle_mass,
                        self.inertia,
                        self.model.particle_flags,
                        self.model.tri_indices,
                        self.model.tri_poses,
                        self.model.tri_materials,
                        self.model.tri_areas,
                        self.model.edge_indices,
                        self.model.edge_rest_angle,
                        self.model.edge_rest_length,
                        self.model.edge_bending_properties,
                        self.adjacency,
                        self.particle_forces,
                        self.particle_hessians,
                        self.inertia_scale,
                    ],
                    outputs=[
                        self.particle_displacements,
                    ],
                    device=self.device,
                )

                self.penetration_free_truncation_tile(state_in.particle_q)

        wp.copy(state_out.particle_q, state_in.particle_q)

        wp.launch(
            kernel=vbd.update_velocity,
            inputs=[dt, self.particle_q_prev, state_out.particle_q, state_out.particle_qd],
            dim=self.model.particle_count,
            device=self.device,
        )


# ── Generated output cache ────────────────────────────────────────────────────

class NpyCache:
    """Small path-keyed cache for generated outputs and interpolation maps.

    The inpaint passes repeatedly read files that were just written in an
    earlier frame/pass. This cache keeps those arrays in memory until the caller
    knows the pass no longer needs them. Interpolation `.npz` files are cached
    separately because they are read-only level metadata and can stay alive for
    the whole level run.
    """

    def __init__(self):
        self.arrays = {}
        self.interp_files = {}

    def _key(self, path):
        return os.path.normcase(os.path.abspath(path))

    def load_required(self, path, label):
        path = _require_existing_file(path, label)
        key = self._key(path)
        if key not in self.arrays:
            self.arrays[key] = np.load(path).astype(np.float32)
        return self.arrays[key]

    def load_interp(self, path, label):
        path = _require_existing_file(path, label)
        key = self._key(path)
        if key not in self.interp_files:
            with np.load(path) as data:
                self.interp_files[key] = (
                    data["bary_coords"].copy(),
                    data["F"].copy(),
                )
        return self.interp_files[key]

    def save(self, path, array):
        # Save a stable copy; grouped output passes slices of the combined mesh.
        array = np.asarray(array).copy()
        np.save(path, array)
        self.arrays[self._key(path)] = array

    def discard(self, path):
        self.arrays.pop(self._key(path), None)

    def clear(self):
        self.arrays.clear()
        self.interp_files.clear()


def _save_npy(path, array, cache=None):
    """Save an output array and update the cache when one is active."""
    if cache is None:
        np.save(path, array)
    else:
        cache.save(path, array)


# ── Simulation class ──────────────────────────────────────────────────────────

class Example:
    """Newton example wrapper for one level and one pass frame at a time.

    A single Example owns the Newton model for the active level. Each call to
    init_frame() swaps in a new initial shape, target positions, recovered mask,
    and rest-angle/triangle-pose configuration before newton.examples.run()
    advances until convergence or the configured frame limit.
    """

    def __init__(
        self,
        viewer,
        V_ref,
        F,
        level_cfg,
        output_dir,
        ps_mesh=None,
        ps=None,
        paused=False,
        pause_when_done=False,
        output_slices=None,
        output_cache=None,
    ):
        self.iterations = level_cfg["n_iterations"]
        self.viewer = viewer
        self.dt = 1.0
        self.sim_time = 0.0
        self.paused = paused
        self.should_close = False
        self.output_dir = output_dir
        self.n_verts = V_ref.shape[0]
        self.color_file = level_cfg["color_file"]
        self.mass_scale = level_cfg["mass_scale"]
        self.min_n_frames = level_cfg.get("min_n_frames", 0)
        self.ps_mesh = ps_mesh  # polyscope mesh handle (None on server)
        self.ps = ps
        self.pause_when_done = pause_when_done
        self.output_slices = output_slices
        self.output_cache = output_cache

        mesh_indices = F.flatten()
        vertices = [wp.vec3(v) for v in V_ref]
        self.faces = F

        self.scene = newton.ModelBuilder(gravity=0)
        self.scene.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.0),
            scale=1.0,
            vertices=vertices,
            indices=mesh_indices,
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=level_cfg["density"],
            tri_ke=level_cfg["tri_ke"],
            tri_ka=level_cfg["tri_ka"],
            tri_kd=1e-4,
            edge_ke=level_cfg["edge_ke"],
            edge_kd=1e-4,
        )
        for i_e in range(len(self.scene.edge_indices)):
            self.scene.edge_rest_angle[i_e] = 0.0

        colors = None
        if os.path.exists(self.color_file):
            colors = np.load(self.color_file)
            if len(colors) != len(vertices):
                print(
                    f"Color groups in {self.color_file} have {len(colors)} verts, "
                    f"but mesh has {len(vertices)}; regenerating."
                )
                colors = None

        if colors is None:
            print(f"Generating color groups, saving to {self.color_file}...")
            self.scene.color(include_bending=True, target_max_min_color_ratio=1.1)
            colors = np.zeros(len(vertices), dtype=np.int32) - 1
            for i, group in enumerate(self.scene.particle_color_groups):
                colors[group] = i
            np.save(self.color_file, colors.astype(np.int32))
        else:
            self.scene.particle_color_groups = []
            for uc in np.unique(colors):
                self.scene.particle_color_groups.append(np.where(colors == uc)[0].tolist())

        self.original_mass = self.scene.particle_mass.copy()
        self.model = self.scene.finalize()
        self.model.soft_contact_ke = 1.0e4
        self.model.soft_contact_kd = 1.0e-2
        self.model.soft_contact_mu = 0.5

        self.solver = CaptuReSolverVBD(
            self.model,
            iterations=self.iterations,
            particle_enable_self_contact=True,
            particle_self_contact_radius=level_cfg.get("particle_self_contact_radius", 0.001),
            particle_self_contact_margin=level_cfg.get("particle_self_contact_margin", 0.002),
            particle_conservative_bound_relaxation=0.3,
            particle_topological_contact_filter_threshold=1,
        )

        self.old_tri_poses = wp.clone(self.model.tri_poses)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.collide(self.state_0)

    def init_frame(self, frame, V_init, V_target, recovered, inertia_scale,
                   apply_smooth_bending, V_prev=None, V_next=None):
        """Prepare the solver for one frame of one pass.

        V_init is the simulation starting position. V_target is the positional
        constraint target. When apply_smooth_bending is true, V_prev/V_next
        provide the temporal rest shape used for missing or mixed stencils.
        """
        self.frame = frame
        self.viewer.frame_count = 0
        self.V_target = V_target
        self.recovered = recovered

        mass_scale = np.ones(self.n_verts)
        mass_scale[~recovered] = self.mass_scale
        self.scene.particle_mass = self.original_mass * mass_scale
        self.scene.particle_inv_mass = np.divide(
            1.0, self.scene.particle_mass,
            out=np.zeros_like(self.scene.particle_mass),
            where=self.scene.particle_mass != 0.0,
        )
        self.model.particle_mass = wp.array(self.scene.particle_mass, dtype=wp.float32)
        self.model.particle_inv_mass = wp.array(self.scene.particle_inv_mass, dtype=wp.float32)

        self.solver.set_inpaint_constraints(V_target, recovered, inertia_scale)
        self.state_0.particle_q = wp.array(V_init, dtype=wp.vec3)
        if self.ps_mesh is not None:
            self.ps_mesh.update_vertex_positions(V_init)

        self.last_max_diff_i = -1
        self.last_max_diff = float("inf")

        n_edges = len(self.scene.edge_indices)
        if apply_smooth_bending:
            wp.launch(update_rest_angle_smooth, dim=n_edges, inputs=[
                self.solver.target_pos, wp.array(V_prev, dtype=wp.vec3),
                wp.array(V_next, dtype=wp.vec3), self.solver.is_recovered,
                self.model.edge_indices], outputs=[self.model.edge_rest_angle])
            wp.launch(update_tri_pose_smooth, dim=len(self.scene.tri_indices), inputs=[
                self.solver.target_pos, wp.array(V_prev, dtype=wp.vec3),
                wp.array(V_next, dtype=wp.vec3), self.solver.is_recovered,
                self.model.tri_indices], outputs=[self.model.tri_poses])
        else:
            wp.launch(update_rest_angle, dim=n_edges, inputs=[
                self.solver.target_pos, self.solver.is_recovered,
                self.model.edge_indices], outputs=[self.model.edge_rest_angle])
            wp.launch(update_tri_pose, dim=len(self.scene.tri_indices), inputs=[
                self.solver.target_pos, self.solver.is_recovered,
                self.model.tri_indices, self.old_tri_poses], outputs=[self.model.tri_poses])

    def simulate(self):
        self.state_0.particle_qd.fill_(wp.vec3(0.0, 0.0, 0.0))
        self.state_1.particle_qd.fill_(wp.vec3(0.0, 0.0, 0.0))
        self.solver.rebuild_bvh(self.state_0)
        self.contacts = self.model.collide(self.state_0)
        self.state_0.clear_forces()
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.sim_time += self.dt
        result = self.state_0.particle_q.numpy()
        diff = result - self.V_target
        self.max_diff_i = np.argmax(np.linalg.norm(diff, axis=1))
        self.max_diff = np.linalg.norm(diff[self.max_diff_i])

    def step(self):
        if self.should_close:
            raise SystemExit(0)
        if self.paused:
            return
        self.simulate()
        self.viewer.frame_count += 1

        if self.ps_mesh is not None:
            self.ps_mesh.update_vertex_positions(self.state_0.particle_q.numpy())

        # Early exit only after min_n_frames, and only when the worst vertex is
        # stable and its error no longer changes meaningfully.
        finished = (self.max_diff_i == self.last_max_diff_i and
                    abs(self.last_max_diff - self.max_diff) < 1e-6)
        finished = finished and self.viewer.frame_count >= self.min_n_frames
        self.last_max_diff_i = self.max_diff_i
        self.last_max_diff = self.max_diff

        if finished or self.viewer.frame_count >= self.viewer.num_frames:
            V = self.state_0.particle_q.numpy()
            if self.output_slices is None:
                out_path = os.path.join(self.output_dir, f"{self.frame:05d}{self.suffix}.npy")
                print(f"  Frame {self.frame} done -> {out_path}")
                _save_npy(out_path, V, self.output_cache)
            else:
                # The grouped solver optimizes one concatenated mesh, but the
                # saved API remains one dense output file per garment.
                for item in self.output_slices:
                    out_path = os.path.join(item["output_dir"], f"{self.frame:05d}{self.suffix}.npy")
                    print(f"  [{item['name']}] frame {self.frame} done -> {out_path}")
                    _save_npy(out_path, V[item["slice"]], self.output_cache)
            if self.pause_when_done:
                self.paused = True
            self.viewer.frame_count = self.viewer.num_frames + 1

    def render(self):
        if self.ps is not None and not self.should_close:
            self.ps.frame_tick()
            if self.should_close:
                return
            if self.ps.window_requests_close():
                self.should_close = True
                raise SystemExit(0)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _has_display():
    if os.name == "nt" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _device_from_cuda(cuda):
    """Convert the config/CLI CUDA index to a Warp device string."""
    cuda = int(cuda)
    return "cpu" if cuda < 0 else f"cuda:{cuda}"


def _set_run_budget(example, args, level_cfg, multiplier=1):
    """Set the per-frame Newton run budget before newton.examples.run()."""
    num_frames = int(level_cfg["n_frames"]) * multiplier
    min_n_frames = int(level_cfg.get("min_n_frames", 0)) * multiplier
    args.num_frames = num_frames
    example.viewer.num_frames = num_frames
    example.min_n_frames = min_n_frames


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


def _garment_vertex_colors(n_verts, output_slices):
    colors = np.zeros((n_verts, 3), dtype=np.float32)
    for item in output_slices:
        colors[item["slice"], :] = item["color"]
    return colors


def _make_polyscope_callback(example):
    import polyscope.imgui as psim

    def request_exit():
        example.should_close = True
        example.paused = False
        if example.ps is not None:
            example.ps.unshow()
            example.ps.shutdown(allow_mid_frame_shutdown=True)

    def callback():
        if psim.IsKeyPressed(psim.ImGuiKey_Escape, False):
            request_exit()
            return
        if psim.IsKeyPressed(psim.ImGuiKey_Space, False):
            example.paused = not example.paused

    return callback


def _load_mesh(path):
    if path.endswith(".obj"):
        V, F = igl.read_triangle_mesh(path)
    elif path.endswith(".npz"):
        d = np.load(path)
        V, F = d["V"], d["F"]
    else:
        raise ValueError(f"Unsupported mesh format: {path}")
    V[:, [1, 2]] = V[:, [2, 1]]
    V[:, 1] *= -1
    return V, F


def _data_level(level):
    # Public level "1" maps to the base "coarse" mesh (no numeric suffix).
    return "" if str(level) == "1" else str(level)


def _load_mapping(garment_data_dir, garment_name, level, mesh_crop_info_path):
    data_level = _data_level(level)
    path = os.path.join(garment_data_dir, f"{garment_name}_coarse{data_level}_mapping.npy")
    mapping = np.load(path)
    if data_level == "":
        with h5py.File(mesh_crop_info_path, "r") as f:
            corners = np.sort(f["corners_indices"][:])
        return corners, mapping  # src (dense), dst (coarse)
    valid = mapping != -1
    dst = np.arange(len(mapping))[valid]
    src = mapping[valid]
    return src, dst


def _upscale_path(garment_data_dir, garment_name, from_level, to_level):
    """Return the legacy coarse-level interpolation path for two level IDs."""
    from_data_level = _data_level(from_level)
    to_data_level = _data_level(to_level)
    return os.path.join(
        garment_data_dir,
        f"{garment_name}_coarse{to_data_level}_to_coarse{from_data_level}.npz",
    )


def _upscale(V_coarse, upscale_file, cache=None, label="interpolation file"):
    """Interpolate vertices with a barycentric mapping stored in an `.npz`."""
    if cache is not None:
        bary_coords, faces = cache.load_interp(upscale_file, label)
    else:
        upscale_file = _require_existing_file(upscale_file, label)
        with np.load(upscale_file) as data:
            bary_coords = data["bary_coords"]
            faces = data["F"]
    return np.einsum("ij,ijk->ik", bary_coords, V_coarse[faces])


def _require_existing_file(path, label):
    """Validate a required path and exit with a user-facing message if absent."""
    if not path:
        print(f"Missing required {label}")
        raise SystemExit(1)
    if not os.path.exists(path):
        print(f"Missing required {label}: {path}")
        raise SystemExit(1)
    return path


def _load_required_npy(path, label, cache=None):
    """Load a required float32 `.npy`, using the generated-output cache if set."""
    if cache is not None:
        return cache.load_required(path, label)
    return np.load(_require_existing_file(path, label)).astype(np.float32)


def _previous_level_init_suffix(level_cfg, levels_cfg, label):
    """Find the previous level and its final output suffix for level init."""
    prev_level = level_cfg.get("init_from_level")
    if not prev_level:
        print(f"Missing required init_from_level for {label}")
        raise SystemExit(1)
    if prev_level not in levels_cfg:
        print(f"Missing config for init_from_level {prev_level} for {label}")
        raise SystemExit(1)
    prev_n_smooth = int(levels_cfg[prev_level].get("n_smooth", 0))
    return prev_level, _final_suffix(prev_level, prev_n_smooth)


def _load_previous_level_init(output_dir, frame, level_cfg, levels_cfg, n_verts, label, cache=None):
    """Load and interpolate the previous level's final smooth output.

    Level 3 and 6 non-smooth start frames do not use a static init file. They
    start from the previous level's final pass at the same frame, upsampled by
    one or more configured interpolation files.
    """
    prev_level, prev_suffix = _previous_level_init_suffix(level_cfg, levels_cfg, label)
    prev_path = os.path.join(output_dir, f"{frame:05d}{prev_suffix}.npy")
    interp_files = level_cfg.get("init_interp_files")
    if interp_files is None:
        interp_files = [level_cfg.get("init_interp_file")]
    if not interp_files:
        print(f"Missing required init_interp_file for {label}")
        raise SystemExit(1)

    V_init = _load_required_npy(prev_path, f"previous level {prev_level} output for {label}", cache)
    for interp_file in interp_files:
        V_init = _upscale(
            V_init,
            interp_file,
            cache,
            f"init interpolation file for {label}",
        ).astype(np.float32)

    expected_shape = (n_verts, 3)
    if V_init.shape != expected_shape:
        print(
            f"Bad interpolated init shape for {label}: "
            f"{V_init.shape}, expected {expected_shape}"
        )
        raise SystemExit(1)
    return V_init


def sanitize_recovered(V, recovered, adjacency_list, edges, lengths, last_V,
                        part_size, min_threshold=0.01):
    """Remove unreliable recovered vertices before they become hard targets.

    Filtering is based on displacement from the init shape, stretched mesh
    edges, and tiny connected components. The function edits V and recovered in
    place so downstream target construction sees the sanitized mask.
    """
    n_verts = V.shape[0]
    dists = np.where(recovered, np.linalg.norm(V - last_V, axis=1), 0.0)

    q75, q25 = np.percentile(dists[recovered], [75, 25])
    iqr = q75 - q25
    outlier_threshold = max(
        q75 + 5.0 * iqr,
        np.percentile(dists[recovered], (1 - part_size * 3 / np.sum(recovered)) * 100),
        min_threshold,
    )
    print(f"  Outlier threshold: {outlier_threshold:.4f}")

    for i in range(n_verts):
        if recovered[i] and dists[i] > outlier_threshold:
            recovered[i] = False
            V[i] = 0.0

    for e in range(len(edges)):
        v1, v2 = edges[e]
        if recovered[v1] and recovered[v2]:
            if np.linalg.norm(V[v1] - V[v2]) > 2.0 * lengths[e]:
                c1 = sum(1 for n in adjacency_list[v1] if recovered[n])
                c2 = sum(1 for n in adjacency_list[v2] if recovered[n])
                if c1 <= c2: recovered[v1] = False; V[v1] = 0.0
                if c2 <= c1: recovered[v2] = False; V[v2] = 0.0

    visited = [False] * n_verts
    for i in range(n_verts):
        if recovered[i] and not visited[i]:
            part, q = [], deque([i])
            visited[i] = True
            while q:
                v = q.popleft(); part.append(v)
                for nb in adjacency_list[v]:
                    if recovered[nb] and not visited[nb]:
                        visited[nb] = True; q.append(nb)
            if len(part) < part_size:
                for v in part: recovered[v] = False; V[v] = 0.0


# ── Per-level simulation runner ───────────────────────────────────────────────

def _final_suffix(level, n_smooth):
    """Output suffix of the last pass for a given level."""
    return f"_{level}_{n_smooth}" if n_smooth > 0 else f"_{level}_0"


def _normalize_level_cfg(level_cfg):
    cfg = dict(level_cfg)
    for key in (
        "min_threshold", "density", "tri_ke", "tri_ka", "edge_ke", "mass_scale",
        "particle_self_contact_radius", "particle_self_contact_margin",
    ):
        if key in cfg:
            cfg[key] = float(cfg[key])
    for key in ("n_iterations", "n_frames", "min_n_frames", "part_size", "n_smooth"):
        if key in cfg:
            cfg[key] = int(cfg[key])
    return cfg


def _mesh_edges(F, V_ref):
    adjacency = igl.adjacency_list(F)
    edges, lengths = [], []
    for i, neighbors in enumerate(adjacency):
        for j in neighbors:
            if i < j:
                edges.append((i, j))
                lengths.append(np.linalg.norm(V_ref[i] - V_ref[j]))
    return adjacency, np.array(edges), np.array(lengths)


def _prepare_garment(config, pipeline_cfg, level):
    """Normalize config and load all static data for one garment/level."""
    name = config["garment"]
    levels_cfg = {
        key: _normalize_level_cfg(value)
        for key, value in config["levels"].items()
    }
    level_cfg = levels_cfg[level]
    output_root = pipeline_cfg["output_root"]
    output_dir = os.path.join(output_root, "dense", name)
    os.makedirs(output_dir, exist_ok=True)

    V_ref, F = _load_mesh(level_cfg["rest_shape_file"])
    src, dst = _load_mapping(
        config["garment_data_dir"],
        name,
        level,
        config["mesh_crop_info_path"],
    )
    adjacency, edges, lengths = _mesh_edges(F, V_ref)
    return {
        "name": name,
        "config": config,
        "levels_cfg": levels_cfg,
        "level_cfg": level_cfg,
        "V_ref": V_ref,
        "F": F,
        "src": src,
        "dst": dst,
        "adjacency": adjacency,
        "edges": edges,
        "lengths": lengths,
        "raw_dir": os.path.join(output_root, "coords_3d", name),
        "output_dir": output_dir,
        "smooth": config.get("smooth", True),
        "gap": config.get("gap", 1),
    }


def _load_raw_target(rt, frame):
    """Load raw triangulated 3D observations and map dense vertices to level mesh."""
    data = np.load(os.path.join(rt["raw_dir"], f"{frame:05d}.npz"))
    V_dense = data["V"]
    recovered_dense = data["recovered"].astype(bool)

    V_target = np.zeros((len(rt["V_ref"]), 3))
    recovered = np.zeros(len(rt["V_ref"]), dtype=bool)
    V_target[rt["dst"]] = V_dense[rt["src"]] / 1000.0
    recovered[rt["dst"]] = recovered_dense[rt["src"]]
    return V_target, recovered


def _load_required_init_file(init_file, label, cache=None):
    return _load_required_npy(init_file, f"init_file for {label}", cache)


# Where a frame's simulation start shape (V_init) comes from.
INIT_FROM_FILE = "init_file"        # init level, start frame: static init mesh
INIT_FROM_PREV_LEVEL = "prev_level"  # higher level: upsample the coarser level's output
INIT_FROM_PREV_FRAME = "prev_frame"  # init level, continuation: previous frame, same pass
INIT_FROM_PREV_PASS = "prev_pass"    # smooth pass: previous pass, same frame

# How unrecovered (unobserved) vertices are constrained.
FILL_PIN_TO_INIT = "pin"        # hold at the init shape via the inertia term
FILL_TEMPORAL = "temporal"      # blend the temporal neighbor frames


@dataclass(frozen=True)
class FramePlan:
    """The recipe for setting up one frame of one pass.

    Everything the solver setup needs to know is derived from three structural
    flags (see plan_frame): whether the frame is the sequence start frame,
    whether it belongs to a smooth pass, and whether it is the initial (coarsest)
    multigrid level.
    """

    init_source: str          # one of the INIT_FROM_* constants
    fill_unrecovered: str     # one of the FILL_* constants
    apply_smooth_bending: bool  # use temporal rest geometry for bending/tri pose
    budget_multiplier: int    # scales the per-frame Newton solve budget


def plan_frame(is_start_frame, is_smooth_pass, is_init_level, smooth_enabled=True):
    """Resolve the per-frame inpaint recipe from the structural flags.

    Each multigrid level runs as one non-smooth pass followed by ``n_smooth``
    smooth passes, sweeping frames forward within every pass. The three flags
    fully determine how a frame is set up:

    - ``is_start_frame``: the first frame of the sequence, which has no earlier
      frame to continue from and no temporal neighbor for smooth bending.
    - ``is_smooth_pass``: the pass is a smooth (refinement) pass rather than the
      initial non-smooth pass.
    - ``is_init_level``: this is the initial/coarsest level (level 1), which is
      seeded from a static init mesh instead of a coarser level's output.

    ``smooth_enabled`` reflects the garment ``smooth`` config; when off, smooth
    passes still run but pin unobserved vertices instead of blending neighbors.
    """
    if not is_smooth_pass:
        # Non-smooth pass. Unobserved vertices are always pinned to the init
        # shape; only the init source and the first-frame budget vary.
        if is_start_frame:
            init_source = INIT_FROM_FILE if is_init_level else INIT_FROM_PREV_LEVEL
        else:
            init_source = INIT_FROM_PREV_FRAME if is_init_level else INIT_FROM_PREV_LEVEL
        return FramePlan(
            init_source=init_source,
            fill_unrecovered=FILL_PIN_TO_INIT,
            # The start frame has no temporal neighbor; later frames reuse their
            # own init shape as the rest geometry for missing/mixed stencils.
            apply_smooth_bending=not is_start_frame,
            # The init level's very first frame is solved from scratch, so it
            # gets extra solver budget to converge.
            budget_multiplier=3 if (is_init_level and is_start_frame) else 1,
        )

    # Smooth pass. Always continues from the previous pass at the same frame.
    # With smoothing on, unobserved vertices follow the temporal blend of the
    # neighboring frames; otherwise they stay pinned as in the non-smooth pass.
    return FramePlan(
        init_source=INIT_FROM_PREV_PASS,
        fill_unrecovered=FILL_TEMPORAL if smooth_enabled else FILL_PIN_TO_INIT,
        apply_smooth_bending=smooth_enabled,
        budget_multiplier=1,
    )


def _load_init_vertices(rt, frame, plan, gap, base_suffix, input_suffix, cache=None):
    """Load the simulation start shape (V_init) selected by ``plan``."""
    if plan.init_source == INIT_FROM_FILE:
        return _load_required_init_file(rt["level_cfg"].get("init_file"), rt["name"], cache)
    if plan.init_source == INIT_FROM_PREV_LEVEL:
        return _load_previous_level_init(
            rt["output_dir"], frame, rt["level_cfg"], rt["levels_cfg"],
            len(rt["V_ref"]), rt["name"], cache,
        )
    if plan.init_source == INIT_FROM_PREV_FRAME:
        path = os.path.join(rt["output_dir"], f"{frame - gap:05d}{base_suffix}.npy")
        return _load_required_npy(path, f"previous frame init for {rt['name']}", cache)
    if plan.init_source == INIT_FROM_PREV_PASS:
        path = os.path.join(rt["output_dir"], f"{frame:05d}{input_suffix}.npy")
        return _load_required_npy(path, f"input vertices for {rt['name']}", cache)
    raise ValueError(f"Unknown init source: {plan.init_source}")


def _smooth_rest_paths(output_dir, frame, start_frame, end_frame, gap, smooth_suffix, input_suffix):
    """Return temporal rest-shape paths for a smooth pass frame.

    The forward sweep has already produced the previous frame in the current
    smooth pass, so middle/last-frame V_prev uses smooth_suffix. The future
    frame is not available yet, so V_next uses input_suffix from the previous
    pass. Boundary frames mirror the only available neighbor.
    """
    last_frame = start_frame + ((end_frame - start_frame - 1) // gap) * gap
    if frame == start_frame:
        rest_frame = start_frame + gap
        path = os.path.join(output_dir, f"{rest_frame:05d}{input_suffix}.npy")
        return path, path
    if frame == last_frame:
        rest_frame = last_frame - gap
        path = os.path.join(output_dir, f"{rest_frame:05d}{smooth_suffix}.npy")
        return path, path

    prev_path = os.path.join(output_dir, f"{frame - gap:05d}{smooth_suffix}.npy")
    next_path = os.path.join(output_dir, f"{frame + gap:05d}{input_suffix}.npy")
    return prev_path, next_path


def _load_group_frame(runtimes, frame, suffix, cache=None):
    """Load and concatenate one saved frame across grouped garments."""
    return np.concatenate([
        _load_required_npy(
            os.path.join(rt["output_dir"], f"{frame:05d}{suffix}.npy"),
            f"rest shape for frame {frame} of {rt['name']}",
            cache,
        )
        for rt in runtimes
    ], axis=0)


def _load_group_smooth_rest_vertices(
    runtimes,
    frame,
    start_frame,
    end_frame,
    gap,
    smooth_suffix,
    input_suffix,
    cache=None,
):
    """Load and concatenate temporal rest shapes for grouped garments."""
    rest_paths = [
        _smooth_rest_paths(
            rt["output_dir"],
            frame,
            start_frame,
            end_frame,
            gap,
            smooth_suffix,
            input_suffix,
        )
        for rt in runtimes
    ]
    prev_paths = [prev_path for prev_path, _ in rest_paths]
    next_paths = [next_path for _, next_path in rest_paths]
    missing = [
        path
        for path in prev_paths + next_paths
        if not os.path.exists(path)
    ]
    if missing:
        print(f"Frame {frame}: missing smooth rest shape {missing[0]}")
        raise SystemExit(1)

    V_prev = np.concatenate([
        _load_required_npy(path, f"smooth rest shape for frame {frame}", cache)
        for path in prev_paths
    ], axis=0)
    if prev_paths == next_paths:
        V_next = V_prev.copy()
    else:
        V_next = np.concatenate([
            _load_required_npy(path, f"smooth rest shape for frame {frame}", cache)
            for path in next_paths
        ], axis=0)
    return V_prev, V_next

def _combined_color_file(output_root, runtimes, level):
    """Color-group cache path for a combined multi-garment Newton mesh."""
    names = "_".join(rt["name"] for rt in runtimes)
    return os.path.join(output_root, "dense", f"{names}_level{level}_colors.npy")


def _run_group_level(runtimes, pipeline_cfg, level, vis=False):
    """Run all selected garments for one level in one Newton solve.

    The grouped mesh is a concatenation of per-garment meshes. Each frame is
    optimized as one system, then split back to the original per-garment dense
    output directories through output_slices.
    """
    start_frame = pipeline_cfg["start_frame"]
    end_frame = pipeline_cfg["end_frame"]
    gap = runtimes[0]["gap"]
    level_cfg = dict(runtimes[0]["level_cfg"])
    output_root = pipeline_cfg["output_root"]
    level_cfg["color_file"] = _combined_color_file(output_root, runtimes, level)
    output_cache = NpyCache()

    # Offsets map each garment's local vertex/face indices into the combined
    # Newton mesh; output_slices reverse that mapping when saving results.
    offsets = []
    offset = 0
    for rt in runtimes:
        offsets.append(offset)
        offset += len(rt["V_ref"])

    V_ref = np.concatenate([rt["V_ref"] for rt in runtimes], axis=0)
    F = np.concatenate([rt["F"] + off for rt, off in zip(runtimes, offsets)], axis=0)
    output_slices = []
    for i, (rt, off) in enumerate(zip(runtimes, offsets)):
        output_slices.append({
            "name": rt["name"],
            "output_dir": rt["output_dir"],
            "slice": slice(off, off + len(rt["V_ref"])),
            "color": _garment_color(i, len(runtimes)),
        })

    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=level_cfg["n_frames"])
    parser.set_defaults(viewer="null")
    parser.set_defaults(device=_device_from_cuda(pipeline_cfg.get("cuda", 0)))
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]]
        viewer, args = newton.examples.init(parser)
    finally:
        sys.argv = original_argv

    ps = None
    ps_mesh = None
    if vis and _has_display():
        import polyscope as ps_mod
        ps = ps_mod
        ps.init()
        ps.set_up_dir("z_up")
        ps.set_ground_plane_mode("none")
        ps_mesh = ps.register_surface_mesh(
            f"{'_'.join(rt['name'] for rt in runtimes)}_l{level}",
            V_ref,
            F,
            smooth_shade=False,
        )
        if len(runtimes) > 1:
            # A vertex color quantity keeps garment identities visible even
            # though Polyscope sees one combined surface mesh.
            ps_mesh.add_color_quantity(
                "garment",
                _garment_vertex_colors(len(V_ref), output_slices),
                defined_on="vertices",
                enabled=True,
            )
        else:
            ps_mesh.set_color(_garment_color(0, len(runtimes)))
        ps_mesh.set_edge_width(1.0)
        ps_mesh.set_edge_color((0.2, 0.2, 0.2))

    example = Example(
        viewer,
        V_ref,
        F,
        level_cfg,
        output_dir=None,
        ps_mesh=ps_mesh,
        ps=ps,
        paused=ps_mesh is not None,
        output_slices=output_slices,
        output_cache=output_cache,
    )
    if ps is not None:
        ps.set_user_callback(_make_polyscope_callback(example))

    base_suffix = f"_{level}_0"
    n_smooth = level_cfg.get("n_smooth", 0)
    is_init_level = level == "1"
    smooth_enabled = all(rt["smooth"] for rt in runtimes)
    names = ", ".join(rt["name"] for rt in runtimes)

    # One non-smooth pass (index 0) followed by n_smooth smooth passes.
    for pass_index in range(n_smooth + 1):
        is_smooth_pass = pass_index > 0
        suffix = f"_{level}_{pass_index}"
        input_suffix = f"_{level}_{pass_index - 1}" if is_smooth_pass else None
        pass_label = f"smooth pass {pass_index}" if is_smooth_pass else "non-smooth pass"
        print(f"\n[{names}] level {level} - {pass_label}")
        example.suffix = suffix

        for frame in tqdm.tqdm(range(start_frame, end_frame, gap)):
            plan = plan_frame(
                is_start_frame=frame == start_frame,
                is_smooth_pass=is_smooth_pass,
                is_init_level=is_init_level,
                smooth_enabled=smooth_enabled,
            )

            # Per-garment: load observations and the init shape, sanitize, then
            # concatenate into the single combined Newton mesh.
            V_targets, recovereds, V_inits = [], [], []
            for rt in runtimes:
                V_target, recovered = _load_raw_target(rt, frame)
                V_init = _load_init_vertices(
                    rt, frame, plan, gap, base_suffix, input_suffix, output_cache,
                )
                sanitize_recovered(
                    V_target, recovered, rt["adjacency"], rt["edges"], rt["lengths"],
                    V_init, rt["level_cfg"]["part_size"], rt["level_cfg"]["min_threshold"],
                )
                V_targets.append(V_target)
                recovereds.append(recovered)
                V_inits.append(V_init)

            V_init = np.concatenate(V_inits, axis=0)
            V_target = np.concatenate(V_targets, axis=0)
            recovered = np.concatenate(recovereds, axis=0)
            inertia_scale = np.ones(len(V_ref), dtype=np.float32)

            # Temporal rest geometry for the bending/triangle-pose terms.
            if not plan.apply_smooth_bending:
                V_prev = V_next = None
            elif is_smooth_pass:
                V_prev, V_next = _load_group_smooth_rest_vertices(
                    runtimes, frame, start_frame, end_frame, gap,
                    suffix, input_suffix, output_cache,
                )
            else:
                # Later non-smooth frames use the previous frame's output at
                # this same level and pass as both temporal neighbors for the
                # missing/mixed rest geometry.
                V_prev = _load_group_frame(runtimes, frame - gap, base_suffix, output_cache)
                V_next = V_prev

            # Constrain unobserved vertices.
            if plan.fill_unrecovered == FILL_TEMPORAL:
                V_target[~recovered] = (0.5 * (V_prev + V_next))[~recovered]
            else:
                inertia_scale[~recovered] = 0.0
                V_target[~recovered] = V_init[~recovered]

            example.init_frame(frame, V_init, V_target, recovered, inertia_scale,
                               apply_smooth_bending=plan.apply_smooth_bending,
                               V_prev=V_prev, V_next=V_next)
            _set_run_budget(example, args, level_cfg, plan.budget_multiplier)
            newton.examples.run(example, args)

            if is_smooth_pass:
                for rt in runtimes:
                    output_cache.discard(
                        os.path.join(rt["output_dir"], f"{frame:05d}{input_suffix}.npy")
                    )

    output_cache.clear()

    if ps is not None:
        print(f"Level {level} done. Close the polyscope window to continue.")
        ps.show()


def run_inpaint_group(configs, pipeline_cfg, level, vis=False):
    """Prepare garment runtimes and run one grouped optimization level."""
    runtimes = [_prepare_garment(config, pipeline_cfg, level) for config in configs]
    _run_group_level(runtimes, pipeline_cfg, level, vis=vis)


# ── Public API ────────────────────────────────────────────────────────────────

def run_inpaint(config, pipeline_cfg, vis=False):
    """Single-garment entry point: run every configured level in order.

    Both single- and multi-garment runs go through the grouped solver so there
    is one code path; here the group is just the one garment.
    """
    for level in config["levels"]:
        run_inpaint_group([config], pipeline_cfg, level, vis=vis)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ClothCap stage 6: physics-based 3D reconstruction (multigrid)"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--sequence", required=True, metavar="NAME",
                        help="Sequence name from the config's sequences block")
    parser.add_argument("--garment", default=None, metavar="NAME",
                        help="Garment to reconstruct (default: all garments in sequence)")
    parser.add_argument("--level", "--levels", dest="level", required=True,
                        choices=("1", "3", "6", "12"), metavar="{1,3,6,12}",
                        help="Single multigrid level to run")
    parser.add_argument("--vis", action="store_true",
                        help="Show live Polyscope visualization when a display is available")
    parser.add_argument("--cuda", type=int, default=None,
                        help="CUDA device index override from config; use -1 for CPU")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sequences = cfg.get("sequences", {})
    if args.sequence not in sequences:
        raise SystemExit(f"Unknown sequence '{args.sequence}'. Available: {list(sequences)}")
    cfg["pipeline"].update(sequences[args.sequence])
    if args.cuda is not None:
        cfg["pipeline"]["cuda"] = args.cuda

    pipeline_cfg = cfg["pipeline"]
    garment_names = [args.garment] if args.garment else pipeline_cfg["garments"]

    seq_recover = cfg.get("recover_3d", {}).get(args.sequence, {})

    garment_configs = []
    for name in garment_names:
        if name not in seq_recover:
            raise SystemExit(
                f"No recover_3d config for garment '{name}' in sequence '{args.sequence}'."
            )
        garment_cfg = seq_recover[name].copy()

        if args.level not in garment_cfg["levels"]:
            raise SystemExit(
                f"No level '{args.level}' config for garment '{name}' in sequence '{args.sequence}'."
            )
        garment_configs.append(garment_cfg)

    print(f"\n=== Reconstructing garments together: {', '.join(garment_names)} ===")
    run_inpaint_group(garment_configs, pipeline_cfg, args.level, vis=args.vis)

    print("\nDone.")
