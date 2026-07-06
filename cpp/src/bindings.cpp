#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "triangulation_core.h"

namespace py = pybind11;
using arr_f64 = py::array_t<double,  py::array::c_style | py::array::forcecast>;
using arr_f32 = py::array_t<float,   py::array::c_style | py::array::forcecast>;
using arr_i32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

// Build Camera vector from a (n_cams, 15) float64 array.
// Column order per row: rvec(3), tvec(3), fx, fy, cx, cy, k1, k2, p1, p2, k3
static std::vector<Camera> cameras_from_array(const arr_f64& cam_arr)
{
    auto r = cam_arr.unchecked<2>();
    if (r.shape(1) < 15)
        throw std::runtime_error("camera_params must have at least 15 columns");
    int n = static_cast<int>(r.shape(0));
    std::vector<Camera> cameras(n);
    for (int i = 0; i < n; ++i)
    {
        cameras[i].rvec[0] = r(i,0);  cameras[i].rvec[1] = r(i,1);  cameras[i].rvec[2] = r(i,2);
        cameras[i].tvec[0] = r(i,3);  cameras[i].tvec[1] = r(i,4);  cameras[i].tvec[2] = r(i,5);
        cameras[i].fx = r(i,6);  cameras[i].fy = r(i,7);
        cameras[i].cx = r(i,8);  cameras[i].cy = r(i,9);
        cameras[i].k1 = r(i,10); cameras[i].k2 = r(i,11);
        cameras[i].p1 = r(i,12); cameras[i].p2 = r(i,13);
        cameras[i].k3 = r(i,14);
    }
    return cameras;
}

// Convert per-camera numpy arrays to FrameData.
// coords_list: list of (M_i, 2) float64
// vert_list:   list of (M_i,) int32
// score_list:  list of (M_i,) float32
static FrameData frame_data_from_arrays(
    const py::list& coords_list,
    const py::list& vert_list,
    const py::list& score_list)
{
    int n = static_cast<int>(coords_list.size());
    if ((int)vert_list.size() != n || (int)score_list.size() != n)
        throw std::runtime_error("coords_list, vert_list, score_list must have the same length");

    FrameData data;
    for (int i = 0; i < n; ++i)
    {
        auto coords = coords_list[i].cast<arr_f64>();
        auto verts  = vert_list[i].cast<arr_i32>();
        auto scores = score_list[i].cast<arr_f32>();

        auto cr = coords.unchecked<2>();
        int m = static_cast<int>(cr.shape(0));
        if (cr.shape(1) != 2)
            throw std::runtime_error("coords arrays must be (M, 2)");

        Eigen::Matrix2Xd mat(2, m);
        for (int j = 0; j < m; ++j) { mat(0,j) = cr(j,0); mat(1,j) = cr(j,1); }
        data.vert_coords_2d.push_back(std::move(mat));

        auto vr = verts.unchecked<1>();
        data.recovered_vert.push_back(std::vector<int>(vr.data(0), vr.data(0) + m));

        auto sr = scores.unchecked<1>();
        data.recovered_score.push_back(std::vector<float>(sr.data(0), sr.data(0) + m));
    }
    return data;
}

// Main binding — triangulate one frame.
// Returns (verts_3d, recovered): (n_vert, 3) float64, (n_vert,) bool
static py::tuple triangulate_frame(
    arr_f64  camera_params,    // (n_cams, 15)
    py::list coords_list,      // list of (M_i, 2) float64
    py::list vert_list,        // list of (M_i,) int32
    py::list score_list,       // list of (M_i,) float32
    arr_i32  neighbor_matrix,  // (n_vert, 4)
    double thres2       = 5.0,
    double thres3       = 10.0,
    int    n_threads    = 16,
    double smooth_scale = 100.0,
    double min_scale    = 0.5,
    double max_scale    = 2.0,
    double smooth_thres = 1000.0)
{
    auto cameras    = cameras_from_array(camera_params);
    auto frame_data = frame_data_from_arrays(coords_list, vert_list, score_list);

    // neighbor_matrix: numpy (n_vert, 4) C-order → Eigen (4, n_vert) column-major
    auto nr = neighbor_matrix.unchecked<2>();
    int n_vert = static_cast<int>(nr.shape(0));
    if (nr.shape(1) != 4)
        throw std::runtime_error("neighbor_matrix must be (n_vert, 4)");
    Eigen::Matrix4Xi neigh = Eigen::Map<const Eigen::Matrix4Xi>(neighbor_matrix.data(), 4, n_vert);

    TriangulationOutput out = triangulate_frame_core(
        cameras, frame_data, neigh,
        thres2, thres3, n_threads,
        smooth_scale, min_scale, max_scale, smooth_thres);

    // verts_3d: Eigen (3, n_vert) → numpy (n_vert, 3)
    py::array_t<double> verts({n_vert, 3});
    auto vw = verts.mutable_unchecked<2>();
    for (int i = 0; i < n_vert; ++i)
        for (int k = 0; k < 3; ++k)
            vw(i, k) = out.verts_3d(k, i);

    // recovered: vector<char> → numpy (n_vert,) bool
    py::array_t<bool> rec(n_vert);
    auto rw = rec.mutable_unchecked<1>();
    for (int i = 0; i < n_vert; ++i)
        rw(i) = static_cast<bool>(out.recovered[i]);

    return py::make_tuple(verts, rec);
}

PYBIND11_MODULE(_triangulate, m)
{
    m.doc() = "ClothCap triangulation (Ceres-based multi-view)";
    m.def("triangulate_frame", &triangulate_frame,
        py::arg("camera_params"),
        py::arg("coords_list"),
        py::arg("vert_list"),
        py::arg("score_list"),
        py::arg("neighbor_matrix"),
        py::arg("thres2")       = 5.0,
        py::arg("thres3")       = 10.0,
        py::arg("n_threads")    = 16,
        py::arg("smooth_scale") = 100.0,
        py::arg("min_scale")    = 0.5,
        py::arg("max_scale")    = 2.0,
        py::arg("smooth_thres") = 1000.0,
        R"(Triangulate one frame from numpy arrays.

Args:
    camera_params:   (n_cams, 15) float64 — rvec(3), tvec(3), fx, fy, cx, cy, k1, k2, p1, p2, k3
    coords_list:     list of (M_i, 2) float64 — 2D coords per camera
    vert_list:       list of (M_i,) int32    — vertex indices per camera
    score_list:      list of (M_i,) float32  — confidence scores per camera
    neighbor_matrix: (n_vert, 4) int32       — mesh neighbor topology
    thres2:     reprojection threshold for 2-camera pairs (pixels^2 cost)
    thres3:     reprojection threshold for 3+ cameras (pixels RMS)
    n_threads:  TBB/Ceres thread count
    smooth_scale, min_scale, max_scale, smooth_thres: regularization params

Returns:
    (verts_3d, recovered): (n_vert, 3) float64, (n_vert,) bool
)");
}
