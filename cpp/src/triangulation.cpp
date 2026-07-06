#include <iostream>
#include <map>
#include <vector>
#include <numeric>
#include <atomic>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include "ceres/ceres.h"
#include "ceres/rotation.h"
#include <tbb/tbb.h>
#include <spdlog/spdlog.h>
#include "triangulation_core.h"

using Vec3 = Eigen::Vector3d;

// ── Ceres cost functions ──────────────────────────────────────────────────────

struct ReprojectionError
{
    ReprojectionError(double observed_x, double observed_y, const Camera& camera)
        : observed_x(observed_x), observed_y(observed_y), camera(camera) {}

    template <typename T>
    bool operator()(const T* const point, T* residuals) const
    {
        T p[3];
        const T rvec[3] = {T(camera.rvec[0]), T(camera.rvec[1]), T(camera.rvec[2])};
        ceres::AngleAxisRotatePoint(rvec, point, p);
        p[0] += camera.tvec[0];
        p[1] += camera.tvec[1];
        p[2] += camera.tvec[2];

        T xp = p[0] / p[2];
        T yp = p[1] / p[2];

        T r2 = xp * xp + yp * yp;
        T xpp = xp * (1.0 + camera.k1*r2 + camera.k2*r2*r2 + camera.k3*r2*r2*r2) /
                    (1.0 + camera.k4*r2 + camera.k5*r2*r2 + camera.k6*r2*r2*r2) +
                2.0*camera.p1*xp*yp + camera.p2*(r2 + 2.0*xp*xp) + camera.p3*r2 + camera.p4*r2*r2;
        T ypp = yp * (1.0 + camera.k1*r2 + camera.k2*r2*r2 + camera.k3*r2*r2*r2) /
                    (1.0 + camera.k4*r2 + camera.k5*r2*r2 + camera.k6*r2*r2*r2) +
                camera.p1*(r2 + 2.0*yp*yp) + 2.0*camera.p2*xp*yp + camera.p5*r2 + camera.p6*r2*r2;

        residuals[0] = camera.fx * xpp + camera.cx - T(observed_x);
        residuals[1] = camera.fy * ypp + camera.cy - T(observed_y);
        return true;
    }

    static ceres::CostFunction* Create(double ox, double oy, const Camera& cam)
    {
        return new ceres::AutoDiffCostFunction<ReprojectionError, 2, 3>(
            new ReprojectionError(ox, oy, cam));
    }

    double observed_x, observed_y;
    const Camera& camera;
};

struct SmoothingErrorb
{
    template <typename T>
    bool operator()(const T* x0, const T* x1, const T* x2, T* r) const
    {
        r[0] = 2.0*x0[0] - x1[0] - x2[0];
        r[1] = 2.0*x0[1] - x1[1] - x2[1];
        r[2] = 2.0*x0[2] - x1[2] - x2[2];
        return true;
    }
    static ceres::CostFunction* Create()
    {
        return new ceres::AutoDiffCostFunction<SmoothingErrorb, 3, 3, 3, 3>(new SmoothingErrorb());
    }
};

// ── Internal pipeline structs ─────────────────────────────────────────────────

struct SortedObservations
{
    std::map<int, std::vector<Observation>> vert_coords_1;
    std::map<int, std::vector<Observation>> vert_coords_2;
    std::map<int, std::vector<Observation>> vert_coords_3plus;
};

struct TriangulationResult
{
    Eigen::Matrix3Xd& verts_3d;
    std::vector<char>& recovered;
    std::vector<std::vector<Observation>>& verts_3d_observations;
};

// ── Helpers ───────────────────────────────────────────────────────────────────

static SortedObservations sort_observations_by_count(
    const FrameData& data, int n_cameras)
{
    SortedObservations sorted;
    std::map<int, std::vector<Observation>> vert_coords;
    for (int i = 0; i < n_cameras; ++i)
        for (int j = 0; j < (int)data.vert_coords_2d[i].cols(); ++j)
            vert_coords[data.recovered_vert[i][j]].emplace_back(
                data.vert_coords_2d[i](0,j), data.vert_coords_2d[i](1,j),
                i, data.recovered_score[i][j]);

    for (const auto& [key, value] : vert_coords)
    {
        if      (value.size() == 1) sorted.vert_coords_1[key] = value;
        else if (value.size() == 2) sorted.vert_coords_2[key] = value;
        else                        sorted.vert_coords_3plus[key] = value;
    }
    spdlog::info("Observations 1-cam: {}, 2-cam: {}, 3+-cam: {}",
        sorted.vert_coords_1.size(), sorted.vert_coords_2.size(), sorted.vert_coords_3plus.size());
    return sorted;
}

static void triangulate_2_cameras(
    const std::map<int, std::vector<Observation>>& vert_coords_2,
    const std::vector<Camera>& cameras,
    double thres2, int n_threads,
    TriangulationResult& result)
{
    std::vector<int> keys;
    for (const auto& [k, _] : vert_coords_2) keys.push_back(k);
    std::atomic<int> n_recovered{0};

    tbb::task_arena arena(n_threads);
    arena.execute([&] {
        tbb::parallel_for(0, (int)keys.size(), [&](int ki) {
            const int key = keys[ki];
            const auto& value = vert_coords_2.at(key);
            const Camera& cam0 = cameras[value[0].camera_index];
            const Camera& cam1 = cameras[value[1].camera_index];

            cv::Matx41d pt4;
            cv::triangulatePoints(
                cam0.get_projection_matrix(), cam1.get_projection_matrix(),
                cv::Matx21d(value[0].x, value[0].y),
                cv::Matx21d(value[1].x, value[1].y), pt4);
            cv::Vec3d pt(pt4(0)/pt4(3), pt4(1)/pt4(3), pt4(2)/pt4(3));

            ceres::Problem prob;
            prob.AddResidualBlock(ReprojectionError::Create(value[0].x, value[0].y, cam0), nullptr, pt.val);
            prob.AddResidualBlock(ReprojectionError::Create(value[1].x, value[1].y, cam1), nullptr, pt.val);
            ceres::Solver::Options opts;
            opts.linear_solver_type = ceres::DENSE_SCHUR;
            opts.logging_type = ceres::SILENT;
            ceres::Solver::Summary summary;
            ceres::Solve(opts, &prob, &summary);

            if (summary.final_cost < thres2) {
                result.verts_3d.col(key) = Vec3(pt(0), pt(1), pt(2));
                result.recovered[key] = true;
                result.verts_3d_observations[key] = value;
                n_recovered++;
            }
        });
    });
    spdlog::info("2-cam triangulation: {}/{} recovered", n_recovered.load(), keys.size());
}

static void triangulate_3plus_cameras(
    const std::map<int, std::vector<Observation>>& vert_coords_3plus,
    const std::vector<Camera>& cameras,
    double thres3, int n_threads,
    TriangulationResult& result)
{
    std::vector<int> keys;
    for (const auto& [k, _] : vert_coords_3plus) keys.push_back(k);
    std::atomic<int> n_recovered{0};

    tbb::task_arena arena(n_threads);
    arena.execute([&] {
        tbb::parallel_for(0, (int)keys.size(), [&](int ki) {
            const int key = keys[ki];
            const auto& value = vert_coords_3plus.at(key);
            int nc = value.size();

            // Best pair by score
            int bi = 0, bj = 1;
            float best = 0;
            for (int i = 0; i < nc; ++i)
                for (int j = i+1; j < nc; ++j)
                    if (value[i].score + value[j].score > best) {
                        best = value[i].score + value[j].score;
                        bi = i; bj = j;
                    }

            const Camera& cam0 = cameras[value[bi].camera_index];
            const Camera& cam1 = cameras[value[bj].camera_index];
            cv::Matx41d pt4;
            cv::triangulatePoints(
                cam0.get_projection_matrix(), cam1.get_projection_matrix(),
                cv::Matx21d(value[bi].x, value[bi].y),
                cv::Matx21d(value[bj].x, value[bj].y), pt4);
            cv::Vec3d pt(pt4(0)/pt4(3), pt4(1)/pt4(3), pt4(2)/pt4(3));

            // Try all cameras
            ceres::Problem prob_all;
            for (const auto& obs : value)
                prob_all.AddResidualBlock(
                    ReprojectionError::Create(obs.x, obs.y, cameras[obs.camera_index]),
                    nullptr, pt.val);
            ceres::Solver::Options opts;
            opts.linear_solver_type = ceres::DENSE_SCHUR;
            opts.logging_type = ceres::SILENT;
            ceres::Solver::Summary summary;
            ceres::Solve(opts, &prob_all, &summary);

            if (std::sqrt(summary.final_cost * 2 / nc) < thres3) {
                result.verts_3d.col(key) = Vec3(pt(0), pt(1), pt(2));
                result.recovered[key] = true;
                result.verts_3d_observations[key] = std::vector<Observation>(value.begin(), value.end());
                n_recovered++;
                return;
            }

            // Filter outlier cameras and retry
            ceres::Problem::EvaluateOptions eopts;
            double cost; std::vector<double> residuals;
            prob_all.Evaluate(eopts, &cost, &residuals, nullptr, nullptr);
            std::vector<int> good;
            for (int i = 0; i < nc; ++i)
                if (residuals[2*i]*residuals[2*i] + residuals[2*i+1]*residuals[2*i+1] <= 100)
                    good.push_back(i);
            if ((int)good.size() < 2) return;

            ceres::Problem prob_good;
            for (int idx : good)
                prob_good.AddResidualBlock(
                    ReprojectionError::Create(value[idx].x, value[idx].y, cameras[value[idx].camera_index]),
                    nullptr, pt.val);
            ceres::Solve(opts, &prob_good, &summary);

            if (std::sqrt(summary.final_cost * 2 / good.size()) < thres3) {
                result.verts_3d.col(key) = Vec3(pt(0), pt(1), pt(2));
                result.recovered[key] = true;
                for (int idx : good)
                    result.verts_3d_observations[key].push_back(value[idx]);
                n_recovered++;
            }
        });
    });
    spdlog::info("3+-cam triangulation: {}/{} recovered", n_recovered.load(), keys.size());
}

static std::vector<ceres::ResidualBlockId> build_reprojection_problem(
    ceres::Problem& problem,
    const std::vector<Camera>& cameras,
    const std::vector<std::vector<Observation>>& verts_3d_observations,
    const std::vector<char>& recovered,
    Eigen::Matrix3Xd& verts_3d,
    int n_vert,
    std::vector<int>& residual_vert)
{
    std::vector<ceres::ResidualBlockId> ids;
    double* ptr = verts_3d.data();
    for (int j = 0; j < n_vert; ++j) {
        if (!recovered[j]) continue;
        for (const auto& obs : verts_3d_observations[j]) {
            ids.push_back(problem.AddResidualBlock(
                ReprojectionError::Create(obs.x, obs.y, cameras[obs.camera_index]),
                nullptr, ptr + 3*j));
            residual_vert.push_back(j);
        }
    }
    spdlog::info("Global problem: {} residual blocks", ids.size());
    return ids;
}

static void validate_edge_scales(
    const Eigen::Matrix3Xd& verts_3d,
    const Eigen::Matrix4Xi& neighbor_matrix,
    std::vector<char>& recovered,
    double min_scale, double max_scale, int n_vert)
{
    std::vector<char> updated = recovered;
    for (int i = 0; i < n_vert; ++i) {
        if (!recovered[i]) continue;
        for (int j = 0; j < 4; ++j) {
            int v = neighbor_matrix(j, i);
            if (v != -1 && recovered[v]) {
                double scale = (verts_3d.col(i) - verts_3d.col(v)).norm() / 1.016;
                if (scale > max_scale || scale < min_scale) {
                    updated[i] = false;
                    updated[v] = false;
                }
            }
        }
    }
    int removed = std::count(recovered.begin(), recovered.end(), true)
                - std::count(updated.begin(), updated.end(), true);
    recovered = updated;
    spdlog::info("Edge validation: removed {}, remaining {}", removed,
        std::count(recovered.begin(), recovered.end(), true));
}

static void add_smoothing_constraints(
    ceres::Problem& problem,
    Eigen::Matrix3Xd& verts_3d,
    const Eigen::Matrix4Xi& neighbor_matrix,
    std::vector<char>& recovered,
    ceres::LossFunction* smooth_scaled_loss,
    double smooth_thres, int n_vert)
{
    std::vector<char> updated = recovered;
    double* ptr = verts_3d.data();
    int n_added = 0;
    for (int i = 0; i < n_vert; ++i) {
        if (!recovered[i]) continue;
        for (int j = 0; j < 2; ++j) {
            int v0 = neighbor_matrix(j*2,   i);
            int v1 = neighbor_matrix(j*2+1, i);
            if (v0 == -1 || v1 == -1 || !recovered[v0] || !recovered[v1]) continue;
            Vec3 diff = 2.0*verts_3d.col(i) - verts_3d.col(v0) - verts_3d.col(v1);
            if (diff.squaredNorm() > smooth_thres) {
                updated[i] = false; updated[v0] = false; updated[v1] = false;
            } else {
                problem.AddResidualBlock(SmoothingErrorb::Create(), smooth_scaled_loss,
                    ptr+3*i, ptr+3*v0, ptr+3*v1);
                n_added++;
            }
        }
    }
    int removed = std::count(recovered.begin(), recovered.end(), true)
                - std::count(updated.begin(), updated.end(), true);
    recovered = updated;
    spdlog::info("Smoothing: removed {}, added {} constraints", removed, n_added);
}

static void solve_global_optimization(ceres::Problem& problem, int n_threads)
{
    ceres::Solver::Options opts;
    opts.num_threads = n_threads;
    opts.minimizer_progress_to_stdout = true;
#ifdef USE_CUDA_SPARSE
    opts.linear_solver_type = ceres::CGNR;
    opts.preconditioner_type = ceres::JACOBI;
    opts.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
#else
    opts.linear_solver_type = ceres::CGNR;
    opts.preconditioner_type = ceres::JACOBI;
#endif
    ceres::Solver::Summary summary;
    ceres::Solve(opts, &problem, &summary);
    spdlog::info("Optimization: {} iters, final cost {:.6f}",
        summary.num_successful_steps, summary.final_cost);
}

static std::vector<float> evaluate_reprojection_errors(
    const ceres::Problem& problem,
    const std::vector<ceres::ResidualBlockId>& ids,
    int n_threads)
{
    std::vector<double> residuals;
    ceres::Problem::EvaluateOptions opts;
    opts.num_threads = n_threads;
    opts.residual_blocks = ids;
    const_cast<ceres::Problem&>(problem).Evaluate(opts, nullptr, &residuals, nullptr, nullptr);

    std::vector<float> errors(ids.size());
    tbb::task_arena arena(n_threads);
    arena.execute([&] {
        tbb::parallel_for(0, (int)ids.size(), [&](int i) {
            errors[i] = std::sqrt(residuals[2*i]*residuals[2*i] + residuals[2*i+1]*residuals[2*i+1]);
        });
    });
    return errors;
}

// ── Public API ────────────────────────────────────────────────────────────────

TriangulationOutput triangulate_frame_core(
    const std::vector<Camera>& cameras,
    const FrameData& frame_data,
    const Eigen::Matrix4Xi& neighbor_matrix,
    double thres2, double thres3,
    int n_threads,
    double smooth_scale, double min_scale, double max_scale, double smooth_thres)
{
    int n_vert = neighbor_matrix.cols();
    std::vector<char> recovered(n_vert, false);
    Eigen::Matrix3Xd verts_3d = Eigen::Matrix3Xd::Zero(3, n_vert);
    std::vector<std::vector<Observation>> observations(n_vert);

    auto sorted = sort_observations_by_count(frame_data, (int)cameras.size());
    TriangulationResult result{verts_3d, recovered, observations};
    triangulate_2_cameras(sorted.vert_coords_2, cameras, thres2, n_threads, result);
    triangulate_3plus_cameras(sorted.vert_coords_3plus, cameras, thres3, n_threads, result);

    ceres::Problem::Options popts;
    popts.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(popts);
    std::vector<int> residual_vert;
    auto ids = build_reprojection_problem(problem, cameras, observations, recovered, verts_3d, n_vert, residual_vert);

    auto* smooth_loss = new ceres::ScaledLoss(nullptr, smooth_scale, ceres::TAKE_OWNERSHIP);
    validate_edge_scales(verts_3d, neighbor_matrix, recovered, min_scale, max_scale, n_vert);
    add_smoothing_constraints(problem, verts_3d, neighbor_matrix, recovered, smooth_loss, smooth_thres, n_vert);
    solve_global_optimization(problem, n_threads);

    auto errors = evaluate_reprojection_errors(problem, ids, n_threads);
    return {std::move(verts_3d), std::move(recovered), std::move(errors), std::move(residual_vert)};
}
