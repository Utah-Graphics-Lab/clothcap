#pragma once
#include <vector>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>

struct Observation
{
    double x;
    double y;
    int camera_index = -1;
    float score = 0.0f;
};

struct Camera
{
    double rvec[3]{};
    double tvec[3]{};
    double fx{};
    double fy{};
    double cx{};
    double cy{};
    double k1{};
    double k2{};
    double k3{};
    double k4{};
    double k5{};
    double k6{};
    double p1{};
    double p2{};
    double p3{};
    double p4{};
    double p5{};
    double p6{};

    cv::Matx34d get_projection_matrix() const
    {
        cv::Matx34d P;
        cv::Matx33d R;
        cv::Vec3d rv(rvec[0], rvec[1], rvec[2]);
        cv::Rodrigues(rv, R);
        P(0,0)=R(0,0); P(0,1)=R(0,1); P(0,2)=R(0,2); P(0,3)=tvec[0];
        P(1,0)=R(1,0); P(1,1)=R(1,1); P(1,2)=R(1,2); P(1,3)=tvec[1];
        P(2,0)=R(2,0); P(2,1)=R(2,1); P(2,2)=R(2,2); P(2,3)=tvec[2];
        cv::Matx33d A(fx,0,cx, 0,fy,cy, 0,0,1);
        return A * P;
    }
};

struct FrameData
{
    std::vector<Eigen::Matrix2Xd> vert_coords_2d;
    std::vector<std::vector<int>> recovered_vert;
    std::vector<std::vector<float>> recovered_score;
};

struct TriangulationOutput
{
    Eigen::Matrix3Xd verts_3d;
    std::vector<char> recovered;
    std::vector<float> reprojection_errors;
    std::vector<int> residual_vert;
};

// Core triangulation: no file I/O.
// neighbor_matrix: (4, n_vert) Eigen column-major where neighbor_matrix(j,i) is the
// j-th neighbor of vertex i — matches the layout when a (n_vert,4) numpy int32 array
// is mapped via Eigen::Map<Eigen::Matrix4Xi>(ptr, 4, n_vert).
TriangulationOutput triangulate_frame_core(
    const std::vector<Camera>& cameras,
    const FrameData& frame_data,
    const Eigen::Matrix4Xi& neighbor_matrix,
    double thres2,
    double thres3,
    int n_threads,
    double smooth_scale,
    double min_scale,
    double max_scale,
    double smooth_thres
);
