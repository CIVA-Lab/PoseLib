// Copyright (c) 2021, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "relative_pose.h"

#include "PoseLib/misc/essential.h"
#include "PoseLib/robust/bundle.h"
#include "PoseLib/solvers/gen_relpose_5p1pt.h"
#include "PoseLib/solvers/p3p.h"
#include "PoseLib/solvers/relpose_5pt.h"
#include "PoseLib/solvers/relpose_6pt_focal.h"
#include "PoseLib/solvers/relpose_7pt.h"
#include "PoseLib/solvers/relpose_k2Fk1_10pt.h"
#include "PoseLib/solvers/relpose_kFk_9pt.h"
#include "PoseLib/solvers/relpose_monodepth_3pt.h"
#include "PoseLib/solvers/relpose_monodepth_3pt_shared_focal.h"
#include "PoseLib/solvers/relpose_monodepth_3pt_varying_focal.h"
#include "PoseLib/solvers/v_umlaut.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace poselib {

void RelativePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous().normalized();
        x2s[k] = x2[sample[k]].homogeneous().normalized();
    }
    relpose_5pt(x1s, x2s, models);
}

double RelativePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_sampson_msac_score(pose, x1, x2, opt.max_error * opt.max_error, inlier_count);
}

void RelativePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    // Find approximate inliers and bundle over these with a truncated loss
    std::vector<char> inliers;
    int num_inl = get_inliers(*pose, x1, x2, 5 * (opt.max_error * opt.max_error), &inliers);
    std::vector<Eigen::Vector2d> x1_inlier, x2_inlier;
    x1_inlier.reserve(num_inl);
    x2_inlier.reserve(num_inl);

    if (num_inl <= 5) {
        return;
    }

    for (size_t pt_k = 0; pt_k < x1.size(); ++pt_k) {
        if (inliers[pt_k]) {
            x1_inlier.push_back(x1[pt_k]);
            x2_inlier.push_back(x2[pt_k]);
        }
    }
    refine_relpose(x1_inlier, x2_inlier, pose, bundle_opt);
}

// Rotation + translation distance between two relative poses, used by the FAST_PRIOR
// refit to pick the Nister candidate closest to the V-Umlaut prior pose.
static double pose_distance(const CameraPose &a, const CameraPose &b) {
    double q_dot = std::abs(a.q.dot(b.q));
    if (q_dot > 1.0)
        q_dot = 1.0;
    return 2.0 * std::acos(q_dot) + (a.t - b.t).norm();
}

void RelativePoseEstimatorVUmlaut::generate_models(std::vector<CameraPose> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous();
        x2s[k] = x2[sample[k]].homogeneous();
    }

    // Synthesize 2 virtual correspondences as midpoints of sampled pairs, giving the
    // 7 points required by the V-Umlaut solver. The points are already calibrated, so
    // the midpoints are formed in the normalized image plane.
    x1s[5] = 0.5 * (x1s[0] + x1s[1]);
    x2s[5] = 0.5 * (x2s[0] + x2s[1]);
    x1s[6] = 0.5 * (x1s[0] + x1s[2]);
    x2s[6] = 0.5 * (x2s[0] + x2s[2]);

    // Convert to unit bearings only after the midpoints are formed.
    for (size_t k = 0; k < total_sz; ++k) {
        x1s[k].normalize();
        x2s[k].normalize();
    }

    // On calibrated input the V-Umlaut output is the essential matrix.
    std::vector<Eigen::Matrix3d> essential_matrices;
    v_umlaut(x1s, x2s, &essential_matrices);

    if (opt.v_umlaut_enm == RelativePoseOptions::VUmlautENM::NONE || essential_matrices.empty()) {
        for (const Eigen::Matrix3d &E : essential_matrices)
            motion_from_essential(E, x1s, x2s, models);
        return;
    }

    // Early Non-Minimal refit using the V-Umlaut minimal estimate.
    refit_enm(essential_matrices[0], models);
}

void RelativePoseEstimatorVUmlaut::refit_enm(const Eigen::Matrix3d &E_prior,
                                             std::vector<CameraPose> *models) const {
    const double sq_thr = opt.max_error * opt.max_error;

    // Get an inlier set with the V-Umlaut minimal estimate.
    std::vector<char> inliers;
    int num_inl = get_inliers(E_prior, x1, x2, sq_thr, &inliers);
    if (num_inl <= 5) {
        motion_from_essential(E_prior, x1s, x2s, models); // too few inliers to refit
        return;
    }

    std::vector<Eigen::Vector3d> x1_inl, x2_inl;
    x1_inl.reserve(num_inl);
    x2_inl.reserve(num_inl);
    for (size_t k = 0; k < num_data; ++k) {
        if (inliers[k]) {
            x1_inl.push_back(x1[k].homogeneous().normalized());
            x2_inl.push_back(x2[k].homogeneous().normalized());
        }
    }

    if (opt.v_umlaut_enm == RelativePoseOptions::VUmlautENM::NISTER) {
        // Non-minimal Nister refit.
        relpose_5pt(x1_inl, x2_inl, models);
        return;
    }

    // FAST_PRIOR: keep only the Nister candidate closest to the V-Umlaut prior pose.
    // Disambiguate the prior's pose by its Sampson score, then pick the Nister candidate
    // nearest to it so RANSAC only has to score a single model.
    std::vector<CameraPose> prior_poses;
    motion_from_essential(E_prior, x1_inl, x2_inl, &prior_poses);
    if (prior_poses.empty()) {
        return; // no cheirality-consistent prior pose, return no models this iteration
    }
    size_t best_prior = 0, inlier_count;
    double best_score = std::numeric_limits<double>::max();
    for (size_t i = 0; i < prior_poses.size(); ++i) {
        double score = compute_sampson_msac_score(prior_poses[i], x1, x2, sq_thr, &inlier_count);
        if (score < best_score) {
            best_score = score;
            best_prior = i;
        }
    }

    std::vector<CameraPose> candidates;
    relpose_5pt(x1_inl, x2_inl, &candidates);
    if (candidates.empty()) {
        models->push_back(prior_poses[best_prior]);
        return;
    }
    size_t best = 0;
    double best_dist = std::numeric_limits<double>::max();
    for (size_t i = 0; i < candidates.size(); ++i) {
        double dist = pose_distance(candidates[i], prior_poses[best_prior]);
        if (dist < best_dist) {
            best_dist = dist;
            best = i;
        }
    }
    models->push_back(candidates[best]);
}

double RelativePoseEstimatorVUmlaut::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_sampson_msac_score(pose, x1, x2, opt.max_error * opt.max_error, inlier_count);
}

void RelativePoseEstimatorVUmlaut::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    // Find approximate inliers and bundle over these with a truncated loss
    std::vector<char> inliers;
    int num_inl = get_inliers(*pose, x1, x2, 5 * (opt.max_error * opt.max_error), &inliers);
    std::vector<Eigen::Vector2d> x1_inlier, x2_inlier;
    x1_inlier.reserve(num_inl);
    x2_inlier.reserve(num_inl);

    if (num_inl <= 5) {
        return;
    }

    for (size_t pt_k = 0; pt_k < x1.size(); ++pt_k) {
        if (inliers[pt_k]) {
            x1_inlier.push_back(x1[pt_k]);
            x2_inlier.push_back(x2[pt_k]);
        }
    }
    refine_relpose(x1_inlier, x2_inlier, pose, bundle_opt);
}

void CameraRelativePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = d1[sample[k]];
        x2s[k] = d2[sample[k]];
    }
    relpose_5pt(x1s, x2s, models);
}

double CameraRelativePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_tangent_sampson_msac_score(pose, d1, d2, M1, M2, opt.max_error * opt.max_error, inlier_count);
}

void CameraRelativePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    refine_relpose(d1, d2, M1, M2, pose, bundle_opt);
}

void RelativePoseMonoDepthEstimator::generate_models(std::vector<MonoDepthTwoViewGeometry> *models) {
    sampler.generate_sample(&sample);
    models->clear();
    if (opt.estimate_shift) {
        for (size_t k = 0; k < sample_sz; ++k) {
            x1s[k] = x1[sample[k]].homogeneous();
            x2s[k] = x2[sample[k]].homogeneous();
            d1s[k] = d1[sample[k]];
            d2s[k] = d2[sample[k]];
        }

        relpose_monodepth_3pt(x1s, x2s, d1s, d2s, models);

        return;
    }

    CameraPoseVector p3p_poses;
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous();
        x2s[k] = x2[sample[k]].homogeneous().normalized();
        X[k] = d1[sample[k]] * x1[sample[k]].homogeneous();
    }
    p3p(x2s, X, &p3p_poses);

    models->reserve(p3p_poses.size());

    for (CameraPose &pose : p3p_poses) {
        double scale = (pose.R().row(0).dot(X[0]) + pose.t(0)) / (d2[sample[0]] * x2[sample[0]][0]);
        models->emplace_back(pose, scale);
    }
}
double RelativePoseMonoDepthEstimator::score_model(const MonoDepthTwoViewGeometry &model, size_t *inlier_count) const {
    return compute_sampson_msac_score(model.pose, x1, x2, opt.max_errors[1] * opt.max_errors[1], inlier_count);
}

void RelativePoseMonoDepthEstimator::refine_model(MonoDepthTwoViewGeometry *model) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.max_iterations = 25;
    bundle_opt.loss_scale = opt.max_errors[1];

    refine_monodepth_relpose(x1, x2, d1, d2, model, scale_reproj, opt.weight_sampson, bundle_opt, opt.estimate_shift);
}

void SharedFocalRelativePoseEstimator::generate_models(ImagePairVector *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous().normalized();
        x2s[k] = x2[sample[k]].homogeneous().normalized();
    }
    relpose_6pt_shared_focal(x1s, x2s, models);
}

double SharedFocalRelativePoseEstimator::score_model(const ImagePair &image_pair, size_t *inlier_count) const {
    Eigen::DiagonalMatrix<double, 3> K_inv(1.0, 1.0, image_pair.camera1.focal());
    Eigen::Matrix3d E;
    essential_from_motion(image_pair.pose, &E);
    Eigen::Matrix3d F = K_inv * (E * K_inv);

    return compute_sampson_msac_score(F, x1, x2, opt.max_error * opt.max_error, inlier_count);
}

void SharedFocalRelativePoseEstimator::refine_model(ImagePair *image_pair) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    Eigen::DiagonalMatrix<double, 3> K_inv(1.0, 1.0, image_pair->camera1.focal());
    Eigen::Matrix3d E;
    essential_from_motion(image_pair->pose, &E);
    Eigen::Matrix3d F = K_inv * (E * K_inv);

    // Find approximate inliers and bundle over these with a truncated loss
    std::vector<char> inliers;
    int num_inl = get_inliers(F, x1, x2, 5 * (opt.max_error * opt.max_error), &inliers);
    std::vector<Eigen::Vector2d> x1_inlier, x2_inlier;
    x1_inlier.reserve(num_inl);
    x2_inlier.reserve(num_inl);

    if (num_inl <= 6) {
        return;
    }

    for (size_t pt_k = 0; pt_k < x1.size(); ++pt_k) {
        if (inliers[pt_k]) {
            x1_inlier.push_back(x1[pt_k]);
            x2_inlier.push_back(x2[pt_k]);
        }
    }

    refine_shared_focal_relpose(x1_inlier, x2_inlier, image_pair, bundle_opt);
}

void SharedFocalMonodepthPoseEstimator::generate_models(std::vector<MonoDepthImagePair> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1h[sample[k]];
        x2s[k] = x2h[sample[k]];
        d1s[k] = d1[sample[k]];
        d2s[k] = d2[sample[k]];
    }

    relpose_monodepth_3pt_shared_focal(x1s, x2s, d1s, d2s, models);
}

double SharedFocalMonodepthPoseEstimator::score_model(const MonoDepthImagePair &image_pair,
                                                      size_t *inlier_count) const {
    Eigen::DiagonalMatrix<double, 3> K_inv(1.0, 1.0, image_pair.camera1.focal());
    Eigen::Matrix3d E;
    essential_from_motion(image_pair.geometry.pose, &E);
    Eigen::Matrix3d F = K_inv * (E * K_inv);

    return compute_sampson_msac_score(F, x1, x2, opt.max_errors[1] * opt.max_errors[1], inlier_count);
}

void SharedFocalMonodepthPoseEstimator::refine_model(MonoDepthImagePair *image_pair) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_errors[1];
    bundle_opt.max_iterations = 25;

    refine_monodepth_shared_focal_relpose(x1, x2, d1, d2, image_pair, scale_reproj, opt.weight_sampson, bundle_opt);
}

void VaryingFocalMonodepthPoseEstimator::generate_models(std::vector<MonoDepthImagePair> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1h[sample[k]];
        x2s[k] = x2h[sample[k]];
        d1s[k] = d1[sample[k]];
        d2s[k] = d2[sample[k]];
    }

    relpose_monodepth_3pt_varying_focal(x1s, x2s, d1s, d2s, models);
}

double VaryingFocalMonodepthPoseEstimator::score_model(const MonoDepthImagePair &image_pair,
                                                       size_t *inlier_count) const {
    Eigen::DiagonalMatrix<double, 3> K1_inv(1.0, 1.0, image_pair.camera1.focal());
    Eigen::DiagonalMatrix<double, 3> K2_inv(1.0, 1.0, image_pair.camera2.focal());
    Eigen::Matrix3d E;
    essential_from_motion(image_pair.geometry.pose, &E);
    Eigen::Matrix3d F = K2_inv * (E * K1_inv);

    return compute_sampson_msac_score(F, x1, x2, opt.max_errors[1] * opt.max_errors[1], inlier_count);
}

void VaryingFocalMonodepthPoseEstimator::refine_model(MonoDepthImagePair *image_pair) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.max_iterations = 25;

    refine_monodepth_varying_focal_relpose(x1, x2, d1, d2, image_pair, scale_reproj, opt.weight_sampson, bundle_opt);
}

void GeneralizedRelativePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    models->clear();
    if (matches.size() < 2)
        return;
    // TODO replace by general 6pt solver?

    bool done = false;
    int pair0 = 0, pair1 = 1;
    while (!done) {
        pair0 = random_int(rng) % matches.size();
        if (matches[pair0].x1.size() < 5)
            continue;

        pair1 = random_int(rng) % matches.size();
        if (pair0 == pair1 || matches[pair1].x1.size() == 0)
            continue;

        done = true;
    }

    // Sample 5 points from the first camera pair
    CameraPose pose1 = rig1_poses[matches[pair0].cam_id1];
    CameraPose pose2 = rig2_poses[matches[pair0].cam_id2];
    Eigen::Vector3d p1 = pose1.center();
    Eigen::Vector3d p2 = pose2.center();
    draw_sample(5, matches[pair0].x1.size(), &sample, rng);
    for (size_t k = 0; k < 5; ++k) {
        x1s[k] = pose1.derotate(matches[pair0].x1[sample[k]].homogeneous().normalized());
        p1s[k] = p1;
        x2s[k] = pose2.derotate(matches[pair0].x2[sample[k]].homogeneous().normalized());
        p2s[k] = p2;
    }

    // Sample one point from the second camera pair
    pose1 = rig1_poses[matches[pair1].cam_id1];
    pose2 = rig2_poses[matches[pair1].cam_id2];
    p1 = pose1.center();
    p2 = pose2.center();
    size_t ind = random_int(rng) % matches[pair1].x1.size();
    x1s[5] = pose1.derotate(matches[pair1].x1[ind].homogeneous().normalized());
    p1s[5] = p1;
    x2s[5] = pose2.derotate(matches[pair1].x2[ind].homogeneous().normalized());
    p2s[5] = p2;

    gen_relpose_5p1pt(p1s, x1s, p2s, x2s, models);
}

double GeneralizedRelativePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    *inlier_count = 0;
    double cost = 0;
    for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
        const PairwiseMatches &m = matches[match_k];
        CameraPose pose1 = rig1_poses[m.cam_id1];
        CameraPose pose2 = rig2_poses[m.cam_id2];

        // Apply transform (transforming second rig into the first)
        pose2.t = pose2.t + pose2.rotate(pose.t);
        pose2.q = quat_multiply(pose2.q, pose.q);

        // Now the relative poses should be consistent with the pairwise measurements
        CameraPose relpose;
        relpose.q = quat_multiply(pose2.q, quat_conj(pose1.q));
        relpose.t = pose2.t - relpose.rotate(pose1.t);

        size_t local_inlier_count = 0;
        cost += compute_sampson_msac_score(relpose, m.x1, m.x2, opt.max_error * opt.max_error, &local_inlier_count);
        *inlier_count += local_inlier_count;
    }

    return cost;
}

void GeneralizedRelativePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    std::vector<PairwiseMatches> inlier_matches;
    inlier_matches.resize(matches.size());

    for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
        const PairwiseMatches &m = matches[match_k];
        CameraPose pose1 = rig1_poses[m.cam_id1];
        CameraPose pose2 = rig2_poses[m.cam_id2];

        // Apply transform (transforming second rig into the first)
        pose2.t = pose2.t + pose2.rotate(pose->t);
        pose2.q = quat_multiply(pose2.q, pose->q);

        // Now the relative poses should be consistent with the pairwise measurements
        CameraPose relpose;
        relpose.q = quat_multiply(pose2.q, quat_conj(pose1.q));
        relpose.t = pose2.t - relpose.rotate(pose1.t);

        // Compute inliers with a relaxed threshold
        std::vector<char> inliers;
        int num_inl = get_inliers(relpose, m.x1, m.x2, 5 * (opt.max_error * opt.max_error), &inliers);

        inlier_matches[match_k].cam_id1 = m.cam_id1;
        inlier_matches[match_k].cam_id2 = m.cam_id2;
        inlier_matches[match_k].x1.reserve(num_inl);
        inlier_matches[match_k].x2.reserve(num_inl);

        for (size_t k = 0; k < m.x1.size(); ++k) {
            if (inliers[k]) {
                inlier_matches[match_k].x1.push_back(m.x1[k]);
                inlier_matches[match_k].x2.push_back(m.x2[k]);
            }
        }
    }

    refine_generalized_relpose(inlier_matches, rig1_poses, rig2_poses, pose, bundle_opt);
}

void FundamentalEstimator::generate_models(std::vector<Eigen::Matrix3d> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous().normalized();
        x2s[k] = x2[sample[k]].homogeneous().normalized();
    }
    relpose_7pt(x1s, x2s, models);

    if (opt.real_focal_check) {
        for (int i = models->size() - 1; i >= 0; i--) {
            if (!calculate_RFC((*models)[i]))
                models->erase(models->begin() + i);
        }
    }
}

double FundamentalEstimator::score_model(const Eigen::Matrix3d &F, size_t *inlier_count) const {
    return compute_sampson_msac_score(F, x1, x2, opt.max_error * opt.max_error, inlier_count);
}

void FundamentalEstimator::refine_model(Eigen::Matrix3d *F) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    refine_fundamental(x1, x2, F, bundle_opt);
}

void FundamentalEstimatorVUmlaut::generate_models(std::vector<Eigen::Matrix3d> *models) {
    models->clear();
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous();
        x2s[k] = x2[sample[k]].homogeneous();
    }

    // Synthesize 2 virtual correspondences as midpoints of sampled pairs, giving
    // the 7 points required by the V-Umlaut solver.
    x1s[5] = 0.5 * (x1s[0] + x1s[1]);
    x2s[5] = 0.5 * (x2s[0] + x2s[1]);
    x1s[6] = 0.5 * (x1s[0] + x1s[2]);
    x2s[6] = 0.5 * (x2s[0] + x2s[2]);

    // Normalize only after the midpoints are formed.
    for (size_t k = 0; k < total_sz; ++k) {
        x1s[k].normalize();
        x2s[k].normalize();
    }

    v_umlaut(x1s, x2s, models);

    if (opt.real_focal_check) {
        for (int i = static_cast<int>(models->size()) - 1; i >= 0; i--) {
            if (!calculate_RFC((*models)[i]))
                models->erase(models->begin() + i);
        }
    }
}

double FundamentalEstimatorVUmlaut::score_model(const Eigen::Matrix3d &F, size_t *inlier_count) const {
    return compute_sampson_msac_score(F, x1, x2, opt.max_error * opt.max_error, inlier_count);
}

void FundamentalEstimatorVUmlaut::refine_model(Eigen::Matrix3d *F) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    refine_fundamental(x1, x2, F, bundle_opt);
}

void RDFundamentalEstimator::generate_models(std::vector<ProjectiveImagePair> *models) {
    sampler.generate_sample(&sample);

    // The standard 10pt solver
    if (rd_vals.empty()) {
        for (size_t k = 0; k < sample_sz; ++k) {
            x1s[k] = x1[sample[k]].homogeneous();
            x2s[k] = x2[sample[k]].homogeneous();
        }
        relpose_k2Fk1_10pt(x1s, x2s, models);
        return;
    }

    //  solver with list of def vals
    for (double k1 : rd_vals) {
        for (double k2 : rd_vals) {
            Camera cam1 = Camera("DIVISION", std::vector<double>{1.0, 1.0, 0.0, 0.0, k1}, -1, -1);
            Camera cam2 = Camera("DIVISION", std::vector<double>{1.0, 1.0, 0.0, 0.0, k2}, -1, -1);
            for (size_t k = 0; k < sample_sz; ++k) {
                cam1.unproject(x1[sample[k]], &x1s[k]);
                cam2.unproject(x2[sample[k]], &x2s[k]);
            }

            std::vector<Eigen::Matrix3d> local_models;
            relpose_7pt(x1s, x2s, &local_models);
            models->reserve(models->size() + distance(local_models.begin(), local_models.end()));
            for (const Eigen::Matrix3d &F : local_models) {
                models->emplace_back(F, cam1, cam2);
            }
        }
    }
}

double RDFundamentalEstimator::score_model(const ProjectiveImagePair &F_cam_pair, size_t *inlier_count) const {
    return compute_tangent_sampson_msac_score(F_cam_pair.F, x1, x2, F_cam_pair.camera1, F_cam_pair.camera2,
                                              opt.max_error * opt.max_error, inlier_count);
}

void RDFundamentalEstimator::refine_model(ProjectiveImagePair *F_cam_pair) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;

    refine_rd_fundamental(x1, x2, F_cam_pair, bundle_opt);
}

void SharedRDFundamentalEstimator::generate_models(std::vector<ProjectiveImagePair> *models) {
    sampler.generate_sample(&sample);

    // The standard 10pt solver
    if (rd_vals.empty()) {
        for (size_t k = 0; k < sample_sz; ++k) {
            x1s[k] = x1[sample[k]].homogeneous();
            x2s[k] = x2[sample[k]].homogeneous();
        }
        relpose_kFk_9pt(x1s, x2s, models);
        return;
    }

    //  solver with list of def vals
    for (double k_param : rd_vals) {
        Camera cam1 = Camera("DIVISION", std::vector<double>{1.0, 1.0, 0.0, 0.0, k_param}, -1, -1);
        Camera cam2 = Camera("DIVISION", std::vector<double>{1.0, 1.0, 0.0, 0.0, k_param}, -1, -1);
        for (size_t k = 0; k < sample_sz; ++k) {
            cam1.unproject(x1[sample[k]], &x1s[k]);
            cam2.unproject(x2[sample[k]], &x2s[k]);
        }

        std::vector<Eigen::Matrix3d> local_models;
        relpose_7pt(x1s, x2s, &local_models);
        models->reserve(models->size() + distance(local_models.begin(), local_models.end()));
        for (const Eigen::Matrix3d &F : local_models) {
            models->emplace_back(F, cam1, cam2);
        }
    }
}

double SharedRDFundamentalEstimator::score_model(const ProjectiveImagePair &F_cam_pair, size_t *inlier_count) const {
    return compute_tangent_sampson_msac_score(F_cam_pair.F, x1, x2, F_cam_pair.camera1, F_cam_pair.camera2,
                                              opt.max_error * opt.max_error, inlier_count);
}

void SharedRDFundamentalEstimator::refine_model(ProjectiveImagePair *F_cam_pair) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;

    refine_shared_rd_fundamental(x1, x2, F_cam_pair, bundle_opt);
}
} // namespace poselib
