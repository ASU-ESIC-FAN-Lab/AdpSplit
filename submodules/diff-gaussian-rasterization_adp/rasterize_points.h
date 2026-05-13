/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>
	
std::tuple<int, int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA_AdpSplit(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& dc,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
    const float mult,
	const bool prefiltered,
	const bool debug,
	const int dominant_rank);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, uint64_t>
CollectObsCUDA(
    const torch::Tensor& pix_y,
    const torch::Tensor& pix_x,
    const torch::Tensor& tile_gauss,
    const torch::Tensor& tile_start,
    const torch::Tensor& proj_xy,
    const torch::Tensor& conic_abc,
    const torch::Tensor& opacities,
    const int      n_tiles_x,
    const uint64_t max_obs);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, uint64_t>
ProjectAndCollectObsCUDA(
    const torch::Tensor& mu_3d,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& opacities,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    float tan_fovx, float tan_fovy,
    int image_width, int image_height, float mult,
    const torch::Tensor& mmap);
