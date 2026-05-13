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

#ifndef CUDA_RASTERIZER_H_INCLUDED
#define CUDA_RASTERIZER_H_INCLUDED

#include <vector>
#include <functional>

namespace CudaRasterizer
{
	class Rasterizer
	{
	public:

		static std::tuple<int,int> forward_adpsplit(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			std::function<char* (size_t)> sampleBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* dc,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
            const float mult,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_color,
			int* dominant_idx,
			int* radii = nullptr,
			bool debug = false,
			int dominant_rank = 1,
			int* dominant_idx_rank2 = nullptr,
			int* dominant_idx_rank3 = nullptr);

		// Collect (Gaussian, pixel) observations for high-error pixels.
		static uint64_t collect_obs(
			const int* pix_y, const int* pix_x, int N_err,
			const int* tile_gauss, const int* tile_start,
			const float* proj_xy, const float* conic_abc, const float* opacities,
			int n_tiles_x,
			int* out_b, int* out_y, int* out_x, uint64_t max_obs);

		// Fused: project Gaussians → tile list → collect obs from mmap.
		static uint64_t project_and_collect_obs(
			std::function<char*(size_t)> geomBuffer,
			std::function<char*(size_t)> sortBuffer,
			std::function<char*(size_t)> pixBuffer,
			std::function<int*(size_t)>  outBuf_b,
			std::function<int*(size_t)>  outBuf_y,
			std::function<int*(size_t)>  outBuf_x,
			int S, int width, int height,
			const float* mu_3d,
			const float* scales, const float* rots, const float* opacities,
			const float* viewmatrix, const float* projmatrix,
			float mult,
			float tan_fovx, float tan_fovy,
			const float* mmap);

	};
};

#endif