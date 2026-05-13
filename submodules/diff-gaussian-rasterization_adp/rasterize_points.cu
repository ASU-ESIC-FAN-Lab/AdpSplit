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

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include <fstream>
#include <string>
#include <functional>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

std::function<int*(size_t N)> resizeIntFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return t.contiguous().data_ptr<int>();
    };
    return lambda;
}

std::function<float*(size_t N)> resizeFloatFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return t.contiguous().data_ptr<float>();
    };
    return lambda;
}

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
	const int dominant_rank)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHAFFELS, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, int_opts);
  torch::Tensor domIdx       = (dominant_rank >= 1) ? torch::full({H * W}, -1, int_opts) : torch::empty({0}, int_opts);
  torch::Tensor domIdx_rank2 = (dominant_rank >= 2) ? torch::full({H * W}, -1, int_opts) : torch::empty({0}, int_opts);
  torch::Tensor domIdx_rank3 = (dominant_rank >= 3) ? torch::full({H * W}, -1, int_opts) : torch::empty({0}, int_opts);
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  torch::Tensor sampleBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  std::function<char*(size_t)> sampleFunc = resizeFunctional(sampleBuffer);

  int rendered = 0;
  int num_buckets = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }

	  int* dominant_idx_ptr       = (dominant_rank >= 1) ? domIdx.contiguous().data<int>()       : nullptr;
	  int* dominant_idx_rank2_ptr = (dominant_rank >= 2) ? domIdx_rank2.contiguous().data<int>() : nullptr;
	  int* dominant_idx_rank3_ptr = (dominant_rank >= 3) ? domIdx_rank3.contiguous().data<int>() : nullptr;

	  auto tup = CudaRasterizer::Rasterizer::forward_adpsplit(
	    geomFunc,
		binningFunc,
		imgFunc,
		sampleFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		dc.contiguous().data_ptr<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
        mult,
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		dominant_idx_ptr,
		radii.contiguous().data<int>(),
		debug,
		dominant_rank,
		dominant_idx_rank2_ptr,
		dominant_idx_rank3_ptr);

		rendered = std::get<0>(tup);
		num_buckets = std::get<1>(tup);
  }
  return std::make_tuple(rendered, num_buckets, out_color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, domIdx, domIdx_rank2, domIdx_rank3);
}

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
    const uint64_t max_obs)
{
    const int N_err = pix_y.size(0);
    torch::Tensor out_b = torch::empty({(long long)max_obs}, pix_y.options());
    torch::Tensor out_y = torch::empty({(long long)max_obs}, pix_y.options());
    torch::Tensor out_x = torch::empty({(long long)max_obs}, pix_y.options());

	uint64_t count = 0;
	if(N_err != 0)
	{
		count = CudaRasterizer::Rasterizer::collect_obs(
			pix_y.contiguous().data_ptr<int>(),
			pix_x.contiguous().data_ptr<int>(), N_err,
			tile_gauss.contiguous().data_ptr<int>(),
			tile_start.contiguous().data_ptr<int>(),
			proj_xy.contiguous().data_ptr<float>(),
			conic_abc.contiguous().data_ptr<float>(),
			opacities.contiguous().data_ptr<float>(),
			n_tiles_x,
			out_b.data_ptr<int>(), out_y.data_ptr<int>(), out_x.data_ptr<int>(),
			max_obs);
	}
    return std::make_tuple(
        out_b.slice(0, 0, (long long)count),
        out_y.slice(0, 0, (long long)count),
        out_x.slice(0, 0, (long long)count),
        count);
}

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
    const torch::Tensor& mmap)
{
	if (mu_3d.ndimension() != 2 || mu_3d.size(1) != 3) {
		AT_ERROR("means3D must have dimensions (num_points, 3)");
	}

    const int S  = mu_3d.size(0);
	const int H = image_height;
	const int W = image_width;

	auto int_opts = mu_3d.options().dtype(torch::kInt32);

    torch::Device device(torch::kCUDA);
    torch::TensorOptions options(torch::kByte);
    torch::Tensor geomBuf = torch::empty({0}, options.device(device));
    torch::Tensor sortBuf = torch::empty({0}, options.device(device));
    torch::Tensor pixBuf  = torch::empty({0}, options.device(device));
    torch::Tensor outBuf_b = torch::empty({0}, int_opts.device(device));
    torch::Tensor outBuf_y = torch::empty({0}, int_opts.device(device));
    torch::Tensor outBuf_x = torch::empty({0}, int_opts.device(device));
	std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuf);
	std::function<char*(size_t)> sortFunc = resizeFunctional(sortBuf);
	std::function<char*(size_t)> pixFunc = resizeFunctional(pixBuf);
	std::function<int*(size_t)> outFunc_b = resizeIntFunctional(outBuf_b);
	std::function<int*(size_t)> outFunc_y = resizeIntFunctional(outBuf_y);
	std::function<int*(size_t)> outFunc_x = resizeIntFunctional(outBuf_x);

	uint64_t count = 0;
	if(S != 0)
	{
		count = CudaRasterizer::Rasterizer::project_and_collect_obs(
			geomFunc,
			sortFunc,
			pixFunc,
			outFunc_b,
			outFunc_y,
			outFunc_x,
			S, W, H,
			mu_3d.contiguous().data_ptr<float>(),
			scales.contiguous().data_ptr<float>(),
			rotations.contiguous().data_ptr<float>(),
			opacities.contiguous().data_ptr<float>(),
			viewmatrix.contiguous().data_ptr<float>(),
			projmatrix.contiguous().data_ptr<float>(),
			mult,
			tan_fovx, tan_fovy,
			mmap.contiguous().data_ptr<float>());
	}
    return std::make_tuple(
        outBuf_b.slice(0, 0, (long long)count),
        outBuf_y.slice(0, 0, (long long)count),
        outBuf_x.slice(0, 0, (long long)count),
        count);
}
