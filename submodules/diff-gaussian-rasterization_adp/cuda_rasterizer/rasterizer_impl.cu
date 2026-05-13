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

#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
    const float mult,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	float4* con_o,
    uint32_t* tiles_touched,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (tiles_touched[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
    // Update unsorted arrays with Gaussian idx for every tile that
    // Gaussian touches
    duplicateToTilesTouched(
        points_xy[idx], con_o[idx], grid, mult,
        idx, off, depths[idx],
        gaussian_keys_unsorted,
        gaussian_values_unsorted);
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
// This is built upon Speedy-Splat — many thanks for their excellent work.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	bool valid_tile = currtile != (uint32_t) -1;

	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			if (valid_tile) 
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1 && valid_tile)
		ranges[currtile].y = L;
}

// for each tile, see how many buckets/warps are needed to store the state
__global__ void perTileBucketCount(int T, uint2* ranges, uint32_t* bucketCount) {
	auto idx = cg::this_grid().thread_rank();
	if (idx >= T)
		return;
	
	uint2 range = ranges[idx];
	int num_splats = range.y - range.x;
	int num_buckets = (num_splats + 31) / 32;
	bucketCount[idx] = (uint32_t) num_buckets;
}

__global__ void duplicateCCWithKeys(
    int S,
    const int*      __restrict__ point_offsets,
    const int*      __restrict__ tiles_touched,
    const float2*   __restrict__ mu_2d,
    const float4*   __restrict__ conic_o,
    const dim3 grid, float mult,
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ vals)
{
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S || tiles_touched[idx] == 0) return;
    uint32_t off = (idx == 0) ? 0 : (uint32_t)point_offsets[idx - 1];
    duplicateToTilesTouched_AdpSplit(mu_2d[idx], conic_o[idx], grid, mult, idx, off, 0.0f, keys, vals);
}

__global__ void identifyTileRangesCC(
    int L,
    const uint64_t* __restrict__ keys_sorted,
    int* __restrict__ tile_start,
    int n_tiles)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;
    uint32_t cur = (uint32_t)(keys_sorted[idx] >> 32);
    if (idx == 0) tile_start[0] = 0;
    if (idx == L - 1)
        for (int t = (int)cur + 1; t <= n_tiles; t++) tile_start[t] = L;
    if (idx > 0) {
        uint32_t prev = (uint32_t)(keys_sorted[idx - 1] >> 32);
        if (prev != cur)
            for (int t = (int)prev + 1; t <= (int)cur; t++) tile_start[t] = idx;
    }
}

__global__ void compactMmapKernel(
    const float* __restrict__ mmap, int HW, int W,
    int* __restrict__ out_y, int* __restrict__ out_x,
    uint64_t* __restrict__ counter)
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= HW || mmap[pid] == 0.0f) return;
    uint64_t idx = atomicAdd((unsigned long long*)counter, 1ULL);
    out_y[idx] = pid / W;
    out_x[idx] = pid % W;
}

__global__ void bincountTilesKernel(
    const int* __restrict__ pix_y, const int* __restrict__ pix_x,
    int N_err, int n_tiles_x, int* __restrict__ err_per_tile)
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= N_err) return;
    atomicAdd(&err_per_tile[(pix_y[pid] / BLOCK_X) * n_tiles_x + (pix_x[pid] / BLOCK_X)], 1);
}

__global__ void maxObsDotKernel(
    const int* __restrict__ err_per_tile, const int* __restrict__ tile_start,
    int n_tiles, uint64_t* __restrict__ max_obs)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    int cnt = err_per_tile[t] * (tile_start[t + 1] - tile_start[t]);
    if (cnt > 0) atomicAdd((unsigned long long*)max_obs, (unsigned long long)cnt);
}

__global__ void collectObsCUDA(
    const int*   __restrict__ pix_y,
    const int*   __restrict__ pix_x,
    const int*   __restrict__ tile_gauss,
    const int*   __restrict__ tile_start,
    const float* __restrict__ proj_xy,
    const float* __restrict__ conic_abc,
    const float* __restrict__ opacities,
    int N_err, int n_tiles_x,
    int*  __restrict__ out_b,
    int*  __restrict__ out_y,
    int*  __restrict__ out_x,
    uint64_t* __restrict__ counter,
    uint64_t  max_obs)
{
	int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= N_err) return;

    int y = pix_y[pid], x = pix_x[pid];
    int tile_id = (y / BLOCK_X) * n_tiles_x + (x / BLOCK_X);
    int start = tile_start[tile_id], end = tile_start[tile_id + 1];
    for (int i = start; i < end; i++) {
        int b    = tile_gauss[i];
        float px = proj_xy[b * 2], py = proj_xy[b * 2 + 1];
        float dx = (float)x + 0.5f - px, dy = (float)y + 0.5f - py;
        float a  = conic_abc[b * 3], bc = conic_abc[b * 3 + 1], c = conic_abc[b * 3 + 2];
        float op = opacities[b];
        if (op * 255.0f < 1.0078f) continue;
        float thresh = 2.0f * logf(op * 255.0f + 1e-7f);
        float q = a * dx * dx + c * dy * dy + 2.0f * bc * dx * dy;
        if (q > thresh) continue;
        uint64_t idx = atomicAdd((unsigned long long*)counter, (unsigned long long)1);
        if (idx < max_obs) { out_b[idx] = b; out_y[idx] = y; out_x[idx] = x; }
    }
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, N, 128);
	int* dummy;
	int* wummy;
	cub::DeviceScan::InclusiveSum(nullptr, img.scan_size, dummy, wummy, N);
	obtain(chunk, img.contrib_scan, img.scan_size, 128);

	obtain(chunk, img.max_contrib, N, 128);
	obtain(chunk, img.pixel_colors, N * NUM_CHAFFELS, 128);
	obtain(chunk, img.bucket_count, N, 128);
	obtain(chunk, img.bucket_offsets, N, 128);
	cub::DeviceScan::InclusiveSum(nullptr, img.bucket_count_scan_size, img.bucket_count, img.bucket_count, N);
	obtain(chunk, img.bucket_count_scanning_space, img.bucket_count_scan_size, 128);

	return img;
}

CudaRasterizer::SampleState CudaRasterizer::SampleState::fromChunk(char *& chunk, size_t C) {
	SampleState sample;
	obtain(chunk, sample.bucket_to_tile, C * BLOCK_SIZE, 128);
	obtain(chunk, sample.T, C * BLOCK_SIZE, 128);
	obtain(chunk, sample.ar, NUM_CHAFFELS * C * BLOCK_SIZE, 128);
	return sample;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
std::tuple<int,int> CudaRasterizer::Rasterizer::forward_adpsplit(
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
	int* radii,
	bool debug,
	int dominant_rank,
	int* dominant_idx_rank2,
	int* dominant_idx_rank3)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHAFFELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		dc,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
        mult,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding dublicated Gaussian indices to be sorted
	// This is built upon Speedy-Splat — many thanks for their excellent work.
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P, mult,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		geomState.conic_opacity,
        geomState.tiles_touched,
		tile_grid)
    CHECK_CUDA(, debug)
	
	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

 	// bucket count
	int num_tiles = tile_grid.x * tile_grid.y;
	perTileBucketCount<<<(num_tiles + 255) / 256, 256>>>(num_tiles, imgState.ranges, imgState.bucket_count);
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(imgState.bucket_count_scanning_space, imgState.bucket_count_scan_size, imgState.bucket_count, imgState.bucket_offsets, num_tiles), debug)
	unsigned int bucket_sum;
	CHECK_CUDA(cudaMemcpy(&bucket_sum, imgState.bucket_offsets + num_tiles - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost), debug);
	// create a state to store. size is number is the total number of buckets * block_size
	size_t sample_chunk_size = required<SampleState>(bucket_sum);
	char* sample_chunkptr = sampleBuffer(sample_chunk_size);
	SampleState sampleState = SampleState::fromChunk(sample_chunkptr, bucket_sum);

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::render_adpsplit(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		imgState.bucket_offsets, sampleState.bucket_to_tile,
		sampleState.T, sampleState.ar,
		width, height,
		geomState.means2D,
		feature_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		imgState.max_contrib,
		imgState.pixel_colors,
		background,
		out_color,
		imgState.contrib_scan,
		imgState.scan_size,
		radii,
		dominant_rank >= 1 ? dominant_idx       : nullptr,
		dominant_rank >= 2 ? dominant_idx_rank2 : nullptr,
		dominant_rank >= 3 ? dominant_idx_rank3 : nullptr), debug)

	return std::make_tuple(num_rendered, bucket_sum);
}


uint64_t CudaRasterizer::Rasterizer::collect_obs(
    const int* pix_y, const int* pix_x, int N_err,
    const int* tile_gauss, const int* tile_start,
    const float* proj_xy, const float* conic_abc, const float* opacities,
    int n_tiles_x,
    int* out_b, int* out_y, int* out_x, uint64_t max_obs)
{
    uint64_t* counter;
    cudaMalloc(&counter, sizeof(uint64_t));
    cudaMemset(counter, 0, sizeof(uint64_t));

	collectObsCUDA<<<(N_err + 255) / 256, 256>>>(
		pix_y, pix_x, tile_gauss, tile_start,
		proj_xy, conic_abc, opacities,
		N_err, n_tiles_x,
		out_b, out_y, out_x, counter, max_obs);
	
    uint64_t h_count = 0;
    cudaMemcpy(&h_count, counter, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(counter);
    return std::min(h_count, max_obs);
}

uint64_t CudaRasterizer::Rasterizer::project_and_collect_obs(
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
    const float* mmap)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);
	int num_tiles = tile_grid.x * tile_grid.y;

    // geomBuffer layout:
    //   mu_2d      | conic_opacity | conic_abc  | tiles_touched | point_offsets | tile_start
	//   S * float2 | S * float4    | S * float3 | S * int       | S * int       | (num_tiles+1) * int
    size_t mu2d_padded = ((size_t)S * sizeof(float2) + 15) & ~(size_t)15;
    char* geom_ptr = geomBuffer(
        mu2d_padded +
        S * sizeof(float4) +
        S * 3 * sizeof(float) +
        S * sizeof(int) * 2 +
        (num_tiles + 1) * sizeof(int));

    float2* mu_2d          = (float2*)geom_ptr;
    float4* conic_opacity  = (float4*)(geom_ptr + mu2d_padded);
    float*  conic_abc_ptr  = (float*)(conic_opacity + S);
    int*    tiles_touched  = (int*)(conic_abc_ptr + S * 3);
    int*    point_offsets  = tiles_touched + S;
    int*    tile_start_ptr = point_offsets + S;

    cudaMemset(mu_2d,         0, S * sizeof(float2));
    cudaMemset(conic_opacity, 0, S * sizeof(float4));
    cudaMemset(tiles_touched, 0, S * sizeof(int));
    cudaMemset(tile_start_ptr,0, (num_tiles + 1) * sizeof(int));

    FORWARD::project(S, mu_3d, scales, rots, opacities, nullptr,
                       viewmatrix, projmatrix,
                       mult, width, height, tan_fovx, tan_fovy, focal_x, focal_y,
                       mu_2d, conic_opacity, tile_grid, tiles_touched);
	
    cudaMemcpy2D(
        conic_abc_ptr, 3 * sizeof(float),
        (const float*)conic_opacity, 4 * sizeof(float),
        3 * sizeof(float), S,
        cudaMemcpyDeviceToDevice);

	size_t tmp_bytes = 0;
	cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, tiles_touched, point_offsets, S);
	char* tmp = pixBuffer(tmp_bytes);
	cub::DeviceScan::InclusiveSum(tmp, tmp_bytes, tiles_touched, point_offsets, S);
	
    int total_tg = 0;
    if (S > 0)
        cudaMemcpy(&total_tg, point_offsets + S - 1, sizeof(int), cudaMemcpyDeviceToHost);
    if (total_tg == 0) return 0;

    char* sort = sortBuffer(total_tg * 2 * (sizeof(uint64_t) + sizeof(uint32_t)));
    uint64_t* keys_unsorted = (uint64_t*)sort;
    uint64_t* keys_sorted   = keys_unsorted + total_tg;
    uint32_t* vals_unsorted = (uint32_t*)(keys_sorted + total_tg);
    uint32_t* vals_sorted   = vals_unsorted + total_tg;

	duplicateCCWithKeys<<<(S + 255) / 256, 256>>>(
		S, point_offsets, tiles_touched, mu_2d, conic_opacity,
		tile_grid, mult, keys_unsorted, vals_unsorted);

	uint32_t bit = 0;
	{ uint32_t n = (uint32_t)num_tiles; while (n >> bit) bit++; }
	size_t tmp_bytes_2 = 0;
	cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes_2,
		keys_unsorted, keys_sorted, vals_unsorted, vals_sorted, total_tg, 0, 32 + bit);
	char* tmp_2 = pixBuffer(tmp_bytes_2);
	cub::DeviceRadixSort::SortPairs(tmp_2, tmp_bytes_2,
		keys_unsorted, keys_sorted, vals_unsorted, vals_sorted, total_tg, 0, 32 + bit);

	if (total_tg > 0)
		identifyTileRangesCC<<<(total_tg + 255) / 256, 256>>>(
			total_tg,
			keys_sorted,
			tile_start_ptr,
			num_tiles);

    // pixBuffer: tmp_pix_y(HW) | tmp_pix_x(HW) | tmp_err_per_tile(num_tiles)
    char* pix = pixBuffer(width * height * 2 * sizeof(int) + num_tiles * sizeof(int));
    int* tmp_pix_y        = (int*)pix;
    int* tmp_pix_x        = tmp_pix_y + width * height;
    int* tmp_err_per_tile = tmp_pix_x + width * height;
    cudaMemset(tmp_err_per_tile, 0, num_tiles * sizeof(int));

    uint64_t* d_n_err;   cudaMalloc(&d_n_err,   sizeof(uint64_t)); cudaMemset(d_n_err,   0, sizeof(uint64_t));
    uint64_t* d_max_obs; cudaMalloc(&d_max_obs, sizeof(uint64_t)); cudaMemset(d_max_obs, 0, sizeof(uint64_t));

	// collect_obs_from_mmap
	compactMmapKernel<<<(width * height + 255) / 256, 256>>>(
		mmap, width * height, width, tmp_pix_y, tmp_pix_x, d_n_err);
	
	uint64_t h_n_err = 0;
	uint64_t h_max_obs = 0;
	cudaMemcpy(&h_n_err, d_n_err, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (h_n_err == 0) return 0;

	bincountTilesKernel<<<((int)h_n_err + 255) / 256, 256>>>(
		tmp_pix_y, tmp_pix_x, (int)h_n_err,
		tile_grid.x, tmp_err_per_tile); 

	maxObsDotKernel<<<(num_tiles + 255) / 256, 256>>>(
		tmp_err_per_tile, tile_start_ptr, num_tiles, d_max_obs);
	
	cudaMemcpy(&h_max_obs, d_max_obs, sizeof(uint64_t), cudaMemcpyDeviceToHost);

    cudaFree(d_n_err);
    cudaFree(d_max_obs);

    int* ob = outBuf_b((size_t)h_max_obs);
    int* oy = outBuf_y((size_t)h_max_obs);
    int* ox = outBuf_x((size_t)h_max_obs);

    return CudaRasterizer::Rasterizer::collect_obs(
        tmp_pix_y, tmp_pix_x, (int)h_n_err,
        (const int*)vals_sorted, tile_start_ptr,
        (const float*)mu_2d, conic_abc_ptr, opacities,
        tile_grid.x,
        ob, oy, ox, h_max_obs);
}
