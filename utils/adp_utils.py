import math
import torch
import torch.nn.functional as F

import cupy as cp
from cucim.skimage.measure import label as cucim_label

from .loss_utils import l1_loss
import random

from diff_gaussian_rasterization_adp import _C
from utils.general_utils import build_rotation
from utils.graphics_utils import fov2focal
from diff_gaussian_rasterization_adp import GaussianRasterizationSettings, GaussianRasterizerAdpSplit

def sampling_cameras(my_viewpoint_stack, num_cams=10):
    ''' Randomly sample a given number of cameras from the viewpoint stack'''
    num_cams = len(my_viewpoint_stack) if num_cams == -1 else num_cams
    camlist = []
    for _ in range(num_cams):
        loc = random.randint(0, len(my_viewpoint_stack) - 1)
        camlist.append(my_viewpoint_stack.pop(loc))
    
    return camlist

def get_loss(reconstructed_image, original_image):
    l1_loss = torch.mean(torch.abs(reconstructed_image - original_image), 0).detach()
    l1_loss_norm = (l1_loss - torch.min(l1_loss)) / (torch.max(l1_loss) - torch.min(l1_loss))

    return l1_loss_norm

def render_adpsplit(viewpoint_camera, pc, pipe, bg_color:torch.Tensor, mult, scaling_modifier=1.0, override_color=None, dominant_rank=1):
    """
    AdpSplit rendering using SnugBox (Speedy-Splat). Returns dominant_map.
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    # screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points = torch.zeros((pc.get_xyz.shape[0], 4), dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        mult=mult,
        prefiltered=False,
        debug=pipe.debug,
        dominant_rank=dominant_rank,
    )

    rasterizer = GaussianRasterizerAdpSplit(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation


    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            dc, shs = pc.get_features_dc, pc.get_features_rest
    else:
        colors_precomp = override_color

    result = rasterizer(
        means3D=means3D,
        means2D=means2D,
        dc=dc,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)

    rendered_image, radii = result[0], result[1]

    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)

    ret = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
    }
    if dominant_rank >= 1:
        ret["dominant_idx_rank1"] = result[2].view(H, W)
    if dominant_rank >= 2:
        ret["dominant_idx_rank2"] = result[3].view(H, W)
    if dominant_rank >= 3:
        ret["dominant_idx_rank3"] = result[4].view(H, W)
    return ret



###########################################
# Graphic utils
###########################################
def _axis_world(ec, er, std, tz_star, fx_cam, fy_cam, cam_right, cam_down, max_sigma_p):
    """
    Unproject a PCA axis to a world-space 1-sigma vector.
    """
    wc_raw = ec * std * tz_star / fx_cam
    wr_raw = er * std * tz_star / fy_cam
    wc = wc_raw.sign() * torch.minimum(wc_raw.abs(), max_sigma_p * ec.abs())
    wr = wr_raw.sign() * torch.minimum(wr_raw.abs(), max_sigma_p * er.abs())
    return cam_right * wc.unsqueeze(-1) + cam_down * wr.unsqueeze(-1)


def matrix_to_quaternion(R):
    """
    Convert rotation matrices to quaternions (w, x, y, z)
    """
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    n = R.shape[0]

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = torch.zeros(n, 4, device=R.device, dtype=R.dtype)

    # Case 1: trace > 0
    s1 = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2.0  # s = 4w
    q1 = torch.stack([
        0.25 * s1,
        (R[:, 2, 1] - R[:, 1, 2]) / s1,
        (R[:, 0, 2] - R[:, 2, 0]) / s1,
        (R[:, 1, 0] - R[:, 0, 1]) / s1,
    ], dim=-1)

    # Case 2: R[0,0] is max diagonal
    s2 = torch.sqrt(torch.clamp(1.0 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], min=1e-10)) * 2.0
    q2 = torch.stack([
        (R[:, 2, 1] - R[:, 1, 2]) / s2,
        0.25 * s2,
        (R[:, 0, 1] + R[:, 1, 0]) / s2,
        (R[:, 0, 2] + R[:, 2, 0]) / s2,
    ], dim=-1)

    # Case 3: R[1,1] is max diagonal
    s3 = torch.sqrt(torch.clamp(1.0 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2], min=1e-10)) * 2.0
    q3 = torch.stack([
        (R[:, 0, 2] - R[:, 2, 0]) / s3,
        (R[:, 0, 1] + R[:, 1, 0]) / s3,
        0.25 * s3,
        (R[:, 1, 2] + R[:, 2, 1]) / s3,
    ], dim=-1)

    # Case 4: R[2,2] is max diagonal
    s4 = torch.sqrt(torch.clamp(1.0 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1], min=1e-10)) * 2.0
    q4 = torch.stack([
        (R[:, 1, 0] - R[:, 0, 1]) / s4,
        (R[:, 0, 2] + R[:, 2, 0]) / s4,
        (R[:, 1, 2] + R[:, 2, 1]) / s4,
        0.25 * s4,
    ], dim=-1)

    c1 = trace > 0
    c2 = (~c1) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    c3 = (~c1) & (~c2) & (R[:, 1, 1] > R[:, 2, 2])
    c4 = (~c1) & (~c2) & (~c3)

    q[c1] = q1[c1]
    q[c2] = q2[c2]
    q[c3] = q3[c3]
    q[c4] = q4[c4]

    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return q.reshape(*batch_shape, 4)



###########################################
# AdpSplit functions
###########################################
@torch.no_grad
def compute_errormap_adpsplit(camlist, gaussians, pipe, bg, args):
    """
    Render and calculate error maps for camlist, 
    using standard 3DGS rendering with a tighter AABB.
    """
    metric_maps_list = []
    _rank_maps_per_view = [[] for _ in range(args.dominant_rank)]
    l1_loss_norm_maps_list = []

    for view in range(len(camlist)):
        my_viewpoint_cam = camlist[view]
        render_pkg = render_adpsplit(my_viewpoint_cam, gaussians, pipe, bg, args.mult, dominant_rank=args.dominant_rank)
        render_image = render_pkg["render"]

        gt_image = my_viewpoint_cam.original_image.cuda()
        l1_loss_norm = get_loss(render_image, gt_image)

        metric_map = (l1_loss_norm > args.loss_thresh).int()

        H = int(my_viewpoint_cam.image_height)
        W = int(my_viewpoint_cam.image_width)

        for r in range(args.dominant_rank):
            _rank_maps_per_view[r].append(render_pkg[f"dominant_idx_rank{r+1}"])

        mask_hw = metric_map.view(H, W)
        metric_maps_list.append(mask_hw)
        l1_loss_norm_maps_list.append(l1_loss_norm)

    # Stack (H,W) tensors into (V, H, W) per rank
    dominant_idx_maps_list = [torch.stack(per_view) for per_view in _rank_maps_per_view]
    return metric_maps_list, dominant_idx_maps_list, camlist, l1_loss_norm_maps_list

@torch.no_grad
def compute_cc_per_gaussian(gaussians, split_indices, metric_maps, l1_norm_maps, sampled_cams, args,
                            dominant_idx_maps_list=None, compute_dom_cc_maps=False):
    """
    Find 8-connected components (pixel cluster) with the same view, gaussian, and error levels.
    Dominant gaussian filtered cc maps (dom_cc_maps) are additionally returned if compute_dom_cc_maps=True given.
    """
    N = gaussians.get_xyz.shape[0]
    S = split_indices.shape[0]
    V = len(metric_maps)
    device = split_indices.device

    if S == 0 or V == 0:
        return None

    min_px = max(1, args.minimum_pixels)
    error_erosion = args.error_erode
    l_levels = args.l_levels
    l_thresh = args.loss_thresh

    cc_gids_parts = []
    cc_data_parts = []
    dom_cc_maps   = [None] * V
    n_obs_sv = torch.zeros(S, V, dtype=torch.long, device=device)  # per-split and per-view n_obs

    opacities_s = gaussians.get_opacity[split_indices].squeeze(-1)  # (S,)
    mu_3d_s     = gaussians.get_xyz[split_indices]  # (S, 3)
    scales_s    = gaussians.get_scaling[split_indices]  # (S, 3)
    rots_s      = gaussians.get_rotation[split_indices]  # (S, 4)

    for v, (cam, mmap, emap) in enumerate(zip(sampled_cams, metric_maps, l1_norm_maps)):
        # step 0. Suppress noisy errors
        if error_erosion > 0:
            ks = 2 * error_erosion + 1
            mmap_f = mmap.float().to(device).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            eroded = -F.max_pool2d(-mmap_f, kernel_size=ks, stride=1, padding=error_erosion)
            mmap = (eroded.squeeze() > 0.5).to(mmap.device)
            if not mmap.any():
                continue

        H = int(cam.image_height)
        W = int(cam.image_width)

        # step 1. Project split candidates and collect error pixels intersecting them
        obs_b_v, obs_y_v, obs_x_v, n_obs_v = _C.project_and_collect_obs(
            mu_3d_s, scales_s.contiguous(), rots_s.contiguous(), opacities_s,
            cam.world_view_transform.contiguous(),
            cam.full_proj_transform.contiguous(),
            math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5),
            W, H, args.mult,
            mmap.float().to(device).view(-1).contiguous())

        # ### Print max obs per gaussian, max pixel intersections
        # counts_per_b   = torch.bincount(obs_b_v, minlength=S)
        # pixel_key      = obs_y_v * W + obs_x_v
        # counts_per_pix = torch.bincount(pixel_key, minlength=H * W)
        # print(f'[CC dbg] view={v}  n_obs_v={n_obs_v}'
        #       f'  max_obs/gaussian={counts_per_b.max().item()}'
        #       f'  max_intersections/pixel={counts_per_pix.max().item()}')

        if n_obs_v == 0:
            continue

        obs_b_v = obs_b_v.long()
        obs_y_v = obs_y_v.long()
        obs_x_v = obs_x_v.long()

        # dominant gaussian filter
        if dominant_idx_maps_list is not None:
            b_idx = split_indices[obs_b_v]   # (n_obs_v,)
            dominant_mask = torch.zeros(obs_b_v.shape[0], dtype=torch.bool, device=device)
            for dom_map in dominant_idx_maps_list:
                dominant_mask |= dom_map[v][obs_y_v, obs_x_v] == b_idx
            obs_b_v = obs_b_v[dominant_mask]
            obs_y_v = obs_y_v[dominant_mask]
            obs_x_v = obs_x_v[dominant_mask]
            if obs_b_v.shape[0] == 0:
                continue

        # Update n_obs after filtering
        n_obs = obs_b_v.shape[0]

        # step 2. CC detection via cucim_label
        # Assign each observation to an error level (0 ... l_levels-1)
        step   = (1.0 - l_thresh) / l_levels
        obs_l1 = emap[obs_y_v, obs_x_v]  # (n_obs,)
        obs_level = ((obs_l1 - l_thresh) / step).long().clamp(0, l_levels - 1)

        # Per-Gaussian bounding boxes
        y_min_s = torch.full((S,),  H, dtype=torch.long, device=device)
        y_max_s = torch.full((S,), -1, dtype=torch.long, device=device)
        x_min_s = torch.full((S,),  W, dtype=torch.long, device=device)
        x_max_s = torch.full((S,), -1, dtype=torch.long, device=device)
        y_min_s.scatter_reduce_(0, obs_b_v, obs_y_v, reduce='amin', include_self=True)
        y_max_s.scatter_reduce_(0, obs_b_v, obs_y_v, reduce='amax', include_self=True)
        x_min_s.scatter_reduce_(0, obs_b_v, obs_x_v, reduce='amin', include_self=True)
        x_max_s.scatter_reduce_(0, obs_b_v, obs_x_v, reduce='amax', include_self=True)

        active_b = (y_max_s >= 0).nonzero(as_tuple=True)[0]   # (S_active,) 
        S_active = active_b.shape[0]

        # Building virtual image:
        # Create a virtual image to decouple overlapping Gaussians, 
        # ensuring error pixels are evaluated against each Gaussian independently
        bb_w = x_max_s[active_b] - x_min_s[active_b] + 1   # (S_active,) bbox width
        bb_h = y_max_s[active_b] - y_min_s[active_b] + 1   # (S_active,) bbox height

        sort_h    = torch.argsort(bb_h, descending=True)
        ab_sorted = active_b[sort_h]
        bw_sorted = bb_w[sort_h]
        bh_sorted = bb_h[sort_h]

        # Computing batch boundaries:
        # One pixel margin between gaussians (bw_sorted + 1),
        # so cucim_label CCs can never span Gaussian boundaries
        cum_band_w  = torch.cat([bw_sorted.new_zeros(1), (bw_sorted + 1).cumsum(0)])  # (S_active+1,)
        vim_batches = []   # list of (batch_start, batch_end, cur_w, cur_h, x_off_b, in_batch)
        b_st = 0
        MAX_VIRT_PIXELS = 60_000_000

        while b_st < S_active:
            cur_h  = int(bh_sorted[b_st].item())
            max_w  = MAX_VIRT_PIXELS // max(cur_h, 1)
            target = cum_band_w[b_st] + max_w
            b_en   = int(torch.searchsorted(cum_band_w, target, right=True).item()) - 1
            b_en   = max(b_en, b_st + 1)
            cur_w  = int((cum_band_w[b_en] - cum_band_w[b_st]).item())
            ab_b = ab_sorted[b_st:b_en]
            bw_b = bw_sorted[b_st:b_en]
            x_off_b = torch.zeros(S, dtype=torch.long, device=device)
            x_off_b[ab_b] = torch.cat([bw_b.new_zeros(1), (bw_b + 1).cumsum(0)[:-1]])
            in_batch = torch.zeros(S, dtype=torch.bool, device=device)
            in_batch[ab_b] = True
            vim_batches.append((b_st, b_en, cur_w, cur_h, x_off_b, in_batch))
            b_st   = b_en

        # Assign CC labels to observations
        obs_cc_label = torch.zeros(n_obs, dtype=torch.long, device=device)
        global_cc_offset = 0   # 0 = unassigned; actual labels start at 1

        for lv in range(l_levels):
            lv_indices = (obs_level == lv).nonzero(as_tuple=True)[0]
            if lv_indices.shape[0] == 0:
                continue
            obs_b_lv = obs_b_v[lv_indices]   # (n_obs_lv,)
            obs_y_lv = obs_y_v[lv_indices]
            obs_x_lv = obs_x_v[lv_indices]
            cc_label_lv = torch.zeros(lv_indices.shape[0], dtype=torch.long, device=device)

            for (batch_start, batch_end, cur_w, cur_h, x_off_b, in_batch) in vim_batches:
                obs_mask_lv = in_batch[obs_b_lv]
                if not obs_mask_lv.any():
                    continue

                obs_b_b = obs_b_lv[obs_mask_lv]
                obs_y_b = obs_y_lv[obs_mask_lv]
                obs_x_b = obs_x_lv[obs_mask_lv]

                virt_y_b = (obs_y_b - y_min_s[obs_b_b]).long()
                virt_x_b = x_off_b[obs_b_b] + (obs_x_b - x_min_s[obs_b_b]).long()

                vim_b = torch.zeros(cur_h, cur_w, dtype=torch.int32, device=device)
                vim_b[virt_y_b, virt_x_b] = 1
                labeled_cp_b = cucim_label(cp.asarray(vim_b.contiguous()), connectivity=2, background=0)
                labeled_b = torch.from_dlpack(labeled_cp_b).long()

                cc_label_lv[obs_mask_lv] = labeled_b[virt_y_b, virt_x_b] + global_cc_offset
                global_cc_offset += int(labeled_b.max().item())

                del vim_b, labeled_b, labeled_cp_b

            obs_cc_label[lv_indices] = cc_label_lv

        # For debug visualization. Label 0 = "no CC"
        if compute_dom_cc_maps:
            cc_map_v = torch.zeros(H, W, dtype=torch.long, device=device)
            cc_map_v[obs_y_v, obs_x_v] = obs_cc_label
            dom_cc_maps[v] = cc_map_v

        # step 3. Compute CC statistics: 
        # CC center, areas, stds, eigen vectors, center color
        n_cc = global_cc_offset + 1

        b_of_cc = torch.zeros(n_cc, dtype=torch.long, device=device)
        b_of_cc.scatter_(0, obs_cc_label, obs_b_v)
        level_of_cc = torch.zeros(n_cc, dtype=torch.long, device=device)
        level_of_cc.scatter_(0, obs_cc_label, obs_level)

        # CC statistics
        areas   = torch.bincount(obs_cc_label, minlength=n_cc)
        areas_f = areas.float().clamp(min=1)

        valid = areas >= min_px
        if not valid.any():
            continue

        scat_add = lambda vals: torch.zeros(n_cc, dtype=torch.float32, device=device).scatter_add_(0, obs_cc_label, vals)
        obs_x_f, obs_y_f = obs_x_v.float(), obs_y_v.float()
        cx, cy   = scat_add(obs_x_f) / areas_f, scat_add(obs_y_f) / areas_f
        dev_col  = obs_x_f - cx[obs_cc_label]
        dev_row  = obs_y_f - cy[obs_cc_label]
        var_col  = scat_add(dev_col ** 2)      / areas_f
        var_row  = scat_add(dev_row ** 2)      / areas_f
        cov_cr   = scat_add(dev_col * dev_row) / areas_f

        half_tr = (var_col + var_row) * 0.5
        disc2   = (((var_col - var_row) * 0.5) ** 2 + cov_cr ** 2).sqrt()
        std1    = (half_tr + disc2).clamp(min=0.25).sqrt()  # ensure std >= 0.5 px
        std2    = (half_tr - disc2).clamp(min=0.25).sqrt()

        e1c = cov_cr.clone()
        e1r = half_tr + disc2 - var_col
        e1n = (e1c ** 2 + e1r ** 2).sqrt()
        safe = e1n >= 1e-6
        e1c = torch.where(safe, e1c / e1n.clamp(min=1e-6), (var_col >= var_row).float())
        e1r = torch.where(safe, e1r / e1n.clamp(min=1e-6), (var_col <  var_row).float())

        # GT color at CC center
        gt_flat_v  = cam.original_image.cuda().permute(1, 2, 0).reshape(H * W, 3)
        center_rgb = gt_flat_v[cy.round().long().clamp(0, H-1) * W + cx.round().long().clamp(0, W-1)]

        b_valid  = b_of_cc[valid]
        view_col = torch.full((valid.sum().item(),), float(v), device=device)
        cc_data_v = torch.cat([
            torch.stack([cx[valid], cy[valid], view_col, areas[valid].float(),
                         std1[valid], std2[valid], e1c[valid], e1r[valid]], dim=1),
            center_rgb[valid],
            level_of_cc[valid].float().unsqueeze(1),
        ], dim=1)

        cc_gids_parts.append(split_indices[b_valid])
        cc_data_parts.append(cc_data_v)

        n_obs_sv[:, v].scatter_add_(0, b_valid, torch.ones_like(b_valid))

    if not cc_gids_parts:
        return None

    cc_gauss_ids = torch.cat(cc_gids_parts)
    cc_data_out  = torch.cat(cc_data_parts)

    max_k = n_obs_sv.max(dim=1).values
    counts = torch.zeros(N, dtype=torch.long, device=device)
    counts[split_indices] = max_k

    cc_info = {
        "max_cc_over_views": counts,
        "cc_gauss_ids": cc_gauss_ids,
        "cc_data": cc_data_out,
        "dom_cc_maps": dom_cc_maps,
    }
    return cc_info

def _merge_cc_candidates(b_s, mu_child, var_child, rgb_child,
                         dist_thresh=2.0, color_thresh=0.15, K_cap=9, chunk_size=256):
    device   = b_s.device
    M        = b_s.shape[0]
    unique_bs, counts = torch.unique_consecutive(b_s, return_counts=True)
    b_active = unique_bs.shape[0]

    child_off = torch.zeros(b_active + 1, dtype=torch.long, device=device)
    child_off[1:] = counts.cumsum(0)

    var_child_inv = torch.linalg.inv(var_child.double()).float()

    out_mu, out_var, out_rgb, out_axes, out_extents, out_n_cl = [], [], [], [], [], []

    for b_start in range(0, b_active, chunk_size):
        b_end    = min(b_start + chunk_size, b_active)
        c_b      = b_end - b_start
        c_counts = counts[b_start:b_end]
        c_max_K  = int(c_counts.max().item())

        c_s = int(child_off[b_start].item())
        c_e = int(child_off[b_end].item())
        c_M = c_e - c_s

        c_off         = child_off[b_start:b_end + 1] - c_s  # (c_b+1,)
        c_child_start = c_off[:-1].unsqueeze(1)  # (c_b, 1)

        c_mu      = mu_child[c_s:c_e]
        c_var     = var_child[c_s:c_e]
        c_rgb     = rgb_child[c_s:c_e]
        c_var_inv = var_child_inv[c_s:c_e]

        # Pairwise Mahalanobis + color distances within each parent
        ii, jj     = torch.triu_indices(c_max_K, c_max_K, offset=1, device=device)
        valid_pair = jj.unsqueeze(0) < c_counts.unsqueeze(1)
        pi = (ii.unsqueeze(0) + c_child_start)[valid_pair]
        pj = (jj.unsqueeze(0) + c_child_start)[valid_pair]

        d       = c_mu[pi] - c_mu[pj]
        mahal_i = torch.sqrt(torch.clamp(
            (torch.bmm(d.unsqueeze(1), c_var_inv[pi]).squeeze(1) * d).sum(-1), min=0.0))
        mahal_j = torch.sqrt(torch.clamp(
            (torch.bmm(d.unsqueeze(1), c_var_inv[pj]).squeeze(1) * d).sum(-1), min=0.0))
        can_merge = (((mahal_i + mahal_j) <= dist_thresh) &
                     ((c_rgb[pi] - c_rgb[pj]).abs().max(-1).values <= color_thresh))

        # Cluster assignment via parallel connected-components
        child_mask = torch.arange(c_max_K, device=device).unsqueeze(0) < c_counts.unsqueeze(1)
        cid = torch.where(child_mask,
                          torch.arange(c_max_K, device=device).unsqueeze(0).expand(c_b, -1),
                          c_max_K)
        if can_merge.any():
            b_of_p   = torch.searchsorted(c_off[1:], pi, right=True)
            local_pi = pi - c_off[b_of_p]
            local_pj = pj - c_off[b_of_p]
            flat_i = b_of_p[can_merge] * c_max_K + local_pi[can_merge]
            flat_j = b_of_p[can_merge] * c_max_K + local_pj[can_merge]
            cid_flat = cid.reshape(-1)
            # Update cid to the minimum among neighbors
            for _ in range(c_max_K):
                min_ij = torch.minimum(cid_flat[flat_i], cid_flat[flat_j])
                new_flat = cid_flat.clone()
                new_flat.scatter_reduce_(0, flat_i, min_ij, reduce='amin', include_self=True)
                new_flat.scatter_reduce_(0, flat_j, min_ij, reduce='amin', include_self=True)
                if new_flat.equal(cid_flat):
                    break
                cid_flat = new_flat
            cid = cid_flat.view(c_b, c_max_K)

        is_root   = child_mask & (cid == torch.arange(c_max_K, device=device).unsqueeze(0))
        root_rank = is_root.long().cumsum(dim=1) - 1
        c_n_cl    = is_root.long().sum(dim=1)
        cid = torch.where(child_mask,
                          torch.gather(root_rank, 1, cid.clamp(min=0, max=c_max_K - 1)),
                          torch.full_like(cid, -1))

        c_cl_off    = torch.zeros(c_b + 1, dtype=torch.long, device=device)
        c_cl_off[1:] = c_n_cl.cumsum(0)
        c_total_cl  = int(c_cl_off[-1].item())

        all_k_loc = torch.arange(c_M, device=device)
        par_of_k  = torch.searchsorted(c_off[1:], all_k_loc, right=True)
        c_gcid    = cid[par_of_k, all_k_loc - c_off[par_of_k]] + c_cl_off[par_of_k]

        # Compute merged child's parameters
        c_gcid3   = c_gcid.unsqueeze(1).expand(-1, 3)
        c_cl_cnts = torch.bincount(c_gcid, minlength=c_total_cl).float()
        mu_cl  = torch.zeros(c_total_cl, 3, device=device).scatter_add_(0, c_gcid3, c_mu)  / c_cl_cnts.unsqueeze(1)
        rgb_cl = torch.zeros(c_total_cl, 3, device=device).scatter_add_(0, c_gcid3, c_rgb) / c_cl_cnts.unsqueeze(1)
        d_cl      = c_mu - mu_cl[c_gcid]
        c_gcid33  = c_gcid.view(-1, 1, 1).expand(-1, 3, 3)
        mean_cov  = (torch.zeros(c_total_cl, 3, 3, device=device)
                     .scatter_add_(0, c_gcid33, c_var) / c_cl_cnts.view(-1, 1, 1))
        _, cl_axes   = torch.linalg.eigh(mean_cov.double())
        cl_axes      = cl_axes.float()
        cl_axes_k    = cl_axes[c_gcid]
        sigma_k_proj = (cl_axes_k.mT @ c_var @ cl_axes_k).diagonal(dim1=-2, dim2=-1).clamp(min=0).sqrt()
        disp_proj    = (cl_axes_k.mT @ d_cl.unsqueeze(-1)).squeeze(-1)
        child_reach_sq = (disp_proj.abs() + sigma_k_proj).pow(2)
        cl_extents   = torch.scatter_reduce(
            torch.full((c_total_cl, 3), float('-inf'), device=device),
            0, c_gcid3, child_reach_sq, reduce='amax')
        var_cl = torch.einsum('cij,cj,ckj->cik', cl_axes, cl_extents, cl_axes)

        # Keep K_cap largest clusters per parent
        if K_cap >= 0 and (c_n_cl > K_cap).any():
            cl_size   = cl_extents.sum(-1)
            c_ncl_max = int(c_n_cl.max().item())
            b_per_cl  = torch.repeat_interleave(torch.arange(c_b, device=device), c_n_cl)
            loc_cl    = torch.arange(c_total_cl, device=device) - c_cl_off[b_per_cl]
            size_grid = torch.full((c_b, c_ncl_max), float('-inf'), device=device)
            size_grid[b_per_cl, loc_cl] = cl_size
            sorted_lc = size_grid.argsort(dim=1, descending=True)
            size_rank = torch.zeros(c_b, c_ncl_max, dtype=torch.long, device=device)
            size_rank.scatter_(1, sorted_lc,
                               torch.arange(c_ncl_max, device=device).unsqueeze(0).expand(c_b, -1))
            keep_mask  = size_rank[b_per_cl, loc_cl] < K_cap
            mu_cl      = mu_cl[keep_mask]
            var_cl     = var_cl[keep_mask]
            rgb_cl     = rgb_cl[keep_mask]
            cl_axes    = cl_axes[keep_mask]
            cl_extents = cl_extents[keep_mask]
            c_n_cl     = c_n_cl.clamp(max=K_cap)

        out_mu.append(mu_cl)
        out_var.append(var_cl)
        out_rgb.append(rgb_cl)
        out_axes.append(cl_axes)
        out_extents.append(cl_extents)
        out_n_cl.append(c_n_cl)

    mu_all     = torch.cat(out_mu)
    var_all    = torch.cat(out_var)
    rgb_all    = torch.cat(out_rgb)
    cl_axes    = torch.cat(out_axes)
    cl_extents = torch.cat(out_extents)
    n_cl       = torch.cat(out_n_cl)
    total_out  = int(n_cl.sum().item())

    print(f"[merge_cc] parents={b_active}  CCs_in={M}  "
          f"clusters_out={total_out}  merged={M - total_out}  "
          f"K: min={int(n_cl.min())}  mean={total_out/max(b_active,1):.1f}  max={int(n_cl.max())}")

    sort_idx  = cl_extents.argsort(dim=-1, descending=True)
    eig_vals  = cl_extents.gather(-1, sort_idx).clamp(min=1e-6).sqrt()
    R_all     = cl_axes.gather(-1, sort_idx.unsqueeze(-2).expand_as(cl_axes))
    neg_det   = torch.linalg.det(R_all) < 0
    if neg_det.any():
        R_all = R_all.clone()
        R_all[neg_det, :, 0] *= -1

    return (mu_all, var_all, rgb_all.clamp(0, 1),
            R_all, eig_vals, n_cl, unique_bs)

@torch.no_grad
def compute_adp_children(gaussians, split_indices, metric_maps, sampled_cams, args, dominant_idx_maps_list, cc_info=None):
    """
    Estimate split-child parameters from cc statistics.
    Two children merge when their Mahalanobis sum <= merge_dist_thresh,
    their max-channel RGB distance <= merge_color_thresh,
    and they belong to different views.
    """
    device = split_indices.device
    N = gaussians.get_xyz.shape[0]
    S = split_indices.shape[0]

    merge_dist_thresh  = args.merge_dist_thresh
    merge_color_thresh = args.merge_color_thresh
    merge_K_cap = args.max_child_K

    assert cc_info is not None, "cc_info must not be None"
    max_cc_over_views = cc_info["max_cc_over_views"]
    max_cc_per_batch = max_cc_over_views[split_indices]  # (S,)

    # Global to local idx mapping
    g2l = torch.full((N,), -1, dtype=torch.long, device=device)
    g2l[split_indices] = torch.arange(S, device=device)

    # Count num cameras per batch
    views_per_batch = torch.zeros(S, dtype=torch.long, device=device)
    if dominant_idx_maps_list is None:
        views_per_batch.fill_(1)
    else:
        V = len(metric_maps)
        pair_parts = []
        for v, mmap in enumerate(metric_maps):
            ey, ex = mmap.nonzero(as_tuple=True)
            if ey.shape[0] == 0:
                continue
            for rank_map in dominant_idx_maps_list:
                gidx = rank_map[v][ey, ex].long()
                loc  = g2l[gidx.clamp(min=0)]
                valid = (gidx >= 0) & (loc >= 0)
                if valid.sum() == 0:
                    continue
                pair_parts.append(loc[valid] * V + v)
        if pair_parts:
            all_pairs = torch.cat(pair_parts).unique()
            gb        = all_pairs // V
            views_per_batch.scatter_add_(0, gb, torch.ones_like(gb))

    # zero_K and zero_view masks
    zero_K_mask = max_cc_per_batch < 1
    zero_K_global_mask = torch.zeros(N, dtype=torch.bool, device=device)
    zero_K_global_mask[split_indices[zero_K_mask]] = True

    zero_view_global_mask = torch.zeros(N, dtype=torch.bool, device=device)
    zero_view_global_mask[split_indices[views_per_batch == 0]] = True

    # Filter to split candidates
    adp_mask      = (~zero_K_mask) & (views_per_batch > 0)
    split_indices = split_indices[adp_mask]
    B             = split_indices.shape[0]  # num of split candidates after filtering

    if B == 0:
        return None

    # CC-based child parameter estimation
    cam_fx     = torch.tensor([fov2focal(c.FoVx, c.image_width)  for c in sampled_cams], dtype=torch.float32, device=device)
    cam_fy     = torch.tensor([fov2focal(c.FoVy, c.image_height) for c in sampled_cams], dtype=torch.float32, device=device)
    cam_cx     = torch.tensor([c.image_width  * 0.5 for c in sampled_cams], dtype=torch.float32, device=device)
    cam_cy     = torch.tensor([c.image_height * 0.5 for c in sampled_cams], dtype=torch.float32, device=device)
    cam_R_c2w  = torch.stack([c.world_view_transform[:3, :3] for c in sampled_cams]).cuda()
    cam_center = torch.stack([c.camera_center for c in sampled_cams]).cuda()

    parent_xyz     = gaussians.get_xyz[split_indices]
    parent_scales  = gaussians.get_scaling[split_indices]
    _R             = build_rotation(gaussians.get_rotation[split_indices])
    parent_var     = _R @ torch.diag_embed(parent_scales ** 2) @ _R.transpose(-1, -2)
    parent_cov_inv = torch.linalg.inv(parent_var)

    b_remap = torch.full((S,), -1, dtype=torch.long, device=device)
    b_remap[adp_mask] = torch.arange(B, device=device)

    cc_gauss_ids = cc_info["cc_gauss_ids"]
    old_b = g2l[cc_gauss_ids.clamp(min=0)]
    new_b = b_remap[old_b.clamp(min=0)]
    active_cc_mask = (cc_gauss_ids >= 0) & (old_b >= 0) & (new_b >= 0)
    if not active_cc_mask.any():
        return None

    # cc_data: (M, 12) — cx, cy, view, area, std1, std2, e1c, e1r, r, g, b, level
    cc_data = cc_info["cc_data"]
    cd      = cc_data[active_cc_mask]
    b_cc    = new_b[active_cc_mask]

    # Sort by cc area. Larger CCs will serve as merge seeds in _merge_cc_candidates.
    area_order = torch.argsort(-cd[:, 3])
    b_order    = torch.argsort(b_cc[area_order], stable=True)
    order      = area_order[b_order]
    cd   = cd[order]
    b_cc = b_cc[order]

    cx_cc   = cd[:, 0]
    cy_cc   = cd[:, 1]
    view_cc = cd[:, 2].long()
    std1_cc = cd[:, 4]
    std2_cc = cd[:, 5]
    e1c_cc  = cd[:, 6]
    e1r_cc  = cd[:, 7]

    fx_cam = cam_fx[view_cc]  # (M,)
    fy_cam = cam_fy[view_cc]
    cx_cam = cam_cx[view_cc]
    cy_cam = cam_cy[view_cc]

    R_c2w   = cam_R_c2w[view_cc]
    cam_ctr = cam_center[view_cc]

    ray_cam   = torch.stack([(cx_cc - cx_cam) / fx_cam,
                             (cy_cc - cy_cam) / fy_cam,
                             torch.ones_like(cx_cc)], dim=-1)
    ray_world = (R_c2w @ ray_cam.unsqueeze(-1)).squeeze(-1)
    ray_world = ray_world / ray_world.norm(dim=-1, keepdim=True)

    mu_p      = parent_xyz[b_cc]
    cov_inv_p = parent_cov_inv[b_cc]
    diff      = mu_p - cam_ctr
    cov_inv_d = (cov_inv_p @ ray_world.unsqueeze(-1)).squeeze(-1)
    # t_star: the optimal depth along the ray minimizes 
    # the Mahalanobis distance from ray_world to mu_p
    t_star    = (diff * cov_inv_d).sum(-1) / ((ray_world * cov_inv_d).sum(-1) + 1e-8)
    ray_cam_norm = ray_cam.norm(dim=-1)
    valid_depth = t_star > 0.2 * ray_cam_norm  # view frustum clipping
    
    ### debug log
    n_filtered = int((~valid_depth).sum().item())
    if n_filtered > 0:
        print(f"[depth_filter] {n_filtered}/{valid_depth.shape[0]} CCs filtered (tz <= 0.2)", flush=True)

    if not valid_depth.any():
        return None

    t_star       = t_star[valid_depth]
    ray_cam_norm = ray_cam_norm[valid_depth]
    ray_world    = ray_world[valid_depth]
    cam_ctr      = cam_ctr[valid_depth]
    b_cc         = b_cc[valid_depth]
    R_c2w        = R_c2w[valid_depth]
    fx_cam       = fx_cam[valid_depth]
    fy_cam       = fy_cam[valid_depth]
    e1c_cc       = e1c_cc[valid_depth]
    e1r_cc       = e1r_cc[valid_depth]
    std1_cc      = std1_cc[valid_depth]
    std2_cc      = std2_cc[valid_depth]
    cd           = cd[valid_depth]
    tz_star      = t_star / ray_cam_norm
    mu_child     = cam_ctr + t_star.unsqueeze(-1) * ray_world  # (M, 3)

    max_sigma_p = parent_scales[b_cc].max(dim=-1).values
    cam_right = R_c2w[:, :, 0]
    cam_down  = R_c2w[:, :, 1]
    cam_fwd   = R_c2w[:, :, 2]

    e2c_cc = -e1r_cc
    e2r_cc =  e1c_cc
    a1 = _axis_world(e1c_cc, e1r_cc, std1_cc,
                     tz_star, fx_cam, fy_cam, cam_right, cam_down, max_sigma_p)
    a2 = _axis_world(e2c_cc, e2r_cc, std2_cc,
                     tz_star, fx_cam, fy_cam, cam_right, cam_down, max_sigma_p)

    # Estimate scale and rotation
    s1 = a1.norm(dim=-1)
    s2 = a2.norm(dim=-1)
    s3 = torch.minimum(s2, max_sigma_p)

    # Gram-Schmidt
    u1 = a1 / s1.unsqueeze(-1)
    u2_raw = a2 / s2.unsqueeze(-1)
    u2 = u2_raw - (u2_raw * u1).sum(-1, keepdim=True) * u1
    u2 = u2 / u2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    R_child  = torch.stack([u1, u2, cam_fwd], dim=-1)
    s_child  = torch.stack([s1, s2, s3], dim=-1)
    var_3d_child = R_child @ torch.diag_embed(s_child ** 2) @ R_child.transpose(-1, -2)

    rgb_child = cd[:, 8:11].clamp(0.0, 1.0)  # (M, 3)

    # Multi-view merging
    (mu_out, _, rgb_out, rot_out, scale_out, n_cl, unique_bs) = _merge_cc_candidates(
        b_cc, mu_child, var_3d_child, rgb_child,
        dist_thresh=merge_dist_thresh, color_thresh=merge_color_thresh,
        K_cap=merge_K_cap)
    K_out = torch.zeros(B, dtype=torch.long, device=device)
    K_out.scatter_(0, unique_bs, n_cl)
    rot_q_out = matrix_to_quaternion(rot_out)

    return {
        "mu":             mu_out,
        "zero_view_mask": zero_view_global_mask,
        "zero_K_mask":    zero_K_global_mask,
        "color":          rgb_out,
        "rot":            rot_q_out,
        "scale":          scale_out,
        "K":              K_out,
    }
