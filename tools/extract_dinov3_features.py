import os
import sys
import glob
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch_scatter import scatter_mean, scatter_max
from tqdm import tqdm

RENDER_WIDTH = 1280
RENDER_HEIGHT = 960
PATCH_SIZE = 16
EMBED_DIM = 1280
DEPTH_THRESHOLD = 0.10

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

SCHEME_NAMES = ['radiometric', 'structural']

DINOV3_REPO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    'ipdn_ori_sample', 'dinov3-main')

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'ipdnlirsa', 'data', 'dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth')



def load_dinov3_model(model_path, dinov3_repo=None):
    repo = dinov3_repo or DINOV3_REPO_PATH
    if not os.path.exists(repo):
        print(f"错误: dinov3-main 仓库不存在: {repo}")
        print("请指定 --dinov3_repo 参数")
        sys.exit(1)

    sys.path.insert(0, repo)
    from dinov3.hub.backbones import dinov3_vith16plus

    print(f"正在加载 DINOv3 ViT-H/16+ 模型: {model_path}")
    model = dinov3_vith16plus(
        pretrained=True,
        weights=os.path.abspath(model_path),
        check_hash=False,
    )
    model = model.cuda().eval()
    print(f"DINOv3 ViT-H/16+ 模型加载完成! 嵌入维度: {EMBED_DIM}")
    return model



def preprocess_image(image_path):
    image = Image.open(image_path).convert('RGB')
    w, h = image.size

    scale = 518 / max(w, h)
    new_w = int(w * scale) // PATCH_SIZE * PATCH_SIZE
    new_h = int(h * scale) // PATCH_SIZE * PATCH_SIZE
    new_w = max(new_w, PATCH_SIZE)
    new_h = max(new_h, PATCH_SIZE)

    image_resized = image.resize((new_w, new_h))

    image_tensor = torch.from_numpy(np.array(image_resized)).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0).cuda()
    image_tensor = (image_tensor - IMAGENET_MEAN.cuda()) / IMAGENET_STD.cuda()

    return image_tensor, (new_w, new_h)


def extract_dense_features(model, image_tensor, target_h, target_w):
    with torch.inference_mode():
        output_dict = model.forward_features(image_tensor)
        patch_tokens = output_dict["x_norm_patchtokens"]

        B, N, D = patch_tokens.shape
        H_in, W_in = image_tensor.shape[2], image_tensor.shape[3]
        h = H_in // PATCH_SIZE
        w = W_in // PATCH_SIZE

        feat_map = patch_tokens.permute(0, 2, 1).reshape(B, D, h, w)

        dense_feat = F.interpolate(
            feat_map,
            size=(target_h, target_w),
            mode='bilinear',
            align_corners=False
        )

    return dense_feat



def compute_adaptive_fov(xyz, eye, center, img_w, img_h, fill_ratio=0.80):
    view_dir = np.array(center) - np.array(eye)
    dist = np.linalg.norm(view_dir)
    view_dir = view_dir / dist

    up_world = np.array([0, 0, 1])
    if abs(np.dot(view_dir, up_world)) > 0.99:
        up_world = np.array([0, 1, 0])
    right = np.cross(view_dir, up_world)
    right = right / np.linalg.norm(right)
    up = np.cross(right, view_dir)
    up = up / np.linalg.norm(up)

    vecs = xyz - np.array(eye)
    depths = vecs @ view_dir
    valid = depths > 0.1
    if valid.sum() < 10:
        return 60.0

    proj_right = vecs[valid] @ right
    proj_up = vecs[valid] @ up
    d = depths[valid]
    angles_r = np.abs(proj_right / d)
    angles_u = np.abs(proj_up / d)

    aspect = img_w / img_h
    tan_half_h = np.percentile(angles_u, 98)
    tan_half_w = np.percentile(angles_r, 98) / aspect

    tan_half = max(tan_half_h, tan_half_w) / fill_ratio
    fov = np.degrees(2 * np.arctan(tan_half))
    return float(np.clip(fov, 20, 120))


def setup_virtual_cameras(xyz):
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    center = (bbox_min + bbox_max) / 2.0
    extent = bbox_max - bbox_min
    diag = np.linalg.norm(extent)
    dist = diag * 0.8

    cameras = []

    bev_height = center[2] + diag * 0.8
    cameras.append({
        'name': 'bev',
        'eye': [center[0], center[1], bev_height],
        'center': [center[0], center[1], center[2]],
        'up': [0, 1, 0],
    })

    for azimuth_deg in [0, 90]:
        elev = np.radians(45)
        az = np.radians(azimuth_deg)
        dx = dist * np.cos(elev) * np.cos(az)
        dy = dist * np.cos(elev) * np.sin(az)
        dz = dist * np.sin(elev)
        cameras.append({
            'name': f'oblique_{azimuth_deg}',
            'eye': [center[0] + dx, center[1] + dy, center[2] + dz],
            'center': center.tolist(),
            'up': [0, 0, 1],
        })

    for azimuth_deg in [180, 270]:
        elev = np.radians(15)
        az = np.radians(azimuth_deg)
        dx = dist * np.cos(elev) * np.cos(az)
        dy = dist * np.cos(elev) * np.sin(az)
        dz = dist * np.sin(elev)
        cameras.append({
            'name': f'low_{azimuth_deg}',
            'eye': [center[0] + dx, center[1] + dy, center[2] + dz],
            'center': center.tolist(),
            'up': [0, 0, 1],
        })

    return cameras



def build_camera_matrices(camera, fov_deg):
    eye = np.array(camera['eye'])
    center = np.array(camera['center'])
    up_vec = np.array(camera['up'])

    forward = center - eye
    forward = forward / np.linalg.norm(forward)

    if abs(np.dot(forward, up_vec)) > 0.99:
        up_vec = np.array([0, 1, 0]) if abs(forward[1]) < 0.99 else np.array([1, 0, 0])

    right = np.cross(forward, up_vec)
    right = right / np.linalg.norm(right)
    up_cam = np.cross(right, forward)
    up_cam = up_cam / np.linalg.norm(up_cam)

    R_cam = np.stack([right, -up_cam, forward], axis=0)
    t_cam = -R_cam @ eye

    tan_half_fov = np.tan(np.radians(fov_deg / 2))
    aspect = RENDER_WIDTH / RENDER_HEIGHT
    fy = RENDER_HEIGHT / (2.0 * tan_half_fov)
    fx = fy
    cx = RENDER_WIDTH / 2.0
    cy = RENDER_HEIGHT / 2.0

    return R_cam, t_cam, fx, fy, cx, cy


def project_points_with_depth_check(xyz_tensor, R_cam, t_cam,
                                     fx, fy, cx, cy):
    device = xyz_tensor.device
    R = torch.from_numpy(R_cam).float().to(device)
    t = torch.from_numpy(t_cam).float().to(device)

    cam_points = (R @ xyz_tensor.T).T + t

    z = cam_points[:, 2]
    z_safe = z.clone()
    z_safe[z_safe <= 0] = 1e-6

    u = fx * cam_points[:, 0] / z_safe + cx
    v = fy * cam_points[:, 1] / z_safe + cy

    in_bounds = (u >= 0) & (u < RENDER_WIDTH) & (v >= 0) & (v < RENDER_HEIGHT) & (z > 0)

    u_int = u.long().clamp(0, RENDER_WIDTH - 1)
    v_int = v.long().clamp(0, RENDER_HEIGHT - 1)

    zbuffer = torch.full((RENDER_HEIGHT, RENDER_WIDTH), float('inf'), device=device)
    pixel_idx = v_int * RENDER_WIDTH + u_int
    valid_proj = in_bounds.clone()

    flat_zbuffer = zbuffer.reshape(-1)
    for _ in range(3):
        flat_zbuffer.scatter_reduce_(0, pixel_idx[valid_proj],
                                      z[valid_proj], reduce='amin')

    depth_at_pixel = flat_zbuffer[pixel_idx]
    depth_diff = torch.abs(z - depth_at_pixel)
    depth_valid = depth_diff < DEPTH_THRESHOLD

    valid_mask = in_bounds & depth_valid

    u_norm = 2.0 * u / RENDER_WIDTH - 1.0
    v_norm = 2.0 * v / RENDER_HEIGHT - 1.0
    uv_norm = torch.stack([u_norm, v_norm], dim=-1)

    return valid_mask, uv_norm, z


def sample_features(dense_feat, uv_coords, valid_mask):
    valid_indices = torch.where(valid_mask)[0]

    if len(valid_indices) == 0:
        return None, None

    grid = uv_coords[valid_mask].view(1, 1, -1, 2)

    sampled = F.grid_sample(
        dense_feat,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False
    )

    sampled_features = sampled.squeeze(0).squeeze(1).T
    return sampled_features, valid_indices



def process_scene(scene_name, model, views_dir, refer_pth_path,
                  output_path, aggregation='max'):
    print(f"\n{'='*60}")
    print(f"Phase 2 处理场景: {scene_name}")
    print(f"{'='*60}")

    if os.path.exists(output_path):
        print(f"  已存在，跳过: {output_path}")
        return True

    print("  Step 1: 加载 _refer.pth ...")
    data = torch.load(refer_pth_path, map_location='cpu')
    xyz_f32, rgb, sem_label, inst_label, superpoint = data
    xyz = xyz_f32.astype(np.float64)
    N = len(xyz)
    num_sp = int(superpoint.max()) + 1
    print(f"    点数: {N:,}  超点数: {num_sp}")

    xyz_tensor = torch.from_numpy(xyz).float().cuda()
    sp_tensor = torch.from_numpy(superpoint.astype(np.int64)).long().cuda()

    if aggregation == 'max':
        feat_buffer = torch.full((N, EMBED_DIM), float('-inf'), device='cuda')
    else:
        feat_buffer = torch.zeros((N, EMBED_DIM), device='cuda')
    obs_count = torch.zeros(N, device='cuda')

    cameras = setup_virtual_cameras(xyz)

    print(f"  Step 2: 逐视角特征提取 (聚合方式: {aggregation}) ...")
    for scheme in SCHEME_NAMES:
        for cam in cameras:
            img_name = f"{scheme}_{cam['name']}.png"
            img_path = os.path.join(views_dir, img_name)

            if not os.path.exists(img_path):
                continue

            image_tensor, (resized_w, resized_h) = preprocess_image(img_path)
            dense_feat = extract_dense_features(model, image_tensor,
                                                RENDER_HEIGHT, RENDER_WIDTH)

            fov = compute_adaptive_fov(xyz, cam['eye'], cam['center'],
                                       RENDER_WIDTH, RENDER_HEIGHT)
            R_cam, t_cam, fx, fy, cx, cy = build_camera_matrices(cam, fov)

            valid_mask, uv_norm, _ = project_points_with_depth_check(
                xyz_tensor, R_cam, t_cam, fx, fy, cx, cy)

            sampled_feat, valid_indices = sample_features(dense_feat, uv_norm, valid_mask)

            if sampled_feat is None:
                print(f"    {img_name:35s}: 0 点投影")
                continue

            if aggregation == 'max':
                feat_buffer[valid_indices] = torch.max(
                    feat_buffer[valid_indices], sampled_feat)
            else:
                feat_buffer[valid_indices] += sampled_feat
            obs_count[valid_indices] += 1

            covered = int((obs_count > 0).sum())
            print(f"    {img_name:35s}: FOV={fov:.1f}°  "
                  f"投影={len(valid_indices):,}  覆盖={covered:,}/{N:,}")

    print("  Step 3: 特征归一化 ...")
    if aggregation == 'max':
        feat_buffer[feat_buffer == float('-inf')] = 0
    else:
        valid = obs_count > 0
        feat_buffer[valid] = feat_buffer[valid] / obs_count[valid].unsqueeze(-1)

    n_covered = int((obs_count > 0).sum())
    print(f"    覆盖: {n_covered:,}/{N:,} ({100*n_covered/N:.1f}%)")

    print("  Step 4: 聚合到 superpoint ...")
    if aggregation == 'max':
        sp_feat, _ = scatter_max(feat_buffer, sp_tensor, dim=0, dim_size=num_sp)
        sp_feat[sp_feat == float('-inf')] = 0
    else:
        sp_feat = scatter_mean(feat_buffer, sp_tensor, dim=0, dim_size=num_sp)
    sp_feat[torch.isnan(sp_feat)] = 0

    print(f"    输出: {sp_feat.shape}  (期望 [{num_sp}, {EMBED_DIM}])")
    feat_norms = sp_feat.norm(dim=-1)
    n_nonzero = int((feat_norms > 1e-6).sum())
    print(f"    非空超点: {n_nonzero}/{num_sp}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(sp_feat.cpu(), output_path)
    print(f"  保存: {output_path}")
    return True



def find_refer_pth(scene_name, refer_dirs):
    for d in refer_dirs:
        path = os.path.join(d, f"{scene_name}_refer.pth")
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description='Phase 2: DINOv3 特征提取')
    parser.add_argument('--scenes', nargs='+', default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--dinov3_repo', type=str, default=None)
    parser.add_argument('--views_dir', type=str, default=None)
    parser.add_argument('--refer_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--aggregation', type=str, default='max',
                        choices=['max', 'mean'])
    parser.add_argument('--overwrite', action='store_true')

    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project_root = os.path.dirname(base_dir)
    views_base = args.views_dir or os.path.join(base_dir, 'urbanrefer', 'pseudo_color_views')
    output_dir = args.output_dir or os.path.join(base_dir, 'data', 'dino-featv3-h-outdoor')

    if args.refer_dir:
        refer_dirs = [d.strip() for d in args.refer_dir.split(',')]
    else:
        refer_dirs = [
            os.path.join(project_root, 'urbanrefer_downsample', 'train'),
            os.path.join(project_root, 'urbanrefer_downsample', 'val'),
            os.path.join(base_dir, 'urbanrefer', 'train'),
            os.path.join(base_dir, 'urbanrefer', 'val'),
        ]

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Phase 2: DINOv3 ViT-H/16+ 特征提取")
    print("=" * 60)
    print(f"  模型:       {args.model_path}")
    print(f"  dinov3 仓库: {args.dinov3_repo or DINOV3_REPO_PATH}")
    print(f"  渲染图目录: {views_base}")
    print(f"  refer 目录: {refer_dirs}")
    print(f"  输出目录:   {output_dir}")
    print(f"  聚合方式:   {args.aggregation}")

    available_scenes = []
    for d in sorted(glob.glob(os.path.join(views_base, '*'))):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, 'overview.png')):
            available_scenes.append(os.path.basename(d))
    print(f"\n  已渲染场景: {len(available_scenes)}")

    if args.scenes:
        scenes = [s for s in args.scenes if s in available_scenes]
        not_found = [s for s in args.scenes if s not in available_scenes]
        if not_found:
            print(f"  警告: 未找到渲染图: {not_found}")
    elif args.all:
        scenes = available_scenes
    else:
        print("\n  请指定 --scenes 或 --all")
        return

    print(f"  待处理: {len(scenes)} 个场景")

    model = load_dinov3_model(args.model_path, args.dinov3_repo)

    success, fail, skip = 0, 0, 0
    for scene in tqdm(scenes, desc="场景"):
        views_dir = os.path.join(views_base, scene)
        refer_pth = find_refer_pth(scene, refer_dirs)

        if refer_pth is None:
            print(f"\n  跳过 {scene}: 未找到 _refer.pth")
            fail += 1
            continue

        out_path = os.path.join(output_dir, f"{scene}.pth")
        if os.path.exists(out_path) and not args.overwrite:
            skip += 1
            continue

        try:
            ok = process_scene(scene, model, views_dir, refer_pth,
                               out_path, args.aggregation)
            success += 1 if ok else 0
        except Exception as e:
            import traceback
            print(f"\n  处理失败: {scene}")
            traceback.print_exc()
            fail += 1

    print(f"\n{'='*60}")
    print(f"完成: 成功 {success}, 跳过 {skip}, 失败 {fail}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
