import os
import sys
import glob
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_MAX_POINTS = 100000
DEFAULT_VOXEL_SIZE = None
MIN_INSTANCE_POINTS = 10

try:
    from segmentator import segment_point
    import scipy.spatial as spatial
    SEGMENTATOR_AVAILABLE = True
    print("✓ segmentator 模块加载成功，将使用高质量超点分割")
except (ImportError, Exception) as e:
    print(f"警告: 无法导入 segmentator ({e}), 将使用简化的体素化方法生成超点")
    SEGMENTATOR_AVAILABLE = False


def load_urban_txt(txt_path):
    print(f"  正在加载点云: {txt_path}")
    
    data = np.loadtxt(txt_path, skiprows=1)
    
    xyz = data[:, 0:3].astype(np.float32)
    rgb = data[:, 3:6].astype(np.float32)
    
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    
    sem_label = data[:, -2].astype(np.int64)
    inst_label = data[:, -1].astype(np.int64)
    
    print(f"    点数: {xyz.shape[0]}")
    print(f"    语义类别数: {len(np.unique(sem_label))}")
    print(f"    实例数: {len(np.unique(inst_label))}")
    
    return xyz, rgb, sem_label, inst_label


def generate_superpoints_advanced(xyz, rgb, k_neighbors=10):
    if not SEGMENTATOR_AVAILABLE:
        return voxelize_superpoints(xyz, voxel_size=0.2)
    
    try:
        from sklearn.decomposition import PCA
        from scipy.spatial import cKDTree
        
        tree = cKDTree(xyz)
        normals = np.zeros_like(xyz)
        
        for i in range(len(xyz)):
            _, indices = tree.query(xyz[i], k=min(k_neighbors, len(xyz)))
            neighbors = xyz[indices]
            
            pca = PCA(n_components=3)
            pca.fit(neighbors - neighbors.mean(axis=0))
            normals[i] = pca.components_[-1]
        
        edges = []
        for i in range(len(xyz)):
            _, indices = tree.query(xyz[i], k=min(k_neighbors, len(xyz)))
            for j in indices[1:]:
                edges.append([i, j])
        
        edges = np.array(edges, dtype=np.int64)
        
        vertices_t = torch.from_numpy(xyz.astype(np.float32))
        normals_t = torch.from_numpy(normals.astype(np.float32))
        edges_t = torch.from_numpy(edges)
        
        superpoint = segment_point(vertices_t, normals_t, edges_t)
        
        if isinstance(superpoint, torch.Tensor):
            superpoint = superpoint.numpy()
        
        return superpoint.astype(np.int64)
        
    except Exception as e:
        print(f"    高级超点分割失败 ({e})，使用体素化方法")
        return voxelize_superpoints(xyz, voxel_size=0.2)


def voxelize_superpoints(xyz, voxel_size=0.1):
    xyz_min = xyz.min(axis=0)
    voxel_idx = ((xyz - xyz_min) / voxel_size).astype(np.int32)
    
    max_idx = voxel_idx.max(axis=0) + 1
    voxel_labels = (voxel_idx[:, 0] * max_idx[1] * max_idx[2] + 
                   voxel_idx[:, 1] * max_idx[2] + 
                   voxel_idx[:, 2])
    
    unique_labels, superpoint = np.unique(voxel_labels, return_inverse=True)
    
    return superpoint.astype(np.int64)


def voxel_downsample(xyz, rgb, sem_label, inst_label, voxel_size=None, max_points=None):
    n_points = len(xyz)
    
    if max_points is not None and n_points <= max_points:
        print(f"    点数 {n_points:,} 已小于目标 {max_points:,}，无需降采样")
        return xyz, rgb, sem_label, inst_label
    
    if voxel_size is None and max_points is not None:
        xyz_range = xyz.max(axis=0) - xyz.min(axis=0)
        volume = np.prod(xyz_range)
        voxel_volume = volume / max_points
        voxel_size = voxel_volume ** (1/3)
        
        for _ in range(10):
            test_indices = _get_voxel_sample_indices(xyz, voxel_size)
            current_points = len(test_indices)
            
            if abs(current_points - max_points) / max_points < 0.1:
                break
            
            ratio = (current_points / max_points) ** (1/3)
            voxel_size *= ratio
        
        print(f"    自动计算体素大小: {voxel_size:.4f} m")
    
    sample_indices = _get_voxel_sample_indices(xyz, voxel_size)
    
    xyz_down = xyz[sample_indices]
    rgb_down = rgb[sample_indices]
    sem_label_down = sem_label[sample_indices]
    inst_label_down = inst_label[sample_indices]
    
    return xyz_down, rgb_down, sem_label_down, inst_label_down


def _get_voxel_sample_indices(xyz, voxel_size):
    xyz_min = xyz.min(axis=0)
    voxel_idx = ((xyz - xyz_min) / voxel_size).astype(np.int32)
    
    max_idx = voxel_idx.max(axis=0) + 1
    voxel_ids = (voxel_idx[:, 0] * max_idx[1] * max_idx[2] + 
                 voxel_idx[:, 1] * max_idx[2] + 
                 voxel_idx[:, 2])
    
    unique_voxels = np.unique(voxel_ids)
    sample_indices = []
    
    for voxel_id in unique_voxels:
        mask = voxel_ids == voxel_id
        indices = np.where(mask)[0]
        
        if len(indices) == 1:
            sample_indices.append(indices[0])
        else:
            voxel_points = xyz[indices]
            center = voxel_points.mean(axis=0)
            
            distances = np.linalg.norm(voxel_points - center, axis=1)
            nearest_idx = indices[np.argmin(distances)]
            sample_indices.append(nearest_idx)
    
    return np.array(sample_indices)


def analyze_instance_loss(inst_label_before, inst_label_after, scene_name):
    unique_before = set(np.unique(inst_label_before))
    unique_after = set(np.unique(inst_label_after))
    
    lost_instances = unique_before - unique_after
    
    instance_stats = {}
    for inst_id in unique_after:
        count = np.sum(inst_label_after == inst_id)
        instance_stats[int(inst_id)] = count
    
    if lost_instances:
        print(f"    ⚠️ 丢失 {len(lost_instances)} 个实例: {sorted(lost_instances)[:10]}...")
    
    weak_instances = [k for k, v in instance_stats.items() if v < MIN_INSTANCE_POINTS]
    if weak_instances:
        print(f"    ⚠️ {len(weak_instances)} 个实例点数 < {MIN_INSTANCE_POINTS}")
    
    return lost_instances, instance_stats


def process_scene(txt_path, output_dir, use_simple_sp=None, 
                   max_points=DEFAULT_MAX_POINTS, voxel_size=DEFAULT_VOXEL_SIZE,
                   no_downsample=False):
    scene_name = os.path.splitext(os.path.basename(txt_path))[0]
    output_path = os.path.join(output_dir, f"{scene_name}_refer.pth")
    
    scene_stats = {
        'scene_name': scene_name,
        'original_points': 0,
        'downsampled_points': 0,
        'lost_instances': [],
        'instance_stats': {}
    }
    
    if os.path.exists(output_path):
        print(f"  跳过已存在: {scene_name}")
        return True, scene_stats
    
    try:
        xyz, rgb, sem_label, inst_label = load_urban_txt(txt_path)
        scene_stats['original_points'] = len(xyz)
        
        if not no_downsample and (max_points is not None or voxel_size is not None):
            print(f"  降采样...")
            print(f"    原始点数: {len(xyz):,}")
            
            xyz, rgb, sem_label, inst_label = voxel_downsample(
                xyz, rgb, sem_label, inst_label,
                voxel_size=voxel_size,
                max_points=max_points
            )
            
            print(f"    降采样后: {len(xyz):,} 点")
            scene_stats['downsampled_points'] = len(xyz)
            
            lost_inst, inst_stats = analyze_instance_loss(
                np.array([scene_stats['original_points']]),
                inst_label, scene_name
            )
            scene_stats['instance_stats'] = inst_stats
        else:
            scene_stats['downsampled_points'] = len(xyz)
        
        if use_simple_sp is None:
            use_simple_sp = not SEGMENTATOR_AVAILABLE
        
        if use_simple_sp:
            print(f"  生成超点 (体素化方法)...")
            superpoint = voxelize_superpoints(xyz, voxel_size=0.2)
        else:
            print(f"  生成超点 (高级分割方法)...")
            superpoint = generate_superpoints_advanced(xyz, rgb, k_neighbors=10)
        
        print(f"    超点数: {len(np.unique(superpoint))}")
        
        data = (xyz, rgb, sem_label, inst_label, superpoint)
        torch.save(data, output_path)
        
        file_size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"  保存成功: {output_path} ({file_size_mb:.1f} MB)")
        
        return True, scene_stats
        
    except Exception as e:
        import traceback
        print(f"  处理失败: {scene_name}, 错误: {e}")
        traceback.print_exc()
        return False, scene_stats


def split_train_val(scene_list, train_ratio=0.8, seed=42):
    np.random.seed(seed)
    indices = np.random.permutation(len(scene_list))
    split_idx = int(len(scene_list) * train_ratio)
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_scenes = [scene_list[i] for i in train_indices]
    val_scenes = [scene_list[i] for i in val_indices]
    
    return train_scenes, val_scenes


def generate_refer_json(urbanrefer_json_path, train_scenes, val_scenes, output_dir):
    with open(urbanrefer_json_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    train_data = []
    val_data = []
    
    for item in all_data:
        scene_id = item['scene_id']
        if scene_id in train_scenes:
            train_data.append(item)
        elif scene_id in val_scenes:
            val_data.append(item)
    
    train_json_path = os.path.join(output_dir, 'refer_train.json')
    with open(train_json_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    print(f"训练集引用表达式: {len(train_data)} 条 -> {train_json_path}")
    
    val_json_path = os.path.join(output_dir, 'refer_val.json')
    with open(val_json_path, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
    print(f"验证集引用表达式: {len(val_data)} 条 -> {val_json_path}")


def check_existing_files(train_dir, val_dir, scene_list, train_scenes, val_scenes):
    existing_scenes = set()
    pending_scenes = []
    
    for scene_name in scene_list:
        if scene_name in train_scenes:
            output_dir = train_dir
        else:
            output_dir = val_dir
        
        output_path = os.path.join(output_dir, f"{scene_name}_refer.pth")
        if os.path.exists(output_path):
            existing_scenes.add(scene_name)
        else:
            pending_scenes.append(scene_name)
    
    return existing_scenes, pending_scenes


def parse_args():
    parser = argparse.ArgumentParser(description='UrbanRefer 数据预处理')
    
    parser.add_argument('--input_dir', type=str, default=None,
                        help='输入点云文件目录 (默认: urbanrefer/downsample)')
    parser.add_argument('--input_json', type=str, default=None,
                        help='输入JSON文件路径 (默认: urbanrefer/UrbanRefer_downsample_new.json)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录 (默认: data/urbanrefer_downsample)')
    
    parser.add_argument('--max_points', type=int, default=DEFAULT_MAX_POINTS,
                        help=f'目标最大点数 (默认: {DEFAULT_MAX_POINTS})')
    parser.add_argument('--voxel_size', type=float, default=None,
                        help='体素大小 (默认: 自动计算)')
    parser.add_argument('--no_downsample', action='store_true',
                        help='不进行降采样')
    
    parser.add_argument('--force', action='store_true',
                        help='强制重新处理所有文件（删除已有文件）')
    parser.add_argument('--validate_only', action='store_true',
                        help='仅验证已处理的文件，不进行处理')
    
    return parser.parse_args()


def validate_processed_files(train_dir, val_dir, urbanrefer_json):
    print("\n" + "=" * 60)
    print("验证已处理文件...")
    print("=" * 60)
    
    with open(urbanrefer_json, 'r', encoding='utf-8') as f:
        all_refs = json.load(f)
    
    scene_refs = {}
    for ref in all_refs:
        scene_id = ref['scene_id']
        if scene_id not in scene_refs:
            scene_refs[scene_id] = []
        scene_refs[scene_id].append(ref)
    
    valid_refs = []
    invalid_refs = []
    
    for scene_id, refs in tqdm(scene_refs.items(), desc="验证场景"):
        pth_path = os.path.join(train_dir, f"{scene_id}_refer.pth")
        if not os.path.exists(pth_path):
            pth_path = os.path.join(val_dir, f"{scene_id}_refer.pth")
        
        if not os.path.exists(pth_path):
            for ref in refs:
                invalid_refs.append({
                    'scene_id': scene_id,
                    'object_id': ref['object_id'],
                    'reason': 'scene_not_found'
                })
            continue
        
        try:
            data = torch.load(pth_path)
            inst_label = data[3]
            valid_instances = set(np.unique(inst_label))
            
            for ref in refs:
                obj_id = int(ref['object_id'])
                if obj_id in valid_instances:
                    obj_points = np.sum(inst_label == obj_id)
                    if obj_points >= MIN_INSTANCE_POINTS:
                        valid_refs.append(ref)
                    else:
                        invalid_refs.append({
                            'scene_id': scene_id,
                            'object_id': obj_id,
                            'reason': f'too_few_points ({obj_points})'
                        })
                else:
                    invalid_refs.append({
                        'scene_id': scene_id,
                        'object_id': obj_id,
                        'reason': 'instance_not_found'
                    })
        except Exception as e:
            for ref in refs:
                invalid_refs.append({
                    'scene_id': scene_id,
                    'object_id': ref['object_id'],
                    'reason': f'load_error: {e}'
                })
    
    print(f"\n验证结果:")
    print(f"  ✓ 有效引用: {len(valid_refs)}")
    print(f"  ✗ 无效引用: {len(invalid_refs)}")
    
    if invalid_refs:
        print(f"\n无效引用示例 (前10个):")
        for inv in invalid_refs[:10]:
            print(f"  - {inv['scene_id']}: object_id={inv['object_id']}, reason={inv['reason']}")
    
    return valid_refs, invalid_refs


def main():
    args = parse_args()
    
    print("=" * 60)
    print("UrbanRefer 数据预处理 (支持断点续传 + 降采样)")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if args.input_dir:
        hebinnew_dir = args.input_dir
    else:
        hebinnew_dir = os.path.join(base_dir, 'urbanrefer', 'downsample')
    
    if args.input_json:
        urbanrefer_json = args.input_json
    else:
        urbanrefer_json = os.path.join(base_dir, 'urbanrefer', 'UrbanRefer_downsample_new.json')
    
    if args.output_dir:
        output_base = args.output_dir
    else:
        output_base = os.path.join(base_dir, 'data', 'urbanrefer_downsample')
    
    train_dir = os.path.join(output_base, 'train')
    val_dir = os.path.join(output_base, 'val')
    refer_dir = os.path.join(output_base, 'refer')
    
    print(f"\n【路径配置】")
    print(f"  输入目录: {hebinnew_dir}")
    print(f"  输入JSON: {urbanrefer_json}")
    print(f"  输出目录: {output_base}")
    print(f"\n【降采样配置】")
    print(f"  最大点数: {args.max_points if not args.no_downsample else '不限制'}")
    print(f"  体素大小: {args.voxel_size if args.voxel_size else '自动计算'}")
    print(f"  降采样: {'关闭' if args.no_downsample else '开启'}")
    
    if args.validate_only:
        validate_processed_files(train_dir, val_dir, urbanrefer_json)
        return
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(refer_dir, exist_ok=True)
    
    if args.force:
        print("\n⚠️ 强制模式：删除已有文件...")
        for d in [train_dir, val_dir]:
            for f in glob.glob(os.path.join(d, '*.pth')):
                os.remove(f)
                print(f"  删除: {f}")
    
    txt_files = sorted(glob.glob(os.path.join(hebinnew_dir, '*.txt')))
    print(f"\n找到 {len(txt_files)} 个点云文件")
    
    if len(txt_files) == 0:
        print("错误: 未找到点云文件!")
        return
    
    scene_list = [os.path.splitext(os.path.basename(f))[0] for f in txt_files]
    
    split_path = os.path.join(output_base, 'split_info.json')
    if os.path.exists(split_path) and not args.force:
        print(f"\n✓ 加载已有的场景划分: {split_path}")
        with open(split_path, 'r', encoding='utf-8') as f:
            split_info = json.load(f)
        train_scenes = split_info['train_scenes']
        val_scenes = split_info['val_scenes']
    else:
        print("\n创建新的场景划分...")
        train_scenes, val_scenes = split_train_val(scene_list, train_ratio=0.8)
        split_info = {
            'train_scenes': train_scenes,
            'val_scenes': val_scenes
        }
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)
        print(f"✓ 场景划分已保存: {split_path}")
    
    print(f"训练场景: {len(train_scenes)} 个")
    print(f"验证场景: {len(val_scenes)} 个")
    
    print("\n" + "=" * 60)
    print("检查已处理的文件...")
    print("=" * 60)
    existing_scenes, pending_scenes = check_existing_files(
        train_dir, val_dir, scene_list, train_scenes, val_scenes
    )
    
    print(f"✓ 已处理: {len(existing_scenes)} 个场景")
    print(f"⏳ 待处理: {len(pending_scenes)} 个场景")
    
    if len(existing_scenes) > 0:
        print(f"\n>>> 断点续传: 将跳过已处理的 {len(existing_scenes)} 个场景")
        print(">>> 从未处理的场景继续...")
    
    all_stats = []
    
    if len(pending_scenes) == 0:
        print("\n所有场景已处理完成!")
    else:
        print("\n" + "=" * 60)
        print(f"开始处理剩余的 {len(pending_scenes)} 个场景")
        print("=" * 60)
        
        success_count = 0
        fail_count = 0
        skipped_count = len(existing_scenes)
        
        pending_txt_files = [
            f for f in txt_files 
            if os.path.splitext(os.path.basename(f))[0] in pending_scenes
        ]
        
        for idx, txt_file in enumerate(pending_txt_files, 1):
            scene_name = os.path.splitext(os.path.basename(txt_file))[0]
            
            if scene_name in train_scenes:
                output_dir = train_dir
                split_type = "train"
            else:
                output_dir = val_dir
                split_type = "val"
            
            print(f"\n[{idx}/{len(pending_txt_files)}] 处理场景: {scene_name} ({split_type})")
            print(f"    总进度: {skipped_count + success_count + fail_count + 1}/{len(txt_files)}")
            
            success, stats = process_scene(
                txt_file, output_dir, 
                use_simple_sp=None,
                max_points=args.max_points,
                voxel_size=args.voxel_size,
                no_downsample=args.no_downsample
            )
            
            all_stats.append(stats)
            
            if success:
                success_count += 1
            else:
                fail_count += 1
        
        print("\n" + "=" * 60)
        print("处理统计")
        print("=" * 60)
        print(f"✓ 本次成功: {success_count} 个")
        print(f"✗ 本次失败: {fail_count} 个")
        print(f"⏭  已跳过: {skipped_count} 个")
        print(f"📊 总计: {skipped_count + success_count + fail_count}/{len(txt_files)}")
        
        if all_stats and not args.no_downsample:
            orig_total = sum(s['original_points'] for s in all_stats if s['original_points'] > 0)
            down_total = sum(s['downsampled_points'] for s in all_stats if s['downsampled_points'] > 0)
            if orig_total > 0:
                print(f"\n降采样统计:")
                print(f"  原始总点数: {orig_total:,}")
                print(f"  降采样后: {down_total:,}")
                print(f"  压缩比: {down_total/orig_total*100:.1f}%")
    
    train_json_path = os.path.join(refer_dir, 'refer_train.json')
    val_json_path = os.path.join(refer_dir, 'refer_val.json')
    
    if not os.path.exists(train_json_path) or not os.path.exists(val_json_path) or args.force:
        print("\n" + "=" * 60)
        print("生成引用表达式 JSON 文件...")
        print("=" * 60)
        generate_refer_json(urbanrefer_json, train_scenes, val_scenes, refer_dir)
    else:
        print("\n✓ 引用表达式 JSON 文件已存在，跳过生成")
    
    print("\n" + "=" * 60)
    print("验证处理结果...")
    print("=" * 60)
    valid_refs, invalid_refs = validate_processed_files(train_dir, val_dir, urbanrefer_json)
    
    if invalid_refs:
        valid_refs_path = os.path.join(output_base, 'valid_refs.json')
        with open(valid_refs_path, 'w', encoding='utf-8') as f:
            json.dump(valid_refs, f, indent=2, ensure_ascii=False)
        print(f"\n✓ 有效引用已保存: {valid_refs_path}")
        print(f"  ⚠️ 建议使用此文件替换 refer_train.json 和 refer_val.json 中的无效引用")
    
    print("\n" + "=" * 60)
    print("预处理完成!")
    print("=" * 60)
    print(f"训练数据目录: {train_dir}")
    print(f"验证数据目录: {val_dir}")
    print(f"引用表达式目录: {refer_dir}")
    print(f"场景划分文件: {split_path}")


if __name__ == '__main__':
    main()

