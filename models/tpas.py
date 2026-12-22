"""
tpas.py -- Topology-Preserving Anisotropic Scanning (TPAS)

Generates adaptive, data-driven scan paths that follow the local crack
orientation instead of fixed serpentine orders.

How it works on the LL subband (32x32 = 1024 pixels):
  1. Build the orientation field (theta, coherence) from the input image
     with a 2x2 structure tensor; if no external field is given, fall back
     to the current features
  2. Take the four canonical serpentine orders (horizontal, vertical, main
     diagonal, anti-diagonal) as anchors
  3. Turn each anchor into an adaptive path: at each step the next pixel is
     the unvisited 8-neighbour that lies at most tau_win steps ahead on the
     anchor, has coherence >= tau_coh, and maximizes the orientation
     alignment score. If no candidate qualifies, the path falls back to the
     next unvisited anchor pixel, so every pixel is visited exactly once.
  4. Each path is a sequence of pixel indices for selective_scan_fn together
     with per-step direction codes (1=right, 2=left, 3=up, 4=down, 0=jump).

Why this helps:
  - fixed scanning: pixels across a crack get separated in the scan sequence
    -> SSM state decay severs the connection
  - TPAS: paths bend along the crack -> adjacent crack pixels stay adjacent
    in the scan sequence -> the SSM maintains spatial continuity
"""

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# 高斯核缓存: image_orientation_field 每次调用都建核太浪费
_ORIENT_KERNEL_CACHE = {}


def image_orientation_field(img, sigma=2.0):
    """
    稳定 TPAS 信号源: 从原始输入图像(而非学习特征)计算方向场。

    原始输入图像在训练中恒定 → θ/coh 恒定 → 数据驱动且稳定, 路径逐轮一致。

    Input:  img (B, 3, H, W) 原始输入(归一化与否均可, 结构张量只看相对梯度)
    Output: orient (B, 3, H, W) = [cos2θ, sin2θ, coh], 已 detach。
            用 2θ 打包是因为裂缝朝向是"无向"的(θ 与 θ+π 等价),
            cos2θ/sin2θ 在 θ±π 处连续, 插值/量化都不会在 ±π 边界跳变。
    """
    with torch.no_grad():
        B, _, H, W = img.shape
        key = (sigma, img.device, img.dtype)
        if key not in _ORIENT_KERNEL_CACHE:
            ksize = int(4 * sigma + 1) | 1
            xs = torch.arange(ksize, dtype=img.dtype, device=img.device) - ksize // 2
            g = torch.exp(-0.5 * (xs / sigma) ** 2)
            g = g / g.sum()
            _ORIENT_KERNEL_CACHE[key] = (g[:, None] * g[None, :]).view(1, 1, ksize, ksize)
        gk = _ORIENT_KERNEL_CACHE[key]

        gray = img.mean(dim=1, keepdim=True)                       # (B,1,H,W)
        x_pad = F.pad(gray, (1, 1, 1, 1), mode='replicate')
        Gx = (x_pad[:, :, 1:H+1, 2:W+2] - x_pad[:, :, 1:H+1, 0:W]) / 2.0
        Gy = (x_pad[:, :, 2:H+2, 1:W+1] - x_pad[:, :, 0:H, 1:W+1]) / 2.0

        T_xx = F.conv2d(Gx * Gx, gk, padding='same')
        T_xy = F.conv2d(Gx * Gy, gk, padding='same')
        T_yy = F.conv2d(Gy * Gy, gk, padding='same')

        a, b, c = T_xx.squeeze(1), T_xy.squeeze(1), T_yy.squeeze(1)
        trace = a + c
        disc = torch.sqrt(torch.clamp((a - c) ** 2 + 4 * b * b, min=1e-12))
        lambda1 = (trace + disc) / 2.0

        axis = torch.abs(b) < 1e-8
        theta = torch.where(
            axis,
            torch.where(a > c, torch.full_like(a, torch.pi / 2), torch.zeros_like(a)),
            torch.atan2(b, a - lambda1))
        coh = torch.where(trace > 1e-8,
                          disc / torch.clamp(trace, min=1e-8),
                          torch.zeros_like(trace))

        orient = torch.stack([torch.cos(2 * theta), torch.sin(2 * theta), coh], dim=1)
    return orient.detach()


# 自适应路径缓存: 路径只依赖(输入图方向场, 网格, 阈值) → 训练全程可安全缓存
# key = (blake2b(θ,coh), H, W, tau_coh, tau_win) → (orders, inverses, dirs) numpy
_ADAPTIVE_CACHE = {}
_ADAPTIVE_CACHE_MAX = 8192        # Crack500 训练集约 2357 张, 足够放下


def generate_anchored_adaptive_path(theta, coh, anchor_order, H, W,
                                    tau_coh=0.35, tau_win=12,
                                    coh_weight=2.0, cont_weight=1.0):
    """
    ★ 锚定自适应路径: 以一条蛇形锚路径为锚,
      局部沿裂缝方向场 θ 偏离, 阈值门控, 数学上保证全覆盖。

    每步决策(三重回退):
      1) 自适应步: 8 邻域中"未访问 且 在锚路径前方 tau_win 步以内
         且 coh ≥ tau_coh"的候选里, 选方向对齐分最高者(贴缝拐弯)。
         —— coh < tau_coh 的像素不跟(背景不引入路径, "低于阈值不算");
         —— 超出 tau_win 窗口的不跟(偏离锚太远, "大于阈值不算")。
      2) 刚性步: 无合格候选 → 回退到锚路径下一个未访问像素(正常推进)。
      3) 回退目标不相邻 → 记跳步(码 0)。

    性质:
      全覆盖   —— 刚性回退沿锚路径单调推进, 每个像素恰好被访问一次;
      偏离有界 —— 自适应步只在锚路径 ±tau_win 窗口内重排, 不会丢失全局结构;
      稳定     —— 输入场恒定(来自原始图像) → 路径逐轮一致。

    Input:  theta, coh (H, W) numpy; anchor_order: 一条锚路径(list, 长 L)
    Output: (order, inverse, dirs)
    """
    L = H * W
    anchor_order = list(anchor_order)
    pos_in_anchor = np.argsort(np.asarray(anchor_order))   # 原索引 → 锚路径位置
    visited = np.zeros(L, dtype=bool)
    order = []
    inverse = np.full(L, -1, dtype=int)
    dirs = []

    # 8 邻域: 偏移 / 角度 / 方向码(已对齐)
    nb_di = [0, 1, 1, 1, 0, -1, -1, -1]
    nb_dj = [1, 1, 0, -1, -1, -1, 0, 1]
    nb_angle = np.array([0, np.pi/4, np.pi/2, 3*np.pi/4,
                         np.pi, -3*np.pi/4, -np.pi/2, -np.pi/4])
    nb_code = [1, 1, 4, 4, 2, 2, 3, 3]
    delta2k = {(0, 1): 0, (1, 1): 1, (1, 0): 2, (1, -1): 3,
               (0, -1): 4, (-1, -1): 5, (-1, 0): 6, (-1, 1): 7}

    coh_flat = coh.ravel()
    theta_flat = theta.ravel()

    i, j = anchor_order[0] // W, anchor_order[0] % W
    anchor_ptr = 0                       # 锚路径上最小的未访问位置(单调推进)
    for _ in range(L):
        idx = i * W + j
        order.append(idx)
        inverse[idx] = len(order) - 1
        visited[idx] = True
        a_pos = int(pos_in_anchor[idx])

        best_score, best_k = -1.0, -1
        for k in range(8):
            ni, nj = i + nb_di[k], j + nb_dj[k]
            if not (0 <= ni < H and 0 <= nj < W):
                continue
            nidx = ni * W + nj
            if visited[nidx]:
                continue
            # 门控①: 偏离锚窗口(只允许在锚路径前方 tau_win 步内重排)
            if not (0 < pos_in_anchor[nidx] - a_pos <= tau_win):
                continue
            # 门控②: 候选相干性过低(背景) → 不把路径引过去
            if coh_flat[nidx] < tau_coh:
                continue
            align = abs(np.cos(theta_flat[idx] - nb_angle[k]))
            cont = abs(np.cos(theta_flat[nidx] - nb_angle[k]))
            score = (align * (1.0 + coh_weight * coh_flat[nidx])
                     * (1.0 + cont_weight * cont))
            if score > best_score:
                best_score, best_k = score, k

        if best_k >= 0:
            dirs.append(nb_code[best_k])
            i, j = i + nb_di[best_k], j + nb_dj[best_k]
            continue

        # 刚性回退: 锚路径单调推进(全覆盖保证)
        while anchor_ptr < L and visited[anchor_order[anchor_ptr]]:
            anchor_ptr += 1
        if anchor_ptr >= L:
            break
        nidx = anchor_order[anchor_ptr]
        ni, nj = nidx // W, nidx % W
        k = delta2k.get((ni - i, nj - j))
        dirs.append(nb_code[k] if k is not None else 0)   # 不相邻 → 跳步码 0
        i, j = ni, nj

    while len(dirs) < L:
        dirs.append(dirs[-1] if dirs else 1)
    dirs = dirs[:L]
    dirs = [0] + dirs[:-1]              # shift, 与路径起点约定一致
    return tuple(order[:L]), tuple(inverse.tolist()), tuple(dirs)


class TPAS(nn.Module):
    """Topology-Preserving Anisotropic Scanning (TPAS)

    Turns the four canonical serpentine anchor orders into adaptive paths
    that bend along the local crack orientation.
    Structure tensor analysis runs on a 32x32 grid, so the overhead is small.
    """
    def __init__(self, n_directions=4, sigma=1.0, coh_weight=2.0, cont_weight=1.0,
                 tau_coh=0.35, tau_win=12):
        super().__init__()
        self.n_directions = n_directions
        self.coh_weight = coh_weight    # 相干性加权(路径打分用)
        self.cont_weight = cont_weight  # 方向延续加权(路径打分用)
        self.tau_coh = tau_coh          # 门控①: 候选最小相干性
        self.tau_win = tau_win          # 门控②: 偏离锚路径的最大窗口

        # Gaussian kernel for structure tensor smoothing
        ksize = int(4 * sigma + 1) | 1  # ensure odd
        x = torch.arange(ksize, dtype=torch.float32) - ksize // 2
        g = torch.exp(-0.5 * (x / sigma) ** 2)
        g = g / g.sum()
        g2d = g[:, None] * g[None, :]
        self.register_buffer('gauss_kernel', g2d.view(1, 1, ksize, ksize))

    def compute_direction_field(self, x_2d):
        """
        Compute principal direction field from structure tensor analysis.

        Input:  x_2d (B, C, H, W) -- LL subband features
        Output: theta (B, H, W) -- crack direction at each pixel, in radians
                coh   (B, H, W) -- coherence (λ1-λ2)/(λ1+λ2) ∈ [0,1], 供路径打分

        The direction theta points along the crack at each pixel.
        For background pixels (low gradient), theta is unreliable but gets
        overridden by the Gaussian smoothing.
        """
        B, C, H, W = x_2d.shape

        # Step 1: gradient using central finite differences
        # Pad to handle boundaries
        x_pad = F.pad(x_2d.mean(dim=1, keepdim=True), (1, 1, 1, 1), mode='replicate')
        Gx = (x_pad[:, :, 1:H+1, 2:W+2] - x_pad[:, :, 1:H+1, 0:W]) / 2.0   # (B, 1, H, W)
        Gy = (x_pad[:, :, 2:H+2, 1:W+1] - x_pad[:, :, 0:H, 1:W+1]) / 2.0

        # Step 2: structure tensor components
        T_xx = Gx * Gx                                                    # (B, 1, H, W)
        T_xy = Gx * Gy
        T_yy = Gy * Gy

        # Step 3: Gaussian smooth each component (suppresses noise)
        T_xx = F.conv2d(T_xx, self.gauss_kernel, padding='same')
        T_xy = F.conv2d(T_xy, self.gauss_kernel, padding='same')
        T_yy = F.conv2d(T_yy, self.gauss_kernel, padding='same')

        # Step 4: 稳健的 2×2 特征分解（轴对齐边缘处退化保护）
        # For matrix [[a, b], [b, c]]:
        #   λ1 = (trace + disc) / 2, disc = sqrt((a-c)^2 + 4b^2)
        #   次特征向量 v2 = [a-λ1, b] 即裂缝方向(沿边缘、垂直梯度)
        a = T_xx.squeeze(1)   # (B, H, W)
        b = T_xy.squeeze(1)
        c = T_yy.squeeze(1)

        trace = a + c
        discriminant = torch.sqrt(torch.clamp((a - c) ** 2 + 4 * b * b, min=1e-12))
        lambda1 = (trace + discriminant) / 2.0

        # b≈0 且 a>c 时 v2=[a-λ1, b] 退化为零向量 → 轴对齐处理(垂直边缘→竖直裂缝)
        axis = torch.abs(b) < 1e-8
        theta = torch.where(
            axis,
            torch.where(a > c, torch.full_like(a, torch.pi / 2), torch.zeros_like(a)),
            torch.atan2(b, a - lambda1))

        # 相干性 (λ1-λ2)/(λ1+λ2) = disc/trace ∈ [0,1]
        coh = torch.where(trace > 1e-8,
                          discriminant / torch.clamp(trace, min=1e-8),
                          torch.zeros_like(trace))

        return theta, coh

    def _resolve_field(self, x_2d, orient, H, W):
        """
        解析方向场来源, 返回逐样本 (theta, coh), 各 (B, H, W)。

        优先用外部 orient(来自原始输入图像, 训练中恒定 → 不漂移);
        orient 为 None 时退化为从当前特征 x_2d 计算(逐样本, 不再 batch 取均值)。
        """
        if orient is not None:
            o = F.interpolate(orient, size=(H, W), mode='bilinear', align_corners=False)
            cos2, sin2, coh = o[:, 0], o[:, 1], o[:, 2].clamp(0, 1)
            # 插值会缩短 (cos2θ, sin2θ) 向量长度, 重新归一化后再取角
            norm = torch.sqrt(cos2 * cos2 + sin2 * sin2).clamp(min=1e-6)
            theta = torch.atan2(sin2 / norm, cos2 / norm) / 2.0
            return theta, coh
        return self.compute_direction_field(x_2d)   # (B,H,W) 逐样本

    def forward(self, x_2d, hw_shape, orient=None):
        """
        TPAS: 4 条蛇形锚路径全部改造为逐样本自适应路径("会拐弯的扫描")。
          逐样本(每张图走自己的路), 阈值门控(coh < tau_coh 不跟 /
          偏离锚 > tau_win 不跟), 刚性回退保证全覆盖, 方向场来自输入图(恒定)。
          orders/inverses/directions 均为 LongTensor (B, L)。

        Input:
          x_2d:     (B, C, H, W) LL subband features
          hw_shape: (H, W) spatial dimensions
          orient:   (B, 3, H0, W0) 输入图像方向场 [cos2θ,sin2θ,coh], 可为 None
        Output:
          orders:         4 个 (B, L) 扫描索引序列
          inverse_orders: 4 个 (B, L) 逆映射
          directions:     4 个 (B, L) 方向码序列
        """
        H = x_2d.shape[2]
        W = x_2d.shape[3]

        theta, coh = self._resolve_field(x_2d, orient, H, W)      # (B,H,W) 逐样本
        th = theta.detach().cpu().numpy().astype(np.float32)
        co = coh.detach().cpu().numpy().astype(np.float32)
        B_ = th.shape[0]
        device = theta.device

        anchors = anchor_scan_orders((H, W))          # 4 条蛇形锚路径
        per_sample = []
        for b in range(B_):
            key = (hashlib.blake2b(
                np.ascontiguousarray(np.stack([th[b], co[b]])).tobytes(),
                digest_size=8).hexdigest(),
                H, W, self.tau_coh, self.tau_win)
            hit = _ADAPTIVE_CACHE.get(key)
            if hit is None:
                hit = tuple(
                    generate_anchored_adaptive_path(
                        th[b], co[b], anchor, H, W,
                        self.tau_coh, self.tau_win,
                        self.coh_weight, self.cont_weight)
                    for anchor in anchors)
                if len(_ADAPTIVE_CACHE) >= _ADAPTIVE_CACHE_MAX:
                    _ADAPTIVE_CACHE.pop(next(iter(_ADAPTIVE_CACHE)))
                _ADAPTIVE_CACHE[key] = hit
            per_sample.append(hit)

        # 组装成逐样本张量: 4 条路径 × (B, L)
        orders = tuple(torch.as_tensor(
            np.stack([per_sample[b][p][0] for b in range(B_)]),
            dtype=torch.long, device=device) for p in range(len(anchors)))
        inverses = tuple(torch.as_tensor(
            np.stack([per_sample[b][p][1] for b in range(B_)]),
            dtype=torch.long, device=device) for p in range(len(anchors)))
        directions = tuple(torch.as_tensor(
            np.stack([per_sample[b][p][2] for b in range(B_)]),
            dtype=torch.long, device=device) for p in range(len(anchors)))
        return orders, inverses, directions


def anchor_scan_orders(hw_shape):
    """
    四条规范蛇形锚路径(水平蛇形 / 垂直蛇形 / 主对角 / 反对角),
    作为 TPAS 自适应路径的初始化顺序。

    输入: hw_shape: (H, W)
    输出: 4 个长度 L 的索引序列(tuple of int)
    """
    H, W = hw_shape
    idx = np.arange(H * W).reshape(H, W)

    def snake(grid):
        g = grid.copy()
        g[1::2] = g[1::2, ::-1]          # 奇数行反向（蛇形）
        return g.reshape(-1).tolist()

    def diag(grid):
        out = []
        for s in range(H + W - 1):
            for i in range(max(0, s - W + 1), min(H, s + 1)):
                out.append(int(grid[i, s - i]))
        return out

    return (tuple(snake(idx)),
            tuple(snake(idx.T)),
            tuple(diag(idx)),
            tuple(diag(idx[:, ::-1])))
