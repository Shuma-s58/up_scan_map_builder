"""
scan_filter.py

問題4: inf ビームの処理と range フィルタリング。

slam_toolbox の挙動に合わせ:
  - range < min_range          → 破棄
  - range が inf / nan         → max_range に置換
  - range > max_range          → max_range にクリップ
  置換後に is_hit フラグを付与して返す。
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from sensor_msgs.msg import LaserScan


def prepare_ranges(
    scan: LaserScan,
    min_range: float,
    max_range: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    LaserScan メッセージからビームごとの (range, angle, is_hit) を返す。

    Returns:
        ranges  : float32 ndarray, inf/nan は max_range に置換済み
        angles  : float32 ndarray, 各ビームの角度 [rad]（センサーフレーム基準）
        is_hit  : bool ndarray, True → 終端を occupied として記録してよいビーム
    """
    ranges_raw = np.array(scan.ranges, dtype=np.float32)

    n = len(ranges_raw)
    angles = (
        scan.angle_min
        + np.arange(n, dtype=np.float32) * scan.angle_increment
    )

    # inf / nan を max_range に置換（問題4の核心）
    ranges = np.where(
        np.isfinite(ranges_raw),
        ranges_raw,
        max_range,
    )

    # max_range 超はクリップ
    ranges = np.clip(ranges, 0.0, max_range)

    # is_hit: 元の計測値が有限かつ max_range 未満のビームのみ occupied に記録
    is_hit = np.isfinite(ranges_raw) & (ranges_raw < max_range) & (ranges_raw >= min_range)

    # min_range 未満は完全に除外するためフラグを立てる
    valid = ranges >= min_range
    ranges = ranges[valid]
    angles = angles[valid]
    is_hit = is_hit[valid]

    return ranges, angles, is_hit


def sensor_to_world(
    sensor_wx: float,
    sensor_wy: float,
    sensor_yaw: float,
    ranges: np.ndarray,
    angles: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    センサーフレームのビームをワールド座標の計測点に変換する。

    Args:
        sensor_wx, sensor_wy: センサー原点のワールド座標 [m]
        sensor_yaw:           センサーの向き（ワールド基準）[rad]
        ranges:               各ビームの距離 [m]
        angles:               センサーフレームでの角度 [rad]

    Returns:
        hit_xs, hit_ys: 計測点のワールド座標配列 [m]
    """
    world_angles = angles + sensor_yaw
    hit_xs = sensor_wx + ranges * np.cos(world_angles)
    hit_ys = sensor_wy + ranges * np.sin(world_angles)
    return hit_xs, hit_ys
