"""
occupancy_grid.py

karto_sdk の OccupancyGrid 相当の機能を Python + NumPy で実装する。

対応問題:
  問題1: Bresenham レイキャストによる free space 更新
  問題2: min_pass_through + occupancy_threshold による投票フィルタ
  問題3: 点群がグリッド外に出た際の動的拡張
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass
class GridOrigin:
    """地図原点をワールド座標で保持する（OccupancyGrid.info.origin に対応）。"""
    x: float = 0.0   # [m]
    y: float = 0.0   # [m]


class OccupancyGridMap:
    """
    2 つの uint32 カウンタ配列 (hit_cnt, pass_cnt) を蓄積し、
    パブリッシュ時に 3 値 (-1 / 0 / 100) の OccupancyGrid データを生成する。

    座標系:
        grid[row, col]  →  row = y 方向, col = x 方向
        world(x, y)  →  col = (x - origin.x) / resolution
                         row = (y - origin.y) / resolution
    """

    def __init__(
        self,
        resolution: float = 0.05,
        initial_size_m: float = 20.0,
        expand_margin_m: float = 2.5,
        min_pass_through: int = 2,
        occupancy_threshold: float = 0.1,
    ) -> None:
        self.resolution = resolution
        self.expand_margin_cells = max(1, int(expand_margin_m / resolution))
        self.min_pass_through = min_pass_through
        self.occupancy_threshold = occupancy_threshold

        # 初期グリッドサイズ
        init_cells = max(1, int(initial_size_m / resolution))
        self._allocate(init_cells, init_cells, GridOrigin(
            x=-initial_size_m / 2.0,
            y=-initial_size_m / 2.0,
        ))

    # ------------------------------------------------------------------
    # 内部ユーティリティ
    # ------------------------------------------------------------------

    def _allocate(self, width: int, height: int, origin: GridOrigin) -> None:
        """カウンタ配列を新規確保する（既存データは失われる）。"""
        self.width = width
        self.height = height
        self.origin = origin
        self.hit_cnt  = np.zeros((height, width), dtype=np.uint32)
        self.pass_cnt = np.zeros((height, width), dtype=np.uint32)

    def _world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        """
        ワールド座標 → グリッドインデックス (col, row)。

        nav_msgs/OccupancyGrid の仕様:
            data[0] はグリッドの左下隅（origin.x, origin.y）に対応し、
            row が増えるほど y が増える（ロボット座標系と同じ向き）。
            したがって flipY は不要。

            karto 内部では「画像座標系（y下向き）」で保持するため
            WorldToGrid(flipY=true) を使っているが、ROS の OccupancyGrid
            に変換する際に karto 側が再反転している。
            本実装は直接 OccupancyGrid に書き込むため flipY は行わない。
        """
        col = int((wx - self.origin.x) / self.resolution)
        row = int((wy - self.origin.y) / self.resolution)
        return col, row

    def _in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    # ------------------------------------------------------------------
    # 問題3: 動的グリッド拡張
    # ------------------------------------------------------------------

    def _expand_to_fit_both(
        self,
        col_a: int, row_a: int,
        col_b: int, row_b: int,
    ) -> None:
        """
        2 点 (col_a, row_a) と (col_b, row_b) が両方グリッド内に収まるよう
        1 回だけ拡張する。

        バグ修正（致命的バグ1）:
            旧実装では _expand_to_fit を 2 回呼んでいたため、
            1 回目の拡張で origin が変わった後に 2 回目の拡張が行われ
            1 回目の再計算済み座標が古い origin を前提とした誤値になっていた。
            本実装では 2 点を同時に考慮した拡張量を 1 回で計算・適用する。

        y 軸反転対応:
            _world_to_grid で flipY を適用しているため、
            row が小さい = ワールド y が大きい（上方向）。
            拡張方向の「down/up」はグリッド row 軸基準で定義する。
            - left / right: col 方向（変化なし）
            - down: row の負方向拡張（row < 0 になる点を収める）
            - up:   row の正方向拡張（row >= height になる点を収める）
        """
        cols = [col_a, col_b]
        rows = [row_a, row_b]

        left  = max(0, -min(cols) + self.expand_margin_cells)
        right = max(0, max(cols) - (self.width  - 1) + self.expand_margin_cells)
        down  = max(0, -min(rows) + self.expand_margin_cells)
        up    = max(0, max(rows) - (self.height - 1) + self.expand_margin_cells)

        if left == 0 and right == 0 and down == 0 and up == 0:
            return

        new_width  = self.width  + left + right
        new_height = self.height + down + up

        new_hit  = np.zeros((new_height, new_width), dtype=np.uint32)
        new_pass = np.zeros((new_height, new_width), dtype=np.uint32)

        # 既存データを転写（down 行・left 列だけずらして貼る）
        new_hit [down:down + self.height, left:left + self.width] = self.hit_cnt
        new_pass[down:down + self.height, left:left + self.width] = self.pass_cnt

        # 原点（左下隅）を更新
        # left 列追加 → origin.x が左に移動
        # down 行追加 → origin.y が下に移動（y が小さくなる）
        new_origin = GridOrigin(
            x=self.origin.x - left * self.resolution,
            y=self.origin.y - down * self.resolution,
        )

        self.width  = new_width
        self.height = new_height
        self.origin = new_origin
        self.hit_cnt  = new_hit
        self.pass_cnt = new_pass

    # ------------------------------------------------------------------
    # 問題1: Bresenham レイキャスト + free space 更新
    # ------------------------------------------------------------------

    @staticmethod
    def _bresenham(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """
        Bresenham の直線アルゴリズムで (x0,y0) → (x1,y1) のセル列を返す。
        戻り値: shape=(N, 2) の ndarray (col, row の順)。
        """
        cols, rows = [], []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        cx, cy = x0, y0
        while True:
            cols.append(cx)
            rows.append(cy)
            if cx == x1 and cy == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                cx  += sx
            if e2 < dx:
                err += dx
                cy  += sy
        return np.array(list(zip(cols, rows)), dtype=np.int32)

    def update(
        self,
        sensor_wx: float,
        sensor_wy: float,
        hit_wx: float,
        hit_wy: float,
        is_hit: bool,
    ) -> None:
        """
        1 本のビームを処理してカウンタを更新する。

        Args:
            sensor_wx, sensor_wy: センサー原点のワールド座標 [m]
            hit_wx, hit_wy:       計測点のワールド座標 [m]
            is_hit:               True → 終端セルを occupied としてカウント
                                  False → free space 更新のみ (inf 置換ビーム等)

        修正点:
            致命的バグ1: _expand_to_fit_both で 2 点を 1 回の拡張に統合。
                拡張後に両座標を再計算することで origin ズレを防ぐ。
            致命的バグ3: センサー原点セルを pass_cnt から除外。
                karto の TraceLine は origin→end のパスを走査するため
                origin セル自体はカウントしない。
        """
        # 事前に仮グリッド座標を計算（拡張要否の判断用）
        org_col, org_row = self._world_to_grid(sensor_wx, sensor_wy)
        end_col, end_row = self._world_to_grid(hit_wx,    hit_wy)

        # 致命的バグ1修正: 2 点を同時に収める拡張を 1 回だけ実行
        self._expand_to_fit_both(org_col, org_row, end_col, end_row)

        # 拡張後に正しい座標を再計算（origin が変わっている可能性があるため）
        org_col, org_row = self._world_to_grid(sensor_wx, sensor_wy)
        end_col, end_row = self._world_to_grid(hit_wx,    hit_wy)

        # Bresenham でビーム経路を列挙
        path = self._bresenham(org_col, org_row, end_col, end_row)

        if len(path) == 0:
            return

        # 致命的バグ3修正: センサー原点セル（path[0]）を除外して pass_cnt を更新
        # karto の TraceLine はセンサー位置から計測点へのパスを走査するため
        # センサー自身のセルはカウント対象外
        traverse = path[1:]  # 原点セルを除いた通過セル

        # 範囲内のセルのみ処理
        if len(traverse) > 0:
            valid = (
                (traverse[:, 0] >= 0) & (traverse[:, 0] < self.width) &
                (traverse[:, 1] >= 0) & (traverse[:, 1] < self.height)
            )
            traverse = traverse[valid]
            if len(traverse) > 0:
                # 問題1: 通過セルの pass_cnt をインクリメント
                np.add.at(self.pass_cnt, (traverse[:, 1], traverse[:, 0]), 1)

        # is_hit の場合のみ終端セルの hit_cnt をインクリメント
        if is_hit and self._in_bounds(end_col, end_row):
            self.hit_cnt[end_row, end_col] += 1

    def update_scan(
        self,
        sensor_wx: float,
        sensor_wy: float,
        ranges: np.ndarray,
        angles: np.ndarray,
        min_range: float,
        max_range: float,
    ) -> None:
        """
        1 フレーム分のスキャンを一括処理する。
        ranges は inf 置換済みであること（scan_filter.py で前処理済み）。
        """
        for r, a in zip(ranges, angles):
            # 有効距離チェック
            if r < min_range:
                continue

            # max_range 以上は free space 更新のみ（終端を occupied にしない）
            is_hit = r < max_range
            r_clipped = min(r, max_range - self.resolution)

            hit_wx = sensor_wx + r_clipped * math.cos(a)
            hit_wy = sensor_wy + r_clipped * math.sin(a)

            self.update(sensor_wx, sensor_wy, hit_wx, hit_wy, is_hit)

    # ------------------------------------------------------------------
    # 問題2: 投票フィルタによる 3 値生成
    # ------------------------------------------------------------------

    def get_occupancy_data(self) -> list:
        """
        カウンタから nav_msgs/OccupancyGrid の data フィールド用 int8 リストを生成する。

        状態決定（karto の OccupancyGrid と同一ロジック）:
            pass_cnt < min_pass_through          → -1  (unknown)
            hit_cnt / pass_cnt >= occ_threshold  → 100 (occupied)
            otherwise                            → 0   (free)

        座標系:
            hit_cnt[row, col] の row=0 がワールド y 最小側（origin.y）に対応。
            row-major で flatten すると nav_msgs/OccupancyGrid の仕様通り
            「左下隅から右方向・上方向へ」の順に並ぶ。
            flipY は不要（_world_to_grid 参照）。
        """
        data = np.full((self.height, self.width), -1, dtype=np.int8)

        observed = self.pass_cnt >= self.min_pass_through

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(
                self.pass_cnt > 0,
                self.hit_cnt.astype(np.float32) / self.pass_cnt.astype(np.float32),
                0.0,
            )

        data[observed & (ratio >= self.occupancy_threshold)] = 100
        data[observed & (ratio <  self.occupancy_threshold)] = 0

        return data.flatten().tolist()

    # ------------------------------------------------------------------
    # メタ情報アクセサ
    # ------------------------------------------------------------------

    @property
    def info(self) -> dict:
        """OccupancyGrid.info に対応するメタ情報を返す。"""
        return {
            'width':      self.width,
            'height':     self.height,
            'resolution': self.resolution,
            'origin_x':   self.origin.x,
            'origin_y':   self.origin.y,
        }
