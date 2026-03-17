"""
map_builder_node.py

/up_scan + slam_toolbox の map→odom TF を受け取り、
問題 1〜5 を解消した OccupancyGrid を /map_up にパブリッシュするノード。

対応問題まとめ:
  問題1: occupancy_grid.py の Bresenham raycast
  問題2: occupancy_grid.py の 投票フィルタ
  問題3: occupancy_grid.py の 動的グリッド拡張
  問題4: scan_filter.py の inf 置換
  問題5: tf2_ros.Buffer + lookup_transform(timeout) によるスキャン×TF 時刻同期
         + カウンタ蓄積（上書きではなく累積）

NOTE: ROS2 の tf2_ros には MessageFilter が存在しないため、
      tf2_ros.Buffer.lookup_transform の timeout 引数を使って
      TF が揃うまで待機する方式を採用する。
"""

from __future__ import annotations

import math
import threading

import numpy as np
import rclpy
import rclpy.duration
import tf2_ros
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import OccupancyGrid, MapMetaData
from nav_msgs.srv import GetMap
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header
from std_srvs.srv import Empty

from .occupancy_grid import OccupancyGridMap, GridOrigin
from .scan_filter import prepare_ranges, sensor_to_world


def quaternion_to_yaw(q: Quaternion) -> float:
    """クォータニオンから yaw 角を取得する。"""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class UpScanMapBuilderNode(Node):
    """
    /up_scan から地図を構築するカスタムノード。

    設計上の重要点:
    - tf2_ros.Buffer.lookup_transform(timeout) を使い、スキャンの
      タイムスタンプに対応する TF が揃うまで待機する（問題5）。
    - OccupancyGridMap のカウンタは蓄積型で上書きしない（問題5）。
    - 地図パブリッシュはタイマー駆動で scan callback とは分離する。
    - _lock で hit_cnt / pass_cnt への並列アクセスを保護する。
    """

    def __init__(self) -> None:
        super().__init__('up_scan_map_builder')

        # ----------------------------------------------------------------
        # パラメータ宣言
        # ----------------------------------------------------------------
        self.declare_parameter('map_frame',           'map')
        self.declare_parameter('base_frame',          'base_link')
        self.declare_parameter('scan_topic',          '/up_scan')
        self.declare_parameter('map_topic',           '/map_up')
        self.declare_parameter('resolution',          0.05)
        self.declare_parameter('map_size_m',          20.0)
        self.declare_parameter('expand_margin_m',     2.5)
        self.declare_parameter('min_laser_range',     0.1)
        self.declare_parameter('max_laser_range',     20.0)
        self.declare_parameter('min_pass_through',    2)
        self.declare_parameter('occupancy_threshold', 0.1)
        self.declare_parameter('map_update_interval', 5.0)
        self.declare_parameter('tf_tolerance',        0.1)

        p = lambda name: self.get_parameter(name).value
        self.map_frame           = p('map_frame')
        self.base_frame          = p('base_frame')
        self.scan_topic          = p('scan_topic')
        self.map_topic           = p('map_topic')
        self.resolution          = p('resolution')
        self.map_size_m          = p('map_size_m')
        self.expand_margin_m     = p('expand_margin_m')
        self.min_laser_range     = p('min_laser_range')
        self.max_laser_range     = p('max_laser_range')
        self.min_pass_through    = p('min_pass_through')
        self.occupancy_threshold = p('occupancy_threshold')
        self.map_update_interval = p('map_update_interval')
        self.tf_tolerance        = p('tf_tolerance')

        # ----------------------------------------------------------------
        # 地図グリッド（問題1〜3のコアロジック）
        # グリッドは /map の原点が判明してから初期化する。
        # それまでスキャンは受け付けない。
        # ----------------------------------------------------------------
        self._grid = None
        self._grid_initialized = False
        self._lock = threading.Lock()

        # ----------------------------------------------------------------
        # TF バッファ・リスナー
        # ----------------------------------------------------------------
        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # ----------------------------------------------------------------
        # slam_toolbox の /map を購読して原点を取得する
        # slam_toolbox は latched トピックとして /map を配信するため
        # TRANSIENT_LOCAL の QoS で受け取る。
        # ----------------------------------------------------------------
        map_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._low_map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self._low_map_callback,
            map_qos,
        )

        # ----------------------------------------------------------------
        # 問題5: 通常の Subscription + lookup_transform(timeout) で TF 同期
        # ----------------------------------------------------------------
        self._scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self._scan_callback,
            10,
        )

        # ----------------------------------------------------------------
        # パブリッシャー / サービス
        # map_saver_cli は TRANSIENT_LOCAL でサブスクライブするため
        # パブリッシャー側も TRANSIENT_LOCAL に合わせる。
        # ----------------------------------------------------------------
        map_pub_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._map_pub = self.create_publisher(OccupancyGrid, self.map_topic, map_pub_qos)

        self._get_map_srv = self.create_service(
            GetMap, '~/get_map', self._get_map_callback
        )
        self._clear_srv = self.create_service(
            Empty, '~/clear_map', self._clear_map_callback
        )

        # ----------------------------------------------------------------
        # 地図パブリッシュタイマー
        # ----------------------------------------------------------------
        self._map_timer = self.create_timer(
            self.map_update_interval, self._publish_map
        )

        self.get_logger().info(
            f'UpScanMapBuilderNode started. '
            f'scan={self.scan_topic} → map={self.map_topic} '
            f'resolution={self.resolution}m '
            f'min_pass={self.min_pass_through} occ_thresh={self.occupancy_threshold}'
        )

    # ------------------------------------------------------------------
    # /map コールバック：slam_toolbox の原点に合わせてグリッドを初期化
    # ------------------------------------------------------------------

    def _low_map_callback(self, msg: OccupancyGrid) -> None:
        """
        slam_toolbox が配信する /map を受け取り、その原点・解像度に合わせて
        /map_up 用のグリッドを初期化する。

        グリッドの初期化は一度だけ行い、以後は動的拡張で対応する。
        /map の origin は OccupancyGrid.info.origin.position.(x,y) に入っており
        これが slam_toolbox のグリッド左下隅のワールド座標。
        """
        with self._lock:
            if self._grid_initialized:
                return

            ox  = msg.info.origin.position.x
            oy  = msg.info.origin.position.y
            res = msg.info.resolution if msg.info.resolution > 0.0 else self.resolution
            w_m = msg.info.width  * res
            h_m = msg.info.height * res
            init_size = max(w_m, h_m, self.map_size_m)

            self._grid = OccupancyGridMap(
                resolution=res,
                initial_size_m=init_size,
                expand_margin_m=self.expand_margin_m,
                min_pass_through=self.min_pass_through,
                occupancy_threshold=self.occupancy_threshold,
            )
            # /map と同じ左下隅原点を上書き設定する
            self._grid.origin = GridOrigin(x=ox, y=oy)
            cells = max(1, int(init_size / res))
            self._grid.width  = cells
            self._grid.height = cells
            self._grid.hit_cnt  = np.zeros((cells, cells), dtype=np.uint32)
            self._grid.pass_cnt = np.zeros((cells, cells), dtype=np.uint32)

            self._grid_initialized = True

        self.get_logger().info(
            f'/map origin received: ({ox:.3f}, {oy:.3f}) res={res:.4f} '
            f'→ /map_up grid initialized ({cells}x{cells} cells)'
        )

    # ------------------------------------------------------------------
    # スキャンコールバック
    # ------------------------------------------------------------------

    def _scan_callback(self, scan: LaserScan) -> None:
        """
        /up_scan の各スキャンに対して TF を取得し地図を更新する。
        グリッドが初期化されるまで（/map 受信前）スキャンを捨てる。
        """
        if not self._grid_initialized:
            self.get_logger().info(
                'Waiting for /map to initialize grid origin...',
                throttle_duration_sec=5.0,
            )
            return

        stamp      = scan.header.stamp
        scan_frame = scan.header.frame_id

        try:
            tf_sensor_to_map: TransformStamped = self._tf_buffer.lookup_transform(
                self.map_frame,
                scan_frame,
                stamp,
                timeout=rclpy.duration.Duration(seconds=self.tf_tolerance),
            )
        except tf2_ros.LookupException as e:
            self.get_logger().warn(f'TF LookupException: {e}', throttle_duration_sec=5.0)
            return
        except tf2_ros.ConnectivityException as e:
            self.get_logger().warn(f'TF ConnectivityException: {e}', throttle_duration_sec=5.0)
            return
        except tf2_ros.ExtrapolationException as e:
            self.get_logger().warn(f'TF ExtrapolationException: {e}', throttle_duration_sec=5.0)
            return

        t = tf_sensor_to_map.transform.translation
        r = tf_sensor_to_map.transform.rotation
        sensor_wx  = t.x
        sensor_wy  = t.y
        sensor_yaw = quaternion_to_yaw(r)

        ranges, angles, is_hit = prepare_ranges(
            scan,
            min_range=self.min_laser_range,
            max_range=self.max_laser_range,
        )

        if len(ranges) == 0:
            return

        hit_xs, hit_ys = sensor_to_world(
            sensor_wx, sensor_wy, sensor_yaw, ranges, angles
        )

        with self._lock:
            for hx, hy, hit in zip(hit_xs, hit_ys, is_hit):
                self._grid.update(
                    sensor_wx, sensor_wy,
                    float(hx), float(hy),
                    bool(hit),
                )

    # ------------------------------------------------------------------
    # タイマーコールバック: 地図パブリッシュ
    # ------------------------------------------------------------------

    def _publish_map(self) -> None:
        """タイマー周期で OccupancyGrid をパブリッシュする。"""
        msg = self._build_map_msg()
        if msg is not None:
            self._map_pub.publish(msg)

    def _build_map_msg(self) -> OccupancyGrid | None:
        with self._lock:
            if not self._grid_initialized:
                return None
            info = self._grid.info
            data = self._grid.get_occupancy_data()

        msg = OccupancyGrid()
        msg.header = Header()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame

        msg.info = MapMetaData()
        msg.info.resolution = info['resolution']
        msg.info.width      = info['width']
        msg.info.height     = info['height']
        msg.info.origin.position.x    = info['origin_x']
        msg.info.origin.position.y    = info['origin_y']
        msg.info.origin.position.z    = 0.0
        msg.info.origin.orientation.w = 1.0

        msg.data = data
        return msg

    # ------------------------------------------------------------------
    # サービスコールバック
    # ------------------------------------------------------------------

    def _get_map_callback(
        self, request: GetMap.Request, response: GetMap.Response
    ) -> GetMap.Response:
        msg = self._build_map_msg()
        if msg is not None:
            response.map = msg
        return response

    def _clear_map_callback(
        self, request: Empty.Request, response: Empty.Response
    ) -> Empty.Response:
        with self._lock:
            self._grid = None
            self._grid_initialized = False
        self.get_logger().info('Map cleared. Waiting for next /map to reinitialize.')
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UpScanMapBuilderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
