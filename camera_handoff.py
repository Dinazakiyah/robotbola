"""Modul multi-kamera dan camera handoff untuk pelacakan marker ArUco."""

from dataclasses import dataclass
import math
import threading
import time
import cv2
import numpy as np

MARKER_HOLD_SEC = 0.5
HANDOFF_BIAS = 0.12


@dataclass
class MarkerDeteksi:
    cam_index: int
    cam_label: str
    x: float
    y: float
    heading: float
    edge_margin: float
    timestamp: float
    frame_height: int


class _CameraWorker:
    """Membaca frame kamera di thread terpisah agar stream IP tidak menahan loop utama."""

    def __init__(self, src: int | str, cam_label: str) -> None:
        self.src = src
        self.cam_label = cam_label
        self.cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Tidak dapat membuka kamera dengan sumber {src}.")

        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._stop_event = threading.Event()
        self._failed = False

        # Ambil frame pertama agar langsung siap
        ok, first = self.cap.read()
        if ok and first is not None:
            self._latest_frame = first

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            with self._lock:
                self._latest_frame = frame

    def read_latest(self) -> np.ndarray:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    return self._latest_frame.copy()
            time.sleep(0.01)
        raise RuntimeError(f"Gagal membaca frame dari {self.cam_label}.")

    def release(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


def parse_camera_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def parse_offsets(
    raw_offsets: list[str],
    total_cams: int,
    default_offset: tuple[int, int] = (0, 0),
) -> list[tuple[int, int]]:
    parsed: list[tuple[int, int]] = []
    for item in raw_offsets:
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Format offset tidak valid: '{item}' (gunakan dx,dy)")
        parsed.append((int(parts[0].strip()), int(parts[1].strip())))
    while len(parsed) < total_cams:
        parsed.append(default_offset)
    return parsed[:total_cams]


def hitung_edge_margin(cx: float, cy: float, width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    dx = min(cx, max(0.0, width - cx)) / width
    dy = min(cy, max(0.0, height - cy)) / height
    return max(0.0, min(dx, dy))


def pilih_deteksi_handoff(
    detections: list[MarkerDeteksi],
    active_cam_index: int | None,
    last_seen: MarkerDeteksi | None,
    now: float | None = None,
) -> tuple[MarkerDeteksi | None, int | None, str]:
    if now is None:
        now = time.monotonic()

    if detections:
        def skor(det: MarkerDeteksi) -> float:
            nilai = det.edge_margin
            if active_cam_index is not None and det.cam_index == active_cam_index:
                nilai += HANDOFF_BIAS
            return nilai

        terbaik = max(detections, key=skor)
        handoff_info = ""
        if active_cam_index is not None and active_cam_index != terbaik.cam_index:
            handoff_info = f"HANDOFF cam_{active_cam_index + 1:02d} -> {terbaik.cam_label}"
            print(f"[{handoff_info}] ({terbaik.x:.1f}, {terbaik.y:.1f})")
        return terbaik, terbaik.cam_index, handoff_info

    if last_seen is not None and (now - last_seen.timestamp) <= MARKER_HOLD_SEC:
        held = MarkerDeteksi(
            cam_index=last_seen.cam_index,
            cam_label=f"{last_seen.cam_label}(HOLD)",
            x=last_seen.x,
            y=last_seen.y,
            heading=last_seen.heading,
            edge_margin=last_seen.edge_margin,
            timestamp=last_seen.timestamp,
            frame_height=last_seen.frame_height,
        )
        return held, active_cam_index, "HOLD transisi kamera"

    return None, None, ""


class MultiCameraTracker:
    """Mengelola beberapa sumber kamera, deteksi ID 0, dan handoff koordinat global."""

    def __init__(
        self,
        sources: list[int | str],
        offsets: list[tuple[int, int]],
        detector: cv2.aruco.ArucoDetector,
        aruco_module: object,
        rotate: str = "none",
        mirror: bool = False,
    ) -> None:
        self.detector = detector
        self.aruco = aruco_module
        self.rotate = rotate
        self.mirror = mirror
        self.offsets = offsets
        self.workers: list[tuple[int, str, _CameraWorker]] = []
        self.active_cam_index: int | None = None
        self.last_seen_marker: MarkerDeteksi | None = None
        self.last_handoff_text = ""

        for idx, src in enumerate(sources):
            cam_label = f"cam_{idx + 1:02d}"
            print("Membuka kamera:", src)
            try:
                worker = _CameraWorker(src, cam_label)
            except RuntimeError:
                self.release()
                raise
            self.workers.append((idx, cam_label, worker))

    def _transform_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.rotate == "cw90":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == "ccw90":
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif self.rotate == "180":
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    @staticmethod
    def _marker_heading_deg(marker_corners: np.ndarray) -> float:
        top_left, top_right = marker_corners[:2]
        delta_x = float(top_right[0] - top_left[0])
        delta_y = float(top_left[1] - top_right[1])
        return math.degrees(math.atan2(delta_y, delta_x)) % 360

    def step(self) -> tuple[
        np.ndarray,
        tuple[float, float, float, str, int] | None,
        list[tuple[int, str, np.ndarray, list[int]]],
        str,
        list[tuple[int, float, float, float, str, int]],
    ]:
        now = time.monotonic()
        cam_entries: list[tuple[int, str, np.ndarray, list[int]]] = []
        detections: list[MarkerDeteksi] = []
        all_markers: list[tuple[int, float, float, float, str, int]] = []

        for cam_idx, cam_label, worker in self.workers:
            frame = worker.read_latest()
            frame = self._transform_frame(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, marker_ids, _ = self.detector.detectMarkers(gray)
            frame_height, frame_width = frame.shape[:2]
            off_x, off_y = self.offsets[cam_idx]
            ids_found: list[int] = []

            if marker_ids is not None:
                self.aruco.drawDetectedMarkers(frame, corners, marker_ids)
                ids = marker_ids.flatten()
                ids_found = [int(m) for m in ids]

                for index, marker_id in enumerate(ids):
                    mid = int(marker_id)
                    center_x, center_y = corners[index][0].mean(axis=0)
                    heading = self._marker_heading_deg(corners[index][0])
                    gx = float(center_x) + off_x
                    gy = float(center_y) + off_y

                    all_markers.append(
                        (mid, gx, gy, heading, cam_label, frame_height)
                    )

                    if mid == 0:
                        margin = hitung_edge_margin(
                            float(center_x), float(center_y), frame_width, frame_height
                        )
                        detections.append(
                            MarkerDeteksi(
                                cam_index=cam_idx,
                                cam_label=cam_label,
                                x=gx,
                                y=gy,
                                heading=heading,
                                edge_margin=margin,
                                timestamp=now,
                                frame_height=frame_height,
                            )
                        )

            cam_entries.append((cam_idx, cam_label, frame, ids_found))

        chosen_det, self.active_cam_index, handoff_msg = pilih_deteksi_handoff(
            detections, self.active_cam_index, self.last_seen_marker, now
        )
        if detections:
            self.last_seen_marker = chosen_det
        if handoff_msg.startswith("HANDOFF"):
            self.last_handoff_text = handoff_msg

        combined_frame = np.hstack([item[2] for item in cam_entries])
        marker_zero: tuple[float, float, float, str, int] | None = None
        if chosen_det is not None:
            marker_zero = (
                chosen_det.x,
                chosen_det.y,
                chosen_det.heading,
                chosen_det.cam_label,
                chosen_det.frame_height,
            )

        return combined_frame, marker_zero, cam_entries, handoff_msg, all_markers

    def release(self) -> None:
        for _, _, worker in self.workers:
            worker.release()
        self.workers.clear()