"""Tampilkan video webcam dan deteksi marker ArUco."""

from dataclasses import dataclass
import argparse
import math
import sys
import time
import robotLib as robot
import numpy as np

try:
    import tkinter as tk
except ModuleNotFoundError as error:
    if error.name not in {"tkinter", "_tkinter"}:
        raise
    print(
        "Tkinter tidak tersedia pada Python ini. Jalankan dengan "
        r".\tf_env\Scripts\python.exe .\camAruco.py",
        file=sys.stderr,
    )
    raise SystemExit(1)

try:
    import cv2
except ImportError:
    print(
        "OpenCV belum terpasang. Jalankan: pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(1)


CAMERA_ID = "cam_01"
GLOBAL_OFFSET_X = 0
GLOBAL_OFFSET_Y = 0
MARKER_HOLD_SEC = 0.5
HANDOFF_BIAS = 0.12

ROOM_TARGETS: dict[str, tuple[int, int]] = {
    "Kamar 101": (760, 220),
    "Kamar 102": (760, 460),
    "Nurse Station": (220, 180),
}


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


def parse_camera_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def parse_offsets(raw_offsets: list[str], total_cams: int) -> list[tuple[int, int]]:
    parsed: list[tuple[int, int]] = []
    for item in raw_offsets:
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Format offset tidak valid: '{item}' (gunakan dx,dy)")
        parsed.append((int(parts[0].strip()), int(parts[1].strip())))
    while len(parsed) < total_cams:
        parsed.append((GLOBAL_OFFSET_X, GLOBAL_OFFSET_Y))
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
    now: float,
) -> tuple[MarkerDeteksi | None, int | None, str]:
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


def bottom_left_coordinates(
    x_pixel: float,
    y_pixel: float,
    frame_height: int,
) -> tuple[int, int]:
    """Konversi koordinat gambar OpenCV ke koordinat dengan asal kiri bawah."""
    return round(x_pixel), round(frame_height - 1 - y_pixel)


def marker_heading_degrees(marker_corners: np.ndarray) -> float:
    """Hitung arah sisi atas marker relatif terhadap sumbu X, 0-360 derajat."""
    top_left, top_right = marker_corners[:2]
    delta_x = float(top_right[0] - top_left[0])
    delta_y = float(top_left[1] - top_right[1])
    return math.degrees(math.atan2(delta_y, delta_x)) % 360


def distance_and_angles(
    marker_x: float,
    marker_y: float,
    marker_heading: float,
    target_x: float,
    target_y: float,
) -> tuple[float, float | None, float | None]:
    """Hitung jarak, sudut terkecil, dan selisih sudut berarah ke titik."""
    delta_x = target_x - marker_x
    delta_y = target_y - marker_y
    distance = math.hypot(delta_x, delta_y)
    if distance == 0:
        return distance, None, None

    target_heading = math.degrees(math.atan2(delta_y, delta_x)) % 360
    directed_angle = (target_heading - marker_heading) % 360
    smallest_angle = min(directed_angle, 360 - directed_angle)
    return distance, smallest_angle, directed_angle


def robot_heading_error_degrees(
    marker_heading: float,
    marker_x: float,
    marker_y: float,
    target_x: float,
    target_y: float,
) -> float | None:
    """Return shortest signed turn from robot front to target; positive is left."""
    delta_x = target_x - marker_x
    delta_y = target_y - marker_y
    if delta_x == 0 and delta_y == 0:
        return None

    target_heading = math.degrees(math.atan2(delta_y, delta_x)) % 360
    robot_front_heading = (marker_heading + 270) % 360
    return (target_heading - robot_front_heading + 180) % 360 - 180


def is_forward_angle_aligned(target_from_marker_angle: float) -> bool:
    """Return whether the target lies within the robot's forward angle window."""
    return 260 <= target_from_marker_angle <= 280


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteksi marker ArUco dari webcam atau IP Webcam."
    )
    parser.add_argument(
        "--camera",
        default="http://10.132.200.40:8080/video",
        help="Indeks webcam (0, 1, ...) atau URL IP Webcam (default: http://10.132.200.40:8080/video).",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help="Daftar kamera tambahan/multi-kamera (indeks atau URL), pisahkan dengan spasi.",
    )
    parser.add_argument(
        "--offsets",
        nargs="*",
        default=[],
        help="Offset koordinat global per kamera dalam format dx,dy (contoh: 0,0 640,0).",
    )
    parser.add_argument(
        "--rotate",
        default="none",
        choices=("none", "cw90", "ccw90", "180"),
        help="Rotasi frame kamera (default: none).",
    )
    parser.add_argument(
        "--dictionary",
        default="DICT_4X4_50",
        choices=(
            "DICT_4X4_50",
            "DICT_4X4_100",
            "DICT_4X4_250",
            "DICT_4X4_1000",
            "DICT_5X5_50",
            "DICT_5X5_100",
            "DICT_5X5_250",
            "DICT_5X5_1000",
            "DICT_6X6_50",
            "DICT_6X6_100",
            "DICT_6X6_250",
            "DICT_6X6_1000",
            "DICT_7X7_50",
            "DICT_7X7_100",
            "DICT_7X7_250",
            "DICT_7X7_1000",
            "DICT_ARUCO_ORIGINAL",
        ),
        help="Jenis dictionary ArUco (default: DICT_4X4_50).",
    )
    return parser.parse_args()


def main() -> int:
    print("Mulai deteksi marker ArUco. Tekan 'q' untuk keluar.")
    print("Parse args:", sys.argv[1:])
    args = parse_args()
    print("get atribute dictionary aruco:", args.dictionary)
    aruco = getattr(cv2, "aruco", None)
    if aruco is None or not hasattr(aruco, "ArucoDetector"):
        print(
            "Modul ArUco tidak tersedia. Pastikan opencv-contrib-python "
            "terpasang dan versinya 4.7 atau lebih baru.",
            file=sys.stderr,
        )
        return 1

    dictionary_id = getattr(aruco, args.dictionary)
    dictionary = aruco.getPredefinedDictionary(dictionary_id)
    detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
    print("dictionary_id:", dictionary_id)

    raw_sources = args.cameras if args.cameras else [args.camera]
    camera_sources = [parse_camera_source(src) for src in raw_sources]
    try:
        cam_offsets = parse_offsets(args.offsets, len(camera_sources))
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 1

    captures: list[tuple[int, str, cv2.VideoCapture]] = []
    for idx, src in enumerate(camera_sources):
        cam_label = CAMERA_ID if idx == 0 else f"cam_{idx + 1:02d}"
        print("Membuka sumber kamera:", src)
        cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)
        if not cap.isOpened():
            for _, _, opened in captures:
                opened.release()
            print(
                f"Tidak dapat membuka kamera dengan sumber {src}.",
                file=sys.stderr,
            )
            return 1
        captures.append((idx, cam_label, cap))

    window_name = "Deteksi ArUco - tekan q untuk keluar"
    click_position: tuple[int, int] | None = None
    alignment_requested = False
    alignment_active = False
    alignment_steps = 0
    approach_active = False
    approach_steps = 0
    approach_turn_steps = 0
    last_target_distance: float | None = None
    last_turn_direction: str | None = None
    last_seen_marker: MarkerDeteksi | None = None
    active_cam_index: int | None = None
    last_handoff_text = ""
    alignment_status = "Klik kiri pada target atau pilih kamar untuk mengarahkan robot."
    max_alignment_steps = 100
    alignment_tolerance = 5
    max_forward_steps = 100
    stop_distance_px = 50

    controls_open = True

    def close_controls() -> None:
        nonlocal controls_open
        controls_open = False

    try:
        control_window = tk.Tk()
    except tk.TclError as error:
        for _, _, cap in captures:
            cap.release()
        print(f"Tidak dapat membuka GUI kontrol: {error}", file=sys.stderr)
        return 1

    control_window.title("Parameter Deteksi ArUco")
    control_window.resizable(False, False)
    control_window.protocol("WM_DELETE_WINDOW", close_controls)
    tk.Label(
        control_window,
        text="Perubahan parameter berlaku langsung saat deteksi berjalan.",
    ).grid(row=0, column=0, padx=10, pady=(10, 4), sticky="w")

    parameter_vars = {
        "max_alignment_steps": tk.IntVar(
            master=control_window, value=max_alignment_steps
        ),
        "alignment_tolerance": tk.IntVar(
            master=control_window, value=alignment_tolerance
        ),
        "max_forward_steps": tk.IntVar(
            master=control_window, value=max_forward_steps
        ),
        "stop_distance_px": tk.IntVar(
            master=control_window, value=stop_distance_px
        ),
    }
    parameter_specs = (
        ("max_alignment_steps", "Maksimum langkah koreksi arah", 0, 1000),
        ("alignment_tolerance", "Toleransi arah (derajat)", 0, 180),
        ("max_forward_steps", "Maksimum langkah maju", 0, 1000),
        ("stop_distance_px", "Jarak berhenti (piksel)", 0, 2000),
    )
    for row, (name, label, minimum, maximum) in enumerate(parameter_specs, start=1):
        tk.Scale(
            control_window,
            label=label,
            from_=minimum,
            to=maximum,
            resolution=1,
            orient=tk.HORIZONTAL,
            variable=parameter_vars[name],
            length=320,
        ).grid(row=row, column=0, padx=10, pady=4, sticky="ew")

    room_bar = tk.Frame(control_window)
    room_bar.grid(row=5, column=0, padx=10, pady=(4, 2), sticky="ew")

    def trigger_target(coords: tuple[int, int], label: str) -> None:
        nonlocal click_position, alignment_requested, alignment_status
        click_position = coords
        alignment_requested = True
        alignment_status = f"Target {label} {coords} diatur."

    for idx, (room_label, room_xy) in enumerate(ROOM_TARGETS.items()):
        tk.Button(
            room_bar,
            text=room_label,
            command=lambda lbl=room_label, xy=room_xy: trigger_target(xy, lbl),
        ).grid(row=0, column=idx, padx=(0, 6))

    def stop_robot_now() -> None:
        nonlocal alignment_requested, alignment_active, approach_active, alignment_status
        alignment_requested = False
        alignment_active = False
        approach_active = False
        robot.stop()
        alignment_status = "STOP darurat."

    tk.Button(
        control_window,
        text="STOP DARURAT",
        bg="#c62828",
        fg="white",
        command=stop_robot_now,
    ).grid(row=6, column=0, padx=10, pady=(4, 10), sticky="ew")

    def handle_mouse(
        event: int,
        x: int,
        y: int,
        _flags: int,
        _param: object | None,
    ) -> None:
        nonlocal click_position, alignment_requested, alignment_active, approach_active, alignment_status
        if event == cv2.EVENT_LBUTTONUP:
            click_position = (x, y)
            alignment_requested = True
        elif event == cv2.EVENT_RBUTTONUP:
            click_position = None
            alignment_requested = False
            alignment_active = False
            approach_active = False
            robot.stop()
            alignment_status = "Target dihapus -> STOP."

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, handle_mouse)
        robot.setSpeed(1)
        while True:
            control_window.update()
            if not controls_open:
                break
            max_alignment_steps = parameter_vars["max_alignment_steps"].get()
            alignment_tolerance = parameter_vars["alignment_tolerance"].get()
            max_forward_steps = parameter_vars["max_forward_steps"].get()
            stop_distance_px = parameter_vars["stop_distance_px"].get()

            now = time.monotonic()
            cam_entries: list[tuple[int, str, np.ndarray, list[int]]] = []
            detections: list[MarkerDeteksi] = []

            for cam_idx, cam_label, cap in captures:
                success, frame = cap.read()
                if not success:
                    print("Gagal membaca frame dari kamera.", file=sys.stderr)
                    return 1

                if args.rotate == "cw90":
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif args.rotate == "ccw90":
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif args.rotate == "180":
                    frame = cv2.rotate(frame, cv2.ROTATE_180)

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, marker_ids, _ = detector.detectMarkers(gray)
                frame_height, frame_width = frame.shape[:2]
                off_x, off_y = cam_offsets[cam_idx]
                ids_found: list[int] = []

                if marker_ids is not None:
                    aruco.drawDetectedMarkers(frame, corners, marker_ids)
                    ids = marker_ids.flatten()
                    ids_found = [int(m) for m in ids]

                    for index, marker_id in enumerate(ids):
                        if int(marker_id) != 0:
                            continue

                        center_x, center_y = corners[index][0].mean(axis=0)
                        heading = marker_heading_degrees(corners[index][0])
                        margin = hitung_edge_margin(
                            float(center_x), float(center_y), frame_width, frame_height
                        )
                        detections.append(
                            MarkerDeteksi(
                                cam_index=cam_idx,
                                cam_label=cam_label,
                                x=float(center_x) + off_x,
                                y=float(center_y) + off_y,
                                heading=heading,
                                edge_margin=margin,
                                timestamp=now,
                                frame_height=frame_height,
                            )
                        )
                        break

                cam_entries.append((cam_idx, cam_label, frame, ids_found))

            chosen_det, active_cam_index, handoff_msg = pilih_deteksi_handoff(
                detections, active_cam_index, last_seen_marker, now
            )
            if detections:
                last_seen_marker = chosen_det
            if handoff_msg.startswith("HANDOFF"):
                last_handoff_text = handoff_msg

            frame = np.hstack([item[2] for item in cam_entries])
            frame_height, frame_width = frame.shape[:2]

            origin_x = 0
            origin_y = frame_height - 1
            cv2.arrowedLine(
                frame,
                (origin_x, origin_y),
                (min(origin_x + 60, frame_width - 1), origin_y),
                (255, 255, 0),
                2,
                tipLength=0.2,
            )
            cv2.arrowedLine(
                frame,
                (origin_x, origin_y),
                (origin_x, max(origin_y - 60, 0)),
                (255, 255, 0),
                2,
                tipLength=0.2,
            )
            cv2.putText(
                frame,
                "(0,0)",
                (10, max(origin_y - 15, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )
            cv2.putText(
                frame,
                "X",
                (min(origin_x + 65, frame_width - 1), max(origin_y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )
            cv2.putText(
                frame,
                "Y",
                (origin_x + 5, max(origin_y - 65, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

            x_cursor = 0
            for cam_idx, cam_label, sub_frame, ids_found in cam_entries:
                is_act = cam_idx == active_cam_index
                if ids_found:
                    ids_text = ", ".join(str(marker_id) for marker_id in ids_found)
                    label_status = f"[{cam_label}{' AKTIF' if is_act else ''}] Marker terdeteksi: {ids_text}"
                    color_status = (0, 255, 0) if is_act else (180, 220, 180)
                else:
                    label_status = f"[{cam_label}] Marker tidak terdeteksi"
                    color_status = (0, 0, 255)
                cv2.putText(
                    frame,
                    label_status,
                    (x_cursor + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color_status,
                    2,
                )
                x_cursor += sub_frame.shape[1]

            marker_zero: tuple[float, float, float, str, int] | None = None
            if chosen_det is not None:
                marker_zero = (
                    chosen_det.x,
                    chosen_det.y,
                    chosen_det.heading,
                    chosen_det.cam_label,
                    chosen_det.frame_height,
                )

            if marker_zero is not None:
                center_x, center_y, heading, src_cam_label, ref_h = marker_zero
                x_coord, y_coord = bottom_left_coordinates(
                    center_x,
                    center_y,
                    ref_h,
                )
                center_on_frame = (round(center_x), round(center_y))
                cv2.circle(frame, center_on_frame, 5, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    f"ID 0 ({src_cam_label}): ({x_coord}, {y_coord}) px",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"ID 0 arah: {heading:.1f} derajat (0 = +X)",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            if last_handoff_text:
                cv2.putText(
                    frame,
                    last_handoff_text,
                    (10, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 200, 0),
                    2,
                )

            if marker_zero is not None and click_position is not None:
                marker_x, marker_y, _, _, _ = marker_zero
                last_target_distance = math.hypot(
                    click_position[0] - marker_x,
                    click_position[1] - marker_y,
                )

            if alignment_requested:
                alignment_requested = False
                alignment_steps = 0
                approach_active = False
                approach_steps = 0
                approach_turn_steps = 0
                if marker_zero is None:
                    last_target_distance = None
                    alignment_active = False
                    alignment_status = "Marker ID 0 tidak terdeteksi; robot tidak bergerak."
                elif click_position is None:
                    alignment_active = False
                    alignment_status = "Titik target tidak tersedia; robot tidak bergerak."
                else:
                    marker_x, marker_y, _, _, _ = marker_zero
                    initial_distance = math.hypot(
                        click_position[0] - marker_x,
                        click_position[1] - marker_y,
                    )
                    if initial_distance < stop_distance_px:
                        alignment_active = False
                        alignment_status = (
                            f"Target sudah dekat ({initial_distance:.1f} px); robot berhenti."
                        )
                    else:
                        alignment_active = True
                        alignment_status = "Menghitung arah ke target..."

            if marker_zero is None:
                was_moving = alignment_active or approach_active
                alignment_active = False
                approach_active = False
                if was_moving:
                    robot.stop()
                    alignment_status = (
                        "Marker ID 0 hilang (titik buta); SAFE_STOP diaktifkan."
                    )
                elif (
                    last_target_distance is not None
                    and last_target_distance > stop_distance_px
                ):
                    if last_turn_direction == "kiri":
                        robot.belokKanan10Derajat()
                        last_turn_direction = "kanan"
                    else:
                        robot.belokKiri10Derajat()
                        last_turn_direction = "kiri"
                    alignment_status = (
                        f"Marker ID 0 hilang (jarak terakhir "
                        f"{last_target_distance:.1f} px); mencari marker, "
                        f"belok {last_turn_direction} 10 derajat."
                    )
                elif last_target_distance is None:
                    alignment_status = (
                        "Marker ID 0 tidak terdeteksi; jarak target belum diketahui."
                    )
                else:
                    alignment_status = (
                        f"Marker ID 0 hilang; jarak terakhir "
                        f"{last_target_distance:.1f} px, robot berhenti."
                    )

            if alignment_active:
                if marker_zero is None or click_position is None:
                    alignment_active = False
                    alignment_status = (
                        "Marker ID 0 hilang; koreksi arah dihentikan."
                        if marker_zero is None
                        else "Titik target tidak tersedia; koreksi arah dihentikan."
                    )
                else:
                    marker_x, marker_y, marker_heading, _, ref_h = marker_zero
                    marker_y_bottom = ref_h - 1 - marker_y
                    target_y_bottom = ref_h - 1 - click_position[1]
                    turn_error = robot_heading_error_degrees(
                        marker_heading,
                        marker_x,
                        marker_y_bottom,
                        click_position[0],
                        target_y_bottom,
                    )

                    if turn_error is None:
                        alignment_active = False
                        alignment_status = "Target berada di pusat marker; robot tidak bergerak."
                    elif abs(turn_error) <= alignment_tolerance:
                        alignment_active = False
                        approach_active = True
                        alignment_status = (
                            f"Arah target tercapai ({turn_error:.1f} derajat); mulai maju."
                        )
                    elif alignment_steps >= max_alignment_steps:
                        alignment_active = False
                        alignment_status = (
                            f"Batas {max_alignment_steps} langkah tercapai; "
                            "target belum sejajar."
                        )
                    else:
                        if turn_error > 0:
                            robot.belokKiri10Derajat()
                            last_turn_direction = "kiri"
                            turn_direction = "kiri"
                        else:
                            robot.belokKanan10Derajat()
                            last_turn_direction = "kanan"
                            turn_direction = "kanan"
                        alignment_steps += 1
                        alignment_status = (
                            f"Perintah belok {turn_direction} 10 derajat "
                            f"({alignment_steps}/{max_alignment_steps})."
                        )

            if approach_active:
                if marker_zero is None or click_position is None:
                    approach_active = False
                    alignment_status = (
                        "Marker ID 0 hilang; gerak maju dihentikan."
                        if marker_zero is None
                        else "Titik target tidak tersedia; gerak maju dihentikan."
                    )
                else:
                    marker_x, marker_y, marker_heading, _, ref_h = marker_zero
                    approach_distance = math.hypot(
                        click_position[0] - marker_x,
                        click_position[1] - marker_y,
                    )
                    if approach_distance < stop_distance_px:
                        approach_active = False
                        robot.stop()
                        alignment_status = (
                            f"Berhenti: jarak target {approach_distance:.1f} px "
                            f"(batas {stop_distance_px} px)."
                        )
                    elif approach_steps >= max_forward_steps:
                        approach_active = False
                        robot.stop()
                        alignment_status = (
                            f"Batas {max_forward_steps} langkah maju tercapai; "
                            "target belum dekat."
                        )
                    else:
                        target_x, target_y = click_position
                        marker_y_bottom = ref_h - 1 - marker_y
                        target_y_bottom = ref_h - 1 - target_y
                        _, _, target_from_marker_angle = distance_and_angles(
                            marker_x,
                            marker_y_bottom,
                            marker_heading,
                            target_x,
                            target_y_bottom,
                        )
                        if target_from_marker_angle is None:
                            approach_active = False
                            alignment_status = (
                                "Target berada di pusat marker; robot tidak bergerak."
                            )
                        elif is_forward_angle_aligned(target_from_marker_angle):
                            robot.maju3cm()
                            approach_steps += 1
                            alignment_status = (
                                f"Maju 3 cm ({approach_steps}/{max_forward_steps}); "
                                f"jarak {approach_distance:.1f} px, "
                                f"sudut {target_from_marker_angle:.1f} derajat."
                            )
                        elif approach_turn_steps >= max_alignment_steps:
                            approach_active = False
                            alignment_status = (
                                f"Batas {max_alignment_steps} koreksi arah tercapai; "
                                "target belum berada pada sudut 260-280 derajat."
                            )
                        else:
                            turn_error = robot_heading_error_degrees(
                                marker_heading,
                                marker_x,
                                marker_y_bottom,
                                target_x,
                                target_y_bottom,
                            )
                            if turn_error is None:
                                approach_active = False
                                alignment_status = (
                                    "Target berada di pusat marker; robot tidak bergerak."
                                )
                            elif turn_error > 0:
                                robot.belokKiri10Derajat()
                                last_turn_direction = "kiri"
                                approach_turn_steps += 1
                                alignment_status = (
                                    f"Sudut target {target_from_marker_angle:.1f} derajat "
                                    "di luar 260-280; koreksi kiri 10 derajat."
                                )
                            else:
                                robot.belokKanan10Derajat()
                                last_turn_direction = "kanan"
                                approach_turn_steps += 1
                                alignment_status = (
                                    f"Sudut target {target_from_marker_angle:.1f} derajat "
                                    "di luar 260-280; koreksi kanan 10 derajat."
                                )

            if click_position is not None:
                click_x, click_y = click_position
                ref_h = marker_zero[4] if marker_zero is not None else frame_height
                click_x_coord, click_y_coord = bottom_left_coordinates(
                    click_x, click_y, ref_h
                )
                cv2.circle(frame, click_position, 6, (0, 255, 255), -1)
                cv2.putText(
                    frame,
                    f"Klik: ({click_x_coord}, {click_y_coord}) px",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

                if marker_zero is not None:
                    marker_x, marker_y, marker_heading, _, ref_h = marker_zero
                    marker_y_bottom = ref_h - 1 - marker_y
                    distance, angle, directed_angle = distance_and_angles(
                        marker_x,
                        marker_y_bottom,
                        marker_heading,
                        click_x,
                        ref_h - 1 - click_y,
                    )
                    cv2.line(
                        frame,
                        (round(marker_x), round(marker_y)),
                        click_position,
                        (0, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Jarak ke ID 0: {distance:.1f} px",
                        (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                    angle_text = (
                        f"Sudut terkecil: {angle:.1f} derajat"
                        if angle is not None
                        else "Sudut terkecil: -- (klik di pusat ID 0)"
                    )
                    directed_angle_text = (
                        f"Selisih berarah: {directed_angle:.1f} derajat CCW"
                        if directed_angle is not None
                        else "Selisih berarah: -- (klik di pusat ID 0)"
                    )
                    cv2.putText(
                        frame,
                        angle_text,
                        (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        directed_angle_text,
                        (10, 210),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                    robot_front_heading = (marker_heading + 270) % 360
                    cv2.putText(
                        frame,
                        f"Arah depan robot: {robot_front_heading:.1f} derajat",
                        (10, 240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "Jarak/sudut: ID 0 tidak terdeteksi",
                        (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2,
                    )
                cv2.putText(
                    frame,
                    alignment_status,
                    (10, 270),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        robot.stop()
        for _, _, cap in captures:
            cap.release()
        cv2.destroyAllWindows()
        control_window.destroy()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())