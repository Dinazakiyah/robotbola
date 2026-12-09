"""Navigasi robot ArUco dengan pemisahan logika multi-kamera & handoff."""

import argparse
import math
import sys
import robotLib as robot
import numpy as np

from camera_handoff import (
    MultiCameraTracker,
    parse_camera_source,
    parse_offsets,
)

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


ROOM_TARGETS: dict[str, tuple[int, int]] = {
    "Kamar 101": (760, 220),
    "Kamar 102": (760, 460),
    "Nurse Station": (220, 180),
}


def bottom_left_coordinates(
    x_pixel: float,
    y_pixel: float,
    frame_height: int,
) -> tuple[int, int]:
    """Konversi koordinat gambar OpenCV ke koordinat dengan asal kiri bawah."""
    return round(x_pixel), round(frame_height - 1 - y_pixel)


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


def gambar_panah_orientasi(
    frame: np.ndarray,
    center_x: float,
    center_y: float,
    heading_deg: float,
    front_deg: float,
) -> None:
    """Gambar panah arah marker (hijau) dan panah arah depan robot (kuning/cyan)."""
    origin = (round(center_x), round(center_y))
    length = 75

    # Panah arah marker (0 = +X, y layar ke bawah -> -sin)
    rad_marker = math.radians(heading_deg)
    tip_marker = (
        round(center_x + length * math.cos(rad_marker)),
        round(center_y - length * math.sin(rad_marker)),
    )
    cv2.arrowedLine(frame, origin, tip_marker, (0, 255, 0), 3, tipLength=0.25)

    # Panah arah depan robot
    rad_front = math.radians(front_deg)
    tip_front = (
        round(center_x + length * math.cos(rad_front)),
        round(center_y - length * math.sin(rad_front)),
    )
    cv2.arrowedLine(frame, origin, tip_front, (0, 255, 255), 3, tipLength=0.25)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteksi marker ArUco dari kamera/multi-kamera."
    )
    parser.add_argument(
        "--camera",
        default="http://10.146.210.70:8080/video",
        help="Indeks webcam (0, 1, ...) atau URL IP Webcam (default: http://10.146.210.70:8080/video).",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help="Daftar kamera untuk multi-kamera + handoff, pisahkan dengan spasi.",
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
        "--mirror",
        action="store_true",
        help="Balik tampilan kamera secara horizontal (mirror).",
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
        tracker = MultiCameraTracker(
            sources=camera_sources,
            offsets=cam_offsets,
            detector=detector,
            aruco_module=aruco,
            rotate=args.rotate,
            mirror=args.mirror,
        )
    except (ValueError, RuntimeError) as err:
        print(str(err), file=sys.stderr)
        return 1

    window_name = "Deteksi ArUco - tekan q untuk keluar"
    click_position: tuple[int, int] | None = None
    alignment_requested = False
    alignment_active = False
    alignment_steps = 0
    approach_active = False
    approach_steps = 0
    approach_turn_steps = 0
    last_target_distance: float | None = None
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
        tracker.release()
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
        alignment_status = "MODE OFF / STOP darurat."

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
            alignment_status = "Target dihapus -> MODE OFF."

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

            try:
                frame, marker_zero, cam_entries, handoff_msg, all_markers = tracker.step()
            except RuntimeError as err:
                print(str(err), file=sys.stderr)
                return 1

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
                is_act = cam_idx == tracker.active_cam_index
                if ids_found:
                    ids_text = ", ".join(str(marker_id) for marker_id in ids_found)
                    label_status = (
                        f"[{cam_label}{' AKTIF' if is_act else ''}] "
                        f"Marker terdeteksi: {ids_text}"
                    )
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

            for mid, m_x, m_y, m_heading, m_cam, _ in all_markers:
                m_front = (m_heading + 270) % 360
                cv2.circle(frame, (round(m_x), round(m_y)), 6, (0, 0, 255), -1)
                gambar_panah_orientasi(frame, m_x, m_y, m_heading, m_front)
                cv2.putText(
                    frame,
                    f"ID {mid} ({m_cam}): {m_heading:.1f} deg | depan {m_front:.1f} deg",
                    (round(m_x) + 10, round(m_y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            if marker_zero is not None:
                center_x, center_y, heading, src_cam_label, ref_h = marker_zero
                x_coord, y_coord = bottom_left_coordinates(
                    center_x, center_y, ref_h
                )
                front_deg = (heading + 270) % 360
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
                    f"ID 0 arah: {heading:.1f} deg | Depan: {front_deg:.1f} deg",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            if tracker.last_handoff_text:
                cv2.putText(
                    frame,
                    tracker.last_handoff_text,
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
                        robot.stop()
                        alignment_status = (
                            f"MODE OFF: target sudah dekat ({initial_distance:.1f} px)."
                        )
                    else:
                        alignment_active = True
                        alignment_status = "Menghitung arah ke target..."

            if marker_zero is None:
                was_moving = alignment_active or approach_active
                alignment_active = False
                approach_active = False
                robot.stop()

                if (
                    last_target_distance is not None
                    and last_target_distance <= stop_distance_px
                    and click_position is not None
                ):
                    alignment_status = "MODE OFF: robot berada di area tujuan dan berhenti."
                elif handoff_msg:
                    alignment_status = f"{handoff_msg}; menunggu deteksi marker, robot berhenti."
                elif was_moving:
                    alignment_status = "Marker ID 0 hilang saat bergerak; SAFE_STOP diaktifkan."
                elif last_target_distance is not None:
                    alignment_status = (
                        f"Marker ID 0 tidak terdeteksi (jarak terakhir "
                        f"{last_target_distance:.1f} px); robot berhenti."
                    )
                else:
                    alignment_status = "Marker ID 0 tidak terdeteksi; robot dalam posisi diam."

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
                            turn_direction = "kiri"
                        else:
                            robot.belokKanan10Derajat()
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
                            f"MODE OFF: tiba di target ({approach_distance:.1f} px <= "
                            f"{stop_distance_px} px)."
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
                                approach_turn_steps += 1
                                alignment_status = (
                                    f"Sudut target {target_from_marker_angle:.1f} derajat "
                                    "di luar 260-280; koreksi kiri 10 derajat."
                                )
                            else:
                                robot.belokKanan10Derajat()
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
        tracker.release()
        cv2.destroyAllWindows()
        control_window.destroy()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())