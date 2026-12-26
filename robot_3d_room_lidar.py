import cv2
import math
import time
import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic

# Windows par zero-buffer live camera setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


class AntiJitterLockFilter:
    def __init__(self, deadzone=2.8):
        self.prev = {}
        self.deadzone = deadzone

    def update(self, key, x, y):
        if key not in self.prev:
            self.prev[key] = (x, y)
            return int(x), int(y)

        px, py = self.prev[key]
        dist = math.hypot(x - px, y - py)

        if dist < self.deadzone:
            return int(px), int(py)

        if dist < 10.0:
            nx = px + 0.65 * (x - px)
            ny = py + 0.65 * (y - py)
        else:
            nx, ny = x, y

        self.prev[key] = (nx, ny)
        return int(nx), int(ny)


body_stabilizer = AntiJitterLockFilter(deadzone=2.8)
lhand_stabilizer = AntiJitterLockFilter(deadzone=2.0)
rhand_stabilizer = AntiJitterLockFilter(deadzone=2.0)
face_stabilizer = AntiJitterLockFilter(deadzone=1.0)


# LIVE 3D ROOM LIDAR / WIREFRAME SCANNER (Scans bed, chair, door, walls, fan, shelves into 3D wireframe room)
class Live3DRoomScanner:
    def __init__(self, width=640, height=480):
        self.w = width
        self.h = height
        self.room_map = None
        self.scan_y = 0
        self.last_room_update = 0

    def build_3d_room_mesh(self, bgr_frame, human_mask=None):
        # 1. Deep Sci-Fi Blueprint Room Canvas
        canvas = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        canvas[:] = (16, 11, 8)  # Deep Navy-Black

        # 2. 3D Room Perspective Box & Floor Grid
        horizon_y = int(self.h * 0.68)
        cx = self.w // 2
        # Room corner walls (3D perspective lines)
        cv2.line(canvas, (0, 0), (int(self.w * 0.18), horizon_y), (45, 38, 22), 1)
        cv2.line(canvas, (self.w, 0), (int(self.w * 0.82), horizon_y), (45, 38, 22), 1)
        cv2.line(canvas, (int(self.w * 0.18), horizon_y), (int(self.w * 0.82), horizon_y), (75, 65, 35), 1)
        cv2.line(canvas, (int(self.w * 0.18), horizon_y), (0, self.h), (65, 55, 30), 1)
        cv2.line(canvas, (int(self.w * 0.82), horizon_y), (self.w, self.h), (65, 55, 30), 1)

        for i in range(1, 7):
            y = horizon_y + int((i ** 1.65) * 6)
            if y < self.h:
                cv2.line(canvas, (0, y), (self.w, y), (42, 36, 20), 1)
        for offset in range(-600, 601, 120):
            cv2.line(canvas, (cx + offset // 4, horizon_y), (cx + offset, self.h), (42, 36, 20), 1)

        # 3. Extract Real Room Architecture & Furniture (Wall edges, Bed, Chair, Cupboard, Window, Table)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Multi-threshold Canny for structural room lines + fine furniture details
        edges_main = cv2.Canny(blur, 38, 115)
        edges_fine = cv2.Canny(blur, 75, 185)

        # Agar insaan frame mein hai toh uske hisse ko room mesh se hata dein taaki peeche ka room clean rahe
        if human_mask is not None:
            inv_human = cv2.bitwise_not(human_mask)
            edges_main = cv2.bitwise_and(edges_main, inv_human)
            edges_fine = cv2.bitwise_and(edges_fine, inv_human)

        # 4. 3D Depth Extrusion Effect on Room Edges (Shadow layer + Bright Cyan Wireframe layer)
        # Shift 3px right & 3px up for 3D architectural blueprint depth
        M_depth = np.float32([[1, 0, 3], [0, 1, -3]])
        edges_depth = cv2.warpAffine(edges_main, M_depth, (self.w, self.h))

        # Depth shadow lines (Dark Teal)
        canvas[edges_depth > 0] = (95, 65, 15)
        # Primary 3D Room Structure Lines (Electric Blue-Cyan)
        canvas[edges_main > 0] = (170, 125, 30)
        # Sharp Furniture Highlights (Bright Cyan)
        canvas[edges_fine > 0] = (235, 195, 65)

        # 5. Detect Major Room Objects / Furniture Blocks (Almirah, Bed, Door, Table, Monitor)
        closed = cv2.morphologyEx(edges_main, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 2800 < area < 95000:
                x, y, rw, rh = cv2.boundingRect(cnt)
                # Subtle 3D wireframe bounding box around detected room furniture
                cv2.rectangle(canvas, (x, y), (x + rw, y + rh), (90, 75, 25), 1)
                cv2.line(canvas, (x, y), (x + 6, y - 6), (110, 90, 30), 1)
                cv2.line(canvas, (x + rw, y), (x + rw + 6, y - 6), (110, 90, 30), 1)
                cv2.line(canvas, (x + 6, y - 6), (x + rw + 6, y - 6), (110, 90, 30), 1)

        # Sci-Fi HUD Corner Brackets
        c_col = (220, 180, 0)
        cv2.line(canvas, (10, 10), (45, 10), c_col, 2)
        cv2.line(canvas, (10, 10), (10, 45), c_col, 2)
        cv2.line(canvas, (self.w - 10, 10), (self.w - 45, 10), c_col, 2)
        cv2.line(canvas, (self.w - 10, 10), (self.w - 10, 45), c_col, 2)
        cv2.line(canvas, (10, self.h - 10), (45, self.h - 10), c_col, 2)
        cv2.line(canvas, (10, self.h - 10), (10, self.h - 45), c_col, 2)
        cv2.line(canvas, (self.w - 10, self.h - 10), (self.w - 45, self.h - 10), c_col, 2)
        cv2.line(canvas, (self.w - 10, self.h - 10), (self.w - 10, self.h - 45), c_col, 2)

        self.room_map = canvas
        return canvas

    def get_room_frame(self, bgr_frame, human_mask=None, force_refresh=False):
        now = time.time()
        # Har 0.25 second mein ya pehli baar room ko scan karein (CPU 100% smooth rahega)
        if self.room_map is None or force_refresh or (now - self.last_room_update > 0.25):
            if self.room_map is None or force_refresh:
                self.build_3d_room_mesh(bgr_frame, human_mask)
            else:
                new_scan = self.build_3d_room_mesh(bgr_frame, human_mask)
                # Smooth blend taaki room flicker na kare aur naya furniture bhi update hota rahe
                self.room_map = cv2.addWeighted(self.room_map, 0.55, new_scan, 0.45, 0)
            self.last_room_update = now

        frame_out = self.room_map.copy()

        # Live LiDAR Laser Sweep Line (Chalti hui cyan laser beam jo room scan karti dikhegi)
        self.scan_y = (self.scan_y + 8) % self.h
        cv2.line(frame_out, (12, self.scan_y), (self.w - 12, self.scan_y), (0, 255, 255), 1, cv2.LINE_AA)
        return frame_out


room_scanner = Live3DRoomScanner(640, 480)


def draw_robot_strut(img, pt1, pt2, outer_col, inner_col, thickness=4):
    cv2.line(img, pt1, pt2, outer_col, thickness + 4, cv2.LINE_AA)
    cv2.line(img, pt1, pt2, inner_col, max(1, thickness - 1), cv2.LINE_AA)


def draw_servo_joint(img, pt, radius, color=(0, 220, 255)):
    cv2.circle(img, pt, radius + 2, (30, 30, 35), -1, cv2.LINE_AA)
    cv2.circle(img, pt, radius, color, 2, cv2.LINE_AA)
    cv2.circle(img, pt, max(2, radius // 2), (255, 255, 255), -1, cv2.LINE_AA)


# Exact Micro-Expression Contours
JAW_CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
               148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYEBROW = [70, 63, 105, 66, 107]
RIGHT_EYEBROW = [336, 296, 334, 293, 300]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]
NOSE_BASE = [98, 97, 2, 326, 327]


def draw_full_reaction_robot_face(real_img, robot_img, face_landmarks, pts, head_center, is_back, w, h, scale):
    head_r = max(18, int(26 * scale))

    if is_back:
        cv2.circle(robot_img, head_center, head_r + 3, (220, 130, 0), -1, cv2.LINE_AA)
        cv2.circle(robot_img, head_center, head_r - 1, (25, 28, 32), -1, cv2.LINE_AA)
        cv2.ellipse(robot_img, head_center, (int(head_r * 0.6), int(head_r * 0.6)), 0, 200, 340, (0, 220, 255), 2, cv2.LINE_AA)
        return "BACK", "NEUTRAL"

    if face_landmarks is not None:
        flm = face_landmarks.landmark

        def fpt(idx):
            return face_stabilizer.update(idx, flm[idx].x * w, flm[idx].y * h)

        jaw_pts = np.array([fpt(i) for i in JAW_CONTOUR], np.int32)
        cv2.polylines(real_img, [jaw_pts], True, (0, 255, 180), 1, cv2.LINE_AA)

        cv2.fillPoly(robot_img, [jaw_pts], (22, 26, 32))
        cv2.polylines(robot_img, [jaw_pts], True, (0, 210, 255), 2, cv2.LINE_AA)

        cv2.line(robot_img, fpt(234), fpt(132), (0, 140, 180), 1, cv2.LINE_AA)
        cv2.line(robot_img, fpt(454), fpt(361), (0, 140, 180), 1, cv2.LINE_AA)
        cv2.line(robot_img, fpt(10), fpt(168), (0, 160, 200), 1, cv2.LINE_AA)

        l_brow = np.array([fpt(i) for i in LEFT_EYEBROW], np.int32)
        r_brow = np.array([fpt(i) for i in RIGHT_EYEBROW], np.int32)
        cv2.polylines(robot_img, [l_brow], False, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.polylines(robot_img, [r_brow], False, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.polylines(real_img, [l_brow], False, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(real_img, [r_brow], False, (0, 255, 255), 1, cv2.LINE_AA)

        l_eye_pts = np.array([fpt(i) for i in LEFT_EYE], np.int32)
        r_eye_pts = np.array([fpt(i) for i in RIGHT_EYE], np.int32)
        cv2.polylines(real_img, [l_eye_pts], True, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(real_img, [r_eye_pts], True, (0, 255, 255), 1, cv2.LINE_AA)

        l_eye_w = max(1.0, math.hypot(fpt(33)[0] - fpt(133)[0], fpt(33)[1] - fpt(133)[1]))
        l_eye_h = math.hypot(fpt(159)[0] - fpt(145)[0], fpt(159)[1] - fpt(145)[1])
        l_ear = l_eye_h / l_eye_w

        r_eye_w = max(1.0, math.hypot(fpt(362)[0] - fpt(263)[0], fpt(362)[1] - fpt(263)[1]))
        r_eye_h = math.hypot(fpt(386)[0] - fpt(374)[0], fpt(386)[1] - fpt(374)[1])
        r_ear = r_eye_h / r_eye_w

        if l_ear < 0.16:
            cv2.line(robot_img, fpt(33), fpt(133), (0, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.fillPoly(robot_img, [l_eye_pts], (0, 255, 255))
            l_pupil = ((fpt(33)[0] + fpt(133)[0]) // 2, (fpt(159)[1] + fpt(145)[1]) // 2)
            cv2.circle(robot_img, l_pupil, max(2, int(l_eye_h * 0.35)), (255, 255, 255), -1, cv2.LINE_AA)

        if r_ear < 0.16:
            cv2.line(robot_img, fpt(362), fpt(263), (0, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.fillPoly(robot_img, [r_eye_pts], (0, 255, 255))
            r_pupil = ((fpt(362)[0] + fpt(263)[0]) // 2, (fpt(386)[1] + fpt(374)[1]) // 2)
            cv2.circle(robot_img, r_pupil, max(2, int(r_eye_h * 0.35)), (255, 255, 255), -1, cv2.LINE_AA)

        nose_b = np.array([fpt(i) for i in NOSE_BRIDGE], np.int32)
        nose_w = np.array([fpt(i) for i in NOSE_BASE], np.int32)
        cv2.polylines(robot_img, [nose_b], False, (0, 180, 220), 1, cv2.LINE_AA)
        cv2.polylines(robot_img, [nose_w], False, (0, 180, 220), 1, cv2.LINE_AA)

        outer_lip_pts = np.array([fpt(i) for i in OUTER_LIPS], np.int32)
        inner_lip_pts = np.array([fpt(i) for i in INNER_LIPS], np.int32)
        cv2.polylines(real_img, [outer_lip_pts], True, (0, 255, 180), 1, cv2.LINE_AA)

        mouth_w = max(1.0, math.hypot(fpt(61)[0] - fpt(291)[0], fpt(61)[1] - fpt(291)[1]))
        mouth_open = math.hypot(fpt(13)[0] - fpt(14)[0], fpt(13)[1] - fpt(14)[1])
        mar = mouth_open / mouth_w

        cv2.polylines(robot_img, [outer_lip_pts], True, (0, 255, 180), 2, cv2.LINE_AA)
        if mar > 0.14:
            cv2.fillPoly(robot_img, [inner_lip_pts], (10, 15, 20))
            cv2.polylines(robot_img, [inner_lip_pts], True, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.line(robot_img, fpt(78), fpt(308), (255, 255, 255), 1, cv2.LINE_AA)

        brow_dist = (math.hypot(fpt(105)[0] - fpt(159)[0], fpt(105)[1] - fpt(159)[1]) +
                     math.hypot(fpt(334)[0] - fpt(386)[0], fpt(334)[1] - fpt(386)[1])) / (2.0 * l_eye_w)
        mouth_corner_y = (fpt(61)[1] + fpt(291)[1]) / 2.0
        lip_center_y = (fpt(13)[1] + fpt(14)[1]) / 2.0

        if (l_ear < 0.16) != (r_ear < 0.16):
            rxn = "WINKING ;)"
        elif l_ear < 0.16 and r_ear < 0.16:
            rxn = "BLINKING"
        elif mar > 0.35 and brow_dist > 0.85:
            rxn = "SURPRISED :O"
        elif mar > 0.22:
            rxn = "TALKING"
        elif mouth_corner_y < lip_center_y - 2.0:
            rxn = "SMILING :)"
        elif brow_dist < 0.52:
            rxn = "SERIOUS >:("
        else:
            rxn = "NEUTRAL"

        return "1:1 FACE RXN", rxn

    nose = pts[0]
    cv2.circle(robot_img, nose, head_r + 3, (0, 210, 255), -1, cv2.LINE_AA)
    cv2.circle(robot_img, nose, head_r - 1, (28, 32, 38), -1, cv2.LINE_AA)
    vw = int(head_r * 0.65)
    vh = max(3, int(head_r * 0.18))
    cv2.rectangle(robot_img, (nose[0] - vw, nose[1] - vh), (nose[0] + vw, nose[1] + vh), (0, 255, 255), -1)
    return "VISOR MODE", "FAR RANGE"


FINGER_CHAINS = [
    [0, 1, 2, 3, 4],      # Thumb
    [0, 5, 6, 7, 8],      # Index
    [0, 9, 10, 11, 12],   # Middle
    [0, 13, 14, 15, 16],  # Ring
    [0, 17, 18, 19, 20]   # Pinky
]


def draw_default_robot_hand(img, wrist_pt, elbow_pt, scale):
    dx = wrist_pt[0] - elbow_pt[0]
    dy = wrist_pt[1] - elbow_pt[1]
    length = max(math.hypot(dx, dy), 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux

    palm_len = 16 * scale
    palm_end = (int(wrist_pt[0] + ux * palm_len), int(wrist_pt[1] + uy * palm_len))
    draw_robot_strut(img, wrist_pt, palm_end, (180, 130, 0), (255, 230, 150), max(2, int(3 * scale)))

    for offset in [-10, -5, 0, 5, 10]:
        base = (int(palm_end[0] + px * offset * scale), int(palm_end[1] + py * offset * scale))
        f_len = (12 if offset in (-10, 10) else 15) * scale
        tip = (int(base[0] + ux * f_len + px * (offset * 0.35) * scale),
               int(base[1] + uy * f_len + py * (offset * 0.35) * scale))
        draw_robot_strut(img, base, tip, (0, 180, 220), (220, 255, 255), max(1, int(2 * scale)))
        cv2.circle(img, tip, max(2, int(2.5 * scale)), (0, 255, 255), -1, cv2.LINE_AA)


def draw_stabilized_robot_hand(img, hand_landmarks, wrist_anchor, w, h, stabilizer, scale, is_ghost=False):
    h_pts = {}
    raw_wx = hand_landmarks.landmark[0].x * w
    raw_wy = hand_landmarks.landmark[0].y * h
    off_x = wrist_anchor[0] - raw_wx
    off_y = wrist_anchor[1] - raw_wy

    for i, lm in enumerate(hand_landmarks.landmark):
        rx = lm.x * w + off_x
        ry = lm.y * h + off_y
        h_pts[i] = stabilizer.update(i, rx, ry)

    outer_c = (0, 160, 200) if is_ghost else (0, 210, 255)
    inner_c = (180, 230, 240) if is_ghost else (255, 255, 255)

    knuckles = [0, 1, 5, 9, 13, 17, 0]
    for k in range(len(knuckles) - 1):
        draw_robot_strut(img, h_pts[knuckles[k]], h_pts[knuckles[k + 1]], (180, 120, 0), (255, 220, 120), max(2, int(2 * scale)))

    for chain in FINGER_CHAINS:
        for j in range(len(chain) - 1):
            draw_robot_strut(img, h_pts[chain[j]], h_pts[chain[j + 1]], outer_c, inner_c, max(1, int(2 * scale)))
        cv2.circle(img, h_pts[chain[-1]], max(2, int(2.5 * scale)), (0, 255, 180), -1, cv2.LINE_AA)

    return h_pts


class UniversalHandheldObjectScanner:
    def __init__(self):
        self.bg_bgr = None
        self.last_scan = {}
        self.hold_frames = {}

    def lock_background(self, bgr_frame):
        self.bg_bgr = cv2.GaussianBlur(bgr_frame, (15, 15), 0)

    def scan_any_object(self, clean_bgr, display_bgr, robot_bgr, wrist_pt, elbow_pt, hand_pts, scale, side="R"):
        h, w, _ = clean_bgr.shape
        dx = wrist_pt[0] - elbow_pt[0]
        dy = wrist_pt[1] - elbow_pt[1]
        length = max(math.hypot(dx, dy), 1.0)
        ux, uy = dx / length, dy / length

        if hand_pts is not None and 9 in hand_pts:
            cx, cy = hand_pts[9]
        else:
            cx = int(wrist_pt[0] + ux * 35 * scale)
            cy = int(wrist_pt[1] + uy * 35 * scale)

        box_r = int(105 * scale)
        x1 = max(0, cx - box_r)
        y1 = max(0, cy - box_r)
        x2 = min(w, cx + box_r)
        y2 = min(h, cy + box_r)

        if (x2 - x1) < 45 or (y2 - y1) < 45:
            return False

        roi_bgr = clean_bgr[y1:y2, x1:x2]

        hand_exclude_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        w_local = (wrist_pt[0] - x1, wrist_pt[1] - y1)
        e_local = (elbow_pt[0] - x1, elbow_pt[1] - y1)
        cv2.line(hand_exclude_mask, e_local, w_local, 255, max(12, int(24 * scale)))

        if hand_pts is not None:
            palm_poly = np.array([
                (hand_pts[0][0] - x1, hand_pts[0][1] - y1),
                (hand_pts[1][0] - x1, hand_pts[1][1] - y1),
                (hand_pts[5][0] - x1, hand_pts[5][1] - y1),
                (hand_pts[9][0] - x1, hand_pts[9][1] - y1),
                (hand_pts[13][0] - x1, hand_pts[13][1] - y1),
                (hand_pts[17][0] - x1, hand_pts[17][1] - y1),
            ], np.int32)
            cv2.fillConvexPoly(hand_exclude_mask, palm_poly, 255)
            for chain in FINGER_CHAINS:
                for j in range(len(chain) - 1):
                    p1 = (hand_pts[chain[j]][0] - x1, hand_pts[chain[j]][1] - y1)
                    p2 = (hand_pts[chain[j + 1]][0] - x1, hand_pts[chain[j + 1]][1] - y1)
                    cv2.line(hand_exclude_mask, p1, p2, 255, max(6, int(10 * scale)))
        else:
            cv2.circle(hand_exclude_mask, w_local, int(24 * scale), 255, -1)

        roi_ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(roi_ycrcb, np.array([0, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8))
        full_hand_mask = cv2.bitwise_or(hand_exclude_mask, skin_mask)
        non_hand_mask = cv2.bitwise_not(full_hand_mask)

        roi_blur = cv2.GaussianBlur(roi_bgr, (7, 7), 0)

        if self.bg_bgr is not None:
            bg_roi = self.bg_bgr[y1:y2, x1:x2]
            diff_color = cv2.absdiff(roi_blur, bg_roi)
            diff_gray = cv2.cvtColor(diff_color, cv2.COLOR_BGR2GRAY)
            _, fg_mask = cv2.threshold(diff_gray, 26, 255, cv2.THRESH_BINARY)
            obj_candidates = cv2.bitwise_and(fg_mask, non_hand_mask)
        else:
            gray_roi = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray_roi, 30, 105)
            adapt = cv2.adaptiveThreshold(gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY_INV, 21, 7)
            combined = cv2.bitwise_or(edges, adapt)
            obj_candidates = cv2.bitwise_and(combined, non_hand_mask)

        solid = cv2.morphologyEx(obj_candidates, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_box = None
        approx_cnt = None
        shape_tag = "OBJECT"

        if contours:
            valid_cnts = []
            roi_area = (x2 - x1) * (y2 - y1)
            for c in contours:
                area = cv2.contourArea(c)
                if 450 * (scale ** 2) < area < roi_area * 0.82:
                    valid_cnts.append((area, c))

            if valid_cnts:
                valid_cnts.sort(key=lambda item: item[0], reverse=True)
                area, best_cnt = valid_cnts[0]

                rect = cv2.minAreaRect(best_cnt)
                (rcx, rcy), (rw, rh), angle = rect
                if rw > 15 and rh > 15:
                    box = cv2.boxPoints(rect)
                    box = np.int32(box)
                    box[:, 0] += x1
                    box[:, 1] += y1
                    best_box = box

                    aspect = max(rw, rh) / max(min(rw, rh), 1.0)
                    perimeter = cv2.arcLength(best_cnt, True)
                    circularity = (4 * math.pi * area) / max(perimeter * perimeter, 1.0)

                    if circularity > 0.72:
                        shape_tag = "SPHERE / CUP / BALL"
                    elif aspect > 3.2:
                        shape_tag = "ROD / PEN / STICK"
                    elif aspect > 1.65:
                        shape_tag = "RECTANGULAR ITEM"
                    elif area > 3500:
                        shape_tag = "LARGE OBJECT / BOX"
                    else:
                        shape_tag = "CUSTOM 3D OBJECT"

                    epsilon = 0.012 * perimeter
                    approx_cnt = cv2.approxPolyDP(best_cnt, epsilon, True)
                    approx_cnt[:, 0, 0] += x1
                    approx_cnt[:, 0, 1] += y1

                    self.last_scan[side] = (best_box, approx_cnt, shape_tag)
                    self.hold_frames[side] = 8

        if best_box is None and self.hold_frames.get(side, 0) > 0:
            best_box, approx_cnt, shape_tag = self.last_scan[side]
            self.hold_frames[side] -= 1
        elif best_box is None:
            return False

        cv2.drawContours(display_bgr, [approx_cnt], -1, (0, 255, 0), 2, cv2.LINE_AA)
        top_pt = tuple(best_box[np.argmin(best_box[:, 1])])
        cv2.putText(display_bgr, f"{shape_tag} [{side}]", (max(10, top_pt[0] - 40), max(20, top_pt[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        depth_vec = np.array([int(12 * scale), int(-12 * scale)], dtype=np.int32)
        back_cnt = approx_cnt + depth_vec

        overlay = robot_bgr.copy()
        cv2.fillPoly(overlay, [back_cnt], (0, 110, 150))
        num_pts = len(approx_cnt)
        for i in range(num_pts):
            p_f1 = approx_cnt[i][0]
            p_f2 = approx_cnt[(i + 1) % num_pts][0]
            p_b1 = back_cnt[i][0]
            p_b2 = back_cnt[(i + 1) % num_pts][0]
            side_quad = np.array([p_f1, p_f2, p_b2, p_b1], np.int32)
            cv2.fillConvexPoly(overlay, side_quad, (0, 145, 190))

        cv2.fillPoly(overlay, [approx_cnt], (0, 195, 240))
        cv2.addWeighted(overlay, 0.48, robot_bgr, 0.52, 0, robot_bgr)

        cv2.drawContours(robot_bgr, [back_cnt], -1, (0, 160, 210), 1, cv2.LINE_AA)
        for i in range(num_pts):
            cv2.line(robot_bgr, tuple(approx_cnt[i][0]), tuple(back_cnt[i][0]), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.drawContours(robot_bgr, [approx_cnt], -1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(robot_bgr, f"3D {shape_tag}", (max(10, top_pt[0] - 40), max(20, top_pt[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return True


universal_scanner = UniversalHandheldObjectScanner()


def calc_angle(a, b, c):
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    cos_ang = (ba[0] * bc[0] + ba[1] * bc[1]) / max(math.hypot(*ba) * math.hypot(*bc), 1.0)
    return int(math.degrees(math.acos(max(-1.0, min(1.0, cos_ang)))))


BODY_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

last_left_hand = None
last_right_hand = None
left_missing_frames = 0
right_missing_frames = 0
MAX_HOLD_FRAMES = 15
last_scale = 1.0

print("FULL 3D ROOM LIDAR + AI ROBOT MOCAP LAB Chalu!")
print("Controls: 'r' = Full 3D Room Re-Scan | 'b' = Lock Clean Room Background | 'q' = Quit")

with mp_holistic.Holistic(
    model_complexity=0,
    refine_face_landmarks=False,
    smooth_landmarks=True,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
) as holistic:
    while cap.isOpened():
        t_start = time.perf_counter()

        cap.grab()
        success, real_frame = cap.retrieve()
        if not success:
            break

        real_frame = cv2.flip(real_frame, 1)
        real_frame = cv2.resize(real_frame, (640, 480))
        clean_scan_frame = real_frame.copy()
        h, w, _ = real_frame.shape

        rgb_frame = cv2.cvtColor(real_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = holistic.process(rgb_frame)
        rgb_frame.flags.writeable = True

        # Human Mask banayein taaki peeche ka poora kamra (bed, chair, door, walls) 3D wireframe mein scan ho sake
        human_mask = np.zeros((h, w), dtype=np.uint8)
        pts = {}
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            for idx, landmark in enumerate(lm):
                pts[idx] = body_stabilizer.update(idx, landmark.x * w, landmark.y * h)

            # Body torso & limbs ko mask mein mark karein taaki room scan mein double ghost na bane
            torso_poly = np.array([pts[11], pts[12], pts[24], pts[23]], np.int32)
            cv2.fillConvexPoly(human_mask, torso_poly, 255)
            for s_idx, e_idx in BODY_CONNECTIONS:
                cv2.line(human_mask, pts[s_idx], pts[e_idx], 255, 48)
            cv2.circle(human_mask, pts[0], 55, 255, -1)

        # 1. POORA KAMRA 3D WIREFRAME / LIDAR ENVIRONMENT MEIN SCAN KAREIN!
        robot_lab = room_scanner.get_room_frame(clean_scan_frame, human_mask)

        if results.left_hand_landmarks:
            last_left_hand = results.left_hand_landmarks
            left_missing_frames = 0
        else:
            left_missing_frames += 1

        if results.right_hand_landmarks:
            last_right_hand = results.right_hand_landmarks
            right_missing_frames = 0
        else:
            right_missing_frames += 1

        if results.pose_landmarks:
            # WINDOW 1 (HOST): Stabilized Skeleton
            for s_idx, e_idx in BODY_CONNECTIONS:
                cv2.line(real_frame, pts[s_idx], pts[e_idx], (255, 140, 0), 2, cv2.LINE_AA)
            for j_idx in JOINTS:
                cv2.circle(real_frame, pts[j_idx], 4, (0, 255, 255), -1, cv2.LINE_AA)

            # WINDOW 2 (ROBOT INSIDE 3D SCANNED ROOM)
            l_sh, r_sh = pts[11], pts[12]
            l_hip, r_hip = pts[23], pts[24]

            torso_h = abs(((l_hip[1] + r_hip[1]) / 2.0) - ((l_sh[1] + r_sh[1]) / 2.0))
            if torso_h > 30:
                target_s = max(0.55, min(1.5, torso_h / 185.0))
                if abs(target_s - last_scale) > 0.04:
                    last_scale = last_scale * 0.7 + target_s * 0.3
            scale = last_scale

            sh_diff_x = l_sh[0] - r_sh[0]
            turn_ratio = sh_diff_x / max(130.0 * scale, 1.0)
            is_back = (turn_ratio < -0.15) or (lm[0].visibility < 0.45)
            is_side = abs(turn_ratio) < 0.35

            # Floor Shadow inside 3D Room
            if 27 in pts and 28 in pts:
                sh_x = (pts[27][0] + pts[28][0]) // 2
                sh_y = min(h - 15, max(pts[27][1], pts[28][1]) + 12)
                cv2.ellipse(robot_lab, (sh_x, sh_y), (int(65 * scale), int(16 * scale)), 0, 0, 360, (0, 120, 150), 1)
                cv2.ellipse(robot_lab, (sh_x, sh_y), (int(45 * scale), int(10 * scale)), 0, 0, 360, (8, 8, 8), -1)

            # Spine & Neck
            neck_pt = ((l_sh[0] + r_sh[0]) // 2, (l_sh[1] + r_sh[1]) // 2)
            hip_pt = ((l_hip[0] + r_hip[0]) // 2, (l_hip[1] + r_hip[1]) // 2)
            head_center = ((pts[7][0] + pts[8][0]) // 2, (pts[7][1] + pts[8][1]) // 2)

            draw_robot_strut(robot_lab, hip_pt, neck_pt, (220, 130, 0), (255, 255, 255), max(3, int(4 * scale)))
            draw_robot_strut(robot_lab, neck_pt, head_center, (220, 130, 0), (255, 255, 255), max(3, int(3.5 * scale)))

            for s_idx, e_idx in BODY_CONNECTIONS:
                draw_robot_strut(robot_lab, pts[s_idx], pts[e_idx], (220, 130, 0), (255, 255, 255), max(3, int(4 * scale)))
            for j_idx in JOINTS:
                draw_servo_joint(robot_lab, pts[j_idx], max(4, int(6 * scale)))

            # Hands
            lh_pts = None
            if last_left_hand is not None and left_missing_frames <= MAX_HOLD_FRAMES:
                lh_pts = draw_stabilized_robot_hand(robot_lab, last_left_hand, pts[15], w, h, lhand_stabilizer, scale, is_ghost=(left_missing_frames > 0))
                if results.left_hand_landmarks:
                    for chain in FINGER_CHAINS:
                        for j in range(len(chain) - 1):
                            cv2.line(real_frame, lh_pts[chain[j]], lh_pts[chain[j + 1]], (0, 255, 0), 1, cv2.LINE_AA)
            else:
                draw_default_robot_hand(robot_lab, pts[15], pts[13], scale)

            rh_pts = None
            if last_right_hand is not None and right_missing_frames <= MAX_HOLD_FRAMES:
                rh_pts = draw_stabilized_robot_hand(robot_lab, last_right_hand, pts[16], w, h, rhand_stabilizer, scale, is_ghost=(right_missing_frames > 0))
                if results.right_hand_landmarks:
                    for chain in FINGER_CHAINS:
                        for j in range(len(chain) - 1):
                            cv2.line(real_frame, rh_pts[chain[j]], rh_pts[chain[j + 1]], (0, 255, 0), 1, cv2.LINE_AA)
            else:
                draw_default_robot_hand(robot_lab, pts[16], pts[14], scale)

            # Handheld Any-Object 3D Mesh Scanner
            l_obj = universal_scanner.scan_any_object(clean_scan_frame, real_frame, robot_lab, pts[15], pts[13], lh_pts, scale, "L")
            r_obj = universal_scanner.scan_any_object(clean_scan_frame, real_frame, robot_lab, pts[16], pts[14], rh_pts, scale, "R")

            # Expressive 1:1 Face Reaction
            face_mode, rxn_label = draw_full_reaction_robot_face(
                real_frame, robot_lab, results.face_landmarks, pts, head_center, is_back, w, h, scale
            )

            # Telemetry HUD
            l_elbow_ang = calc_angle(pts[11], pts[13], pts[15])
            r_elbow_ang = calc_angle(pts[12], pts[14], pts[16])
            l_knee_ang = calc_angle(pts[23], pts[25], pts[27])
            r_knee_ang = calc_angle(pts[24], pts[26], pts[28])

            view_label = "VIEW: BACK (360)" if is_back else ("VIEW: SIDE" if is_side else "VIEW: FRONT")
            cv2.putText(robot_lab, f"L-ARM: {l_elbow_ang} deg", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 180), 1)
            cv2.putText(robot_lab, f"R-ARM: {r_elbow_ang} deg", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 180), 1)
            cv2.putText(robot_lab, f"L-LEG: {l_knee_ang} deg", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
            cv2.putText(robot_lab, f"R-LEG: {r_knee_ang} deg", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
            cv2.putText(robot_lab, f"RXN: {rxn_label}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.putText(robot_lab, f"{view_label} | 3D ROOM LIDAR", (365, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)
            obj_status = "HANDHELD 3D: LOCKED" if (l_obj or r_obj) else "ROOM MESH: ACTIVE"
            cv2.putText(robot_lab, obj_status, (410, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1)

        fps = int(1.0 / max(time.perf_counter() - t_start, 0.001))
        cv2.putText(real_frame, f"1. REAL ROOM & HOST [{fps} FPS] | 'r'=Scan Room, 'q'=Quit", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
        cv2.putText(robot_lab, "2. 3D SCANNED ROOM + AI ROBOT", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

        cv2.imshow("1. Real Room & Host", real_frame)
        cv2.imshow("2. 3D Scanned Room + AI Robot", robot_lab)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r') or key == ord('b'):
            room_scanner.get_room_frame(clean_scan_frame, human_mask, force_refresh=True)
            universal_scanner.lock_background(clean_scan_frame)
            print("[3D ROOM SCANNED] Poora kamra 3D wireframe mesh mein scan ho gaya!")
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
