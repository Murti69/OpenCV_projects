import cv2
import mediapipe as mp
import numpy as np
import mss

# ============================================================
# SETUP — runs once, before the camera loop starts
# ============================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def is_finger_extended(hand_landmarks, tip_id, pip_id):
    tip_y = hand_landmarks.landmark[tip_id].y
    pip_y = hand_landmarks.landmark[pip_id].y
    return tip_y < pip_y

def is_pinching(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
    return distance < 0.05

toolbox = [
    (10,  10, 60, 60,  "PEN",   "tool",  "pen"),
    (70,  10, 120, 60, "ERASE", "tool",  "erase"),
    (130, 10, 180, 60, "TEXT",  "tool",  "text"),
    (190, 10, 240, 60, "RECT",  "tool",  "rectangle"),
    (250, 10, 300, 60, "CIRC",  "tool",  "circle"),
    (310, 10, 360, 60, "LINE",  "tool",  "line"),
    (370, 10, 420, 60, "SCRN",  "tool",  "toggle_screen"),
    (10,  70, 45, 105, "",      "color", (0, 0, 255)),
    (50,  70, 85, 105, "",      "color", (0, 255, 0)),
    (90,  70, 125, 105, "",     "color", (255, 0, 0)),
    (130, 70, 165, 105, "",     "color", (0, 255, 255)),
]

current_tool = "pen"
current_color = (0, 0, 255)

typing_lines = [""]
text_position = (250, 250)
font_choice = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1.0
LINE_HEIGHT = 40

dragging_text = False
drag_offset = (0, 0)

shape_tools = ["rectangle", "circle", "line"]
shape_start_point = None
shapes_list = []

selected_shape_index = None
active_handle = None
drag_start_offset = None

screen_share_active = False
sct = mss.MSS()
monitor = sct.monitors[1]


# ============================================================
# DRAWING / HIT-TEST FUNCTIONS
# ============================================================

def draw_toolbox(image):
    for (x1, y1, x2, y2, label, action_type, value) in toolbox:
        if action_type == "color":
            cv2.rectangle(image, (x1, y1), (x2, y2), value, -1)
        else:
            box_color = (0, 150, 0) if (value == "toggle_screen" and screen_share_active) else (60, 60, 60)
            cv2.rectangle(image, (x1, y1), (x2, y2), box_color, -1)
            cv2.putText(image, label, (x1 + 3, y1 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 1)

def check_toolbox_hit(fx, fy):
    global current_tool, current_color, text_position, typing_lines, screen_share_active
    for (x1, y1, x2, y2, label, action_type, value) in toolbox:
        if x1 < fx < x2 and y1 < fy < y2:
            if action_type == "color":
                current_color = value
            elif action_type == "tool":
                if value == "toggle_screen":
                    screen_share_active = not screen_share_active
                else:
                    current_tool = value
                    if value == "text":
                        text_position = (250, 250)
                        typing_lines = [""]

def draw_typing_preview(image):
    y_offset = 0
    for line in typing_lines:
        line_pos = (text_position[0], text_position[1] + y_offset)
        cv2.putText(image, line, line_pos, font_choice, font_scale, current_color, 2)
        y_offset += LINE_HEIGHT

def stamp_text_to_canvas():
    y_offset = 0
    for line in typing_lines:
        if line != "":
            line_pos = (text_position[0], text_position[1] + y_offset)
            cv2.putText(canvas, line, line_pos, font_choice, font_scale, current_color, 2)
        y_offset += LINE_HEIGHT

def draw_all_shapes(image):
    for shape in shapes_list:
        if shape["type"] == "rectangle":
            cv2.rectangle(image, shape["point1"], shape["point2"], shape["color"], thickness=3)
        elif shape["type"] == "circle":
            cv2.ellipse(image, shape["center"], (shape["radius_x"], shape["radius_y"]),
                        0, 0, 360, shape["color"], thickness=3)
        elif shape["type"] == "line":
            cv2.line(image, shape["point1"], shape["point2"], shape["color"], thickness=3)

def find_shape_at_point(x, y):
    for i in reversed(range(len(shapes_list))):
        shape = shapes_list[i]
        if shape["type"] == "rectangle":
            x1, y1 = shape["point1"]
            x2, y2 = shape["point2"]
            if min(x1, x2) < x < max(x1, x2) and min(y1, y2) < y < max(y1, y2):
                return i
        elif shape["type"] == "circle":
            cx, cy = shape["center"]
            rx, ry = shape["radius_x"], shape["radius_y"]
            if rx > 0 and ry > 0:
                if ((x - cx) ** 2 / rx ** 2) + ((y - cy) ** 2 / ry ** 2) <= 1:
                    return i
        elif shape["type"] == "line":
            x1, y1 = shape["point1"]
            x2, y2 = shape["point2"]
            denom = max(1, (((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5))
            dist = abs((x2 - x1) * (y - y1) - (x1 - x) * (y2 - y)) / denom
            if dist < 10:
                return i
    return None

def get_shape_handles(shape):
    if shape["type"] == "circle":
        cx, cy = shape["center"]
        rx, ry = shape["radius_x"], shape["radius_y"]
        return {
            "center": (cx, cy), "right": (cx + rx, cy), "left": (cx - rx, cy),
            "bottom": (cx, cy + ry), "top": (cx, cy - ry),
        }
    elif shape["type"] == "rectangle":
        x1, y1 = shape["point1"]
        x2, y2 = shape["point2"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return {
            "center": (cx, cy), "corner_tl": (x1, y1), "corner_br": (x2, y2),
            "corner_tr": (x2, y1), "corner_bl": (x1, y2),
        }
    elif shape["type"] == "line":
        x1, y1 = shape["point1"]
        x2, y2 = shape["point2"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return {"center": (cx, cy), "endpoint1": (x1, y1), "endpoint2": (x2, y2)}
    return {}

def draw_handles(image, shape):
    handles = get_shape_handles(shape)
    for name, (hx, hy) in handles.items():
        color = (0, 255, 255) if name == "center" else (255, 255, 255)
        cv2.circle(image, (int(hx), int(hy)), 6, color, -1)

def find_handle_at_point(shape, x, y, grab_radius=15):
    handles = get_shape_handles(shape)
    for name, (hx, hy) in handles.items():
        distance = ((x - hx) ** 2 + (y - hy) ** 2) ** 0.5
        if distance < grab_radius:
            return name
    return None

def get_screen_frame(target_w, target_h):
    screenshot = sct.grab(monitor)
    img = np.array(screenshot)
    img = img[:, :, :3]
    img = cv2.resize(img, (target_w, target_h))
    return img


# ============================================================
# MOUSE HANDLING
# ============================================================

def mouse_callback(event, x, y, flags, param):
    global dragging_text, text_position, drag_offset

    if event == cv2.EVENT_LBUTTONDOWN:
        check_toolbox_hit(x, y)
        if current_tool == "text":
            tx, ty = text_position
            if tx - 10 < x < tx + 250 and ty - 30 < y < ty + (LINE_HEIGHT * len(typing_lines)):
                dragging_text = True
                drag_offset = (x - tx, y - ty)

    elif event == cv2.EVENT_MOUSEMOVE:
        if dragging_text:
            text_position = (x - drag_offset[0], y - drag_offset[1])

    elif event == cv2.EVENT_LBUTTONUP:
        dragging_text = False


# ============================================================
# CAMERA + CANVAS SETUP
# ============================================================

cap = cv2.VideoCapture(0)
success, first_frame = cap.read()
h, w, _ = first_frame.shape

canvas = np.zeros((h, w, 3), dtype=np.uint8)
prev_point = None

window_name = "Dome - prototype"
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse_callback)


# ============================================================
# MAIN LOOP
# ============================================================

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture = "NO HAND"
    current_point = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            index_up = is_finger_extended(hand_landmarks, 8, 6)
            middle_up = is_finger_extended(hand_landmarks, 12, 10)
            ring_up = is_finger_extended(hand_landmarks, 16, 14)
            pinky_up = is_finger_extended(hand_landmarks, 20, 18)
            pinching = is_pinching(hand_landmarks)

            index_tip = hand_landmarks.landmark[8]
            current_point = (int(index_tip.x * w), int(index_tip.y * h))

            if pinching:
                gesture = "SELECT"
            elif index_up and middle_up and not ring_up and not pinky_up:
                gesture = "ERASE"
            elif index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "DRAW"
            elif not index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "IDLE"
            else:
                gesture = "UNKNOWN"

    if gesture == "DRAW" and current_point is not None:
        check_toolbox_hit(current_point[0], current_point[1])

    # Pen / eraser
    if gesture == "DRAW" and current_tool == "pen" and current_point is not None:
        if prev_point is not None:
            cv2.line(canvas, prev_point, current_point, current_color, thickness=5)
        prev_point = current_point
    elif gesture == "ERASE" and current_point is not None:
        if prev_point is not None:
            cv2.line(canvas, prev_point, current_point, (0, 0, 0), thickness=30)
        prev_point = current_point
    else:
        prev_point = None

    # Shape creation
    if current_tool in shape_tools:
        if gesture == "DRAW" and current_point is not None:
            if shape_start_point is None:
                shape_start_point = current_point
        else:
            if shape_start_point is not None and current_point is not None:
                if current_tool == "rectangle":
                    shapes_list.append({"type": "rectangle", "point1": shape_start_point,
                                        "point2": current_point, "color": current_color})
                elif current_tool == "circle":
                    radius = int(((current_point[0] - shape_start_point[0]) ** 2 +
                                  (current_point[1] - shape_start_point[1]) ** 2) ** 0.5)
                    shapes_list.append({"type": "circle", "center": shape_start_point,
                                        "radius_x": radius, "radius_y": radius, "color": current_color})
                elif current_tool == "line":
                    shapes_list.append({"type": "line", "point1": shape_start_point,
                                        "point2": current_point, "color": current_color})
                current_tool = "pen"
            shape_start_point = None

    # Selection + resize/move via pinch
    if gesture == "SELECT" and current_point is not None:
        if selected_shape_index is None:
            idx = find_shape_at_point(current_point[0], current_point[1])
            if idx is not None:
                selected_shape_index = idx
        else:
            shape = shapes_list[selected_shape_index]
            if active_handle is None:
                active_handle = find_handle_at_point(shape, current_point[0], current_point[1])
                if active_handle == "center":
                    handles = get_shape_handles(shape)
                    cx, cy = handles["center"]
                    drag_start_offset = (current_point[0] - cx, current_point[1] - cy)
            else:
                if shape["type"] == "circle":
                    cx, cy = shape["center"]
                    if active_handle == "right":
                        shape["radius_x"] = max(5, abs(current_point[0] - cx))
                    elif active_handle == "left":
                        shape["radius_x"] = max(5, abs(cx - current_point[0]))
                    elif active_handle == "bottom":
                        shape["radius_y"] = max(5, abs(current_point[1] - cy))
                    elif active_handle == "top":
                        shape["radius_y"] = max(5, abs(cy - current_point[1]))
                    elif active_handle == "center":
                        shape["center"] = (current_point[0] - drag_start_offset[0],
                                            current_point[1] - drag_start_offset[1])
                elif shape["type"] == "rectangle":
                    if active_handle == "corner_tl":
                        shape["point1"] = current_point
                    elif active_handle == "corner_br":
                        shape["point2"] = current_point
                    elif active_handle == "corner_tr":
                        shape["point1"] = (shape["point1"][0], current_point[1])
                        shape["point2"] = (current_point[0], shape["point2"][1])
                    elif active_handle == "corner_bl":
                        shape["point1"] = (current_point[0], shape["point1"][1])
                        shape["point2"] = (shape["point2"][0], current_point[1])
                    elif active_handle == "center":
                        x1, y1 = shape["point1"]
                        x2, y2 = shape["point2"]
                        new_cx = current_point[0] - drag_start_offset[0]
                        new_cy = current_point[1] - drag_start_offset[1]
                        width, height = x2 - x1, y2 - y1
                        shape["point1"] = (new_cx - width // 2, new_cy - height // 2)
                        shape["point2"] = (new_cx + width // 2, new_cy + height // 2)
                elif shape["type"] == "line":
                    if active_handle == "endpoint1":
                        shape["point1"] = current_point
                    elif active_handle == "endpoint2":
                        shape["point2"] = current_point
                    elif active_handle == "center":
                        x1, y1 = shape["point1"]
                        x2, y2 = shape["point2"]
                        new_cx = current_point[0] - drag_start_offset[0]
                        new_cy = current_point[1] - drag_start_offset[1]
                        dx, dy = (x2 - x1) // 2, (y2 - y1) // 2
                        shape["point1"] = (new_cx - dx, new_cy - dy)
                        shape["point2"] = (new_cx + dx, new_cy + dy)
    else:
        selected_shape_index = None
        active_handle = None
        drag_start_offset = None

    # Background selection — webcam or live screen
    if screen_share_active:
        background = get_screen_frame(w, h)
    else:
        background = frame

    combined = cv2.addWeighted(background, 0.7, canvas, 0.7, 0)

    draw_all_shapes(combined)

    if selected_shape_index is not None:
        draw_handles(combined, shapes_list[selected_shape_index])

    if current_tool in shape_tools and shape_start_point is not None and current_point is not None:
        if current_tool == "rectangle":
            cv2.rectangle(combined, shape_start_point, current_point, current_color, thickness=2)
        elif current_tool == "circle":
            radius = int(((current_point[0] - shape_start_point[0]) ** 2 +
                          (current_point[1] - shape_start_point[1]) ** 2) ** 0.5)
            cv2.circle(combined, shape_start_point, radius, current_color, thickness=2)
        elif current_tool == "line":
            cv2.line(combined, shape_start_point, current_point, current_color, thickness=2)

    draw_toolbox(combined)

    if current_tool == "text":
        draw_typing_preview(combined)

    # === NEW: always-visible cursor showing exactly where your fingertip is ===
    if current_point is not None:
        if gesture == "DRAW":
            cursor_color = (0, 255, 0)      # green
        elif gesture == "ERASE":
            cursor_color = (0, 0, 255)      # red
        elif gesture == "SELECT":
            cursor_color = (0, 255, 255)    # yellow
        else:
            cursor_color = (200, 200, 200)  # gray (idle/unknown)
        cv2.circle(combined, current_point, 12, cursor_color, 2)   # outer ring
        cv2.circle(combined, current_point, 3, cursor_color, -1)   # center dot

    status_text = f"{gesture} | {current_tool}"
    if screen_share_active:
        status_text += " | SCREEN SHARE ON"
    if selected_shape_index is not None:
        status_text += " | SELECTED (Backspace to delete)"
    cv2.putText(combined, status_text, (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow(window_name, combined)

    key = cv2.waitKeyEx(1)

    if current_tool == "text":
        if key == 13:
            stamp_text_to_canvas()
            typing_lines = [""]
        elif key == 8:
            if typing_lines[-1] == "" and len(typing_lines) > 1:
                typing_lines.pop()
            else:
                typing_lines[-1] = typing_lines[-1][:-1]
        elif key == 9:
            typing_lines.append("")
        elif key == 27:
            current_tool = "pen"
            typing_lines = [""]
        elif key != -1 and 32 <= key < 256:
            typing_lines[-1] += chr(key)
    else:
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            shapes_list = []
            selected_shape_index = None
        elif key == 8 and selected_shape_index is not None:
            shapes_list.pop(selected_shape_index)
            selected_shape_index = None
            active_handle = None
        elif key == ord('1'):
            current_tool = "pen"
        elif key == ord('2'):
            current_tool = "erase"
        elif key == ord('3'):
            current_tool = "text"
            text_position = (250, 250)
            typing_lines = [""]
        elif key == ord('s'):
            screen_share_active = not screen_share_active
        elif key == ord('r'):
            current_color = (0, 0, 255)
        elif key == ord('g'):
            current_color = (0, 255, 0)
        elif key == ord('b'):
            current_color = (255, 0, 0)

cap.release()
cv2.destroyAllWindows()