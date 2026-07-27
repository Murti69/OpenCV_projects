import cv2
import mediapipe as mp
import numpy as np
import math

# ============================================================
# HAND TRACKING SETUP
# ============================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def is_pinching(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
    return distance < 0.05


# ============================================================
# 3D SHAPE DEFINITIONS
# ============================================================

def make_cube(size=1):
    s = size
    vertices = [
        (-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s),
        (-s, -s, s),  (s, -s, s),  (s, s, s),  (-s, s, s),
    ]
    edges = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7),
    ]
    return vertices, edges

def make_cylinder(segments=14, radius=1, height=1.6):
    vertices = []
    edges = []
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        vertices.append((radius * math.cos(angle), -height/2, radius * math.sin(angle)))
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        vertices.append((radius * math.cos(angle), height/2, radius * math.sin(angle)))

    for i in range(segments):
        edges.append((i, (i+1) % segments))
    for i in range(segments):
        edges.append((segments+i, segments+(i+1) % segments))
    for i in range(segments):
        edges.append((i, segments+i))

    return vertices, edges

def make_sphere(segments=14, rings=10, radius=1):
    vertices = []
    edges = []
    for r in range(rings + 1):
        lat = math.pi * (r / rings - 0.5)
        for s in range(segments):
            lon = 2 * math.pi * s / segments
            x = radius * math.cos(lat) * math.cos(lon)
            y = radius * math.sin(lat)
            z = radius * math.cos(lat) * math.sin(lon)
            vertices.append((x, y, z))

    for r in range(rings + 1):
        for s in range(segments):
            idx = r * segments + s
            next_in_ring = r * segments + (s + 1) % segments
            edges.append((idx, next_in_ring))
            if r < rings:
                idx_below = (r + 1) * segments + s
                edges.append((idx, idx_below))

    return vertices, edges


# ============================================================
# SCALE + ROTATION + PROJECTION MATH
# ============================================================

def scale_point(point, scale_x, scale_y, scale_z):
    x, y, z = point
    return (x * scale_x, y * scale_y, z * scale_z)

def rotate_y(point, angle):
    x, y, z = point
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    new_x = x * cos_a + z * sin_a
    new_z = -x * sin_a + z * cos_a
    return (new_x, y, new_z)

def rotate_x(point, angle):
    x, y, z = point
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    new_y = y * cos_a - z * sin_a
    new_z = y * sin_a + z * cos_a
    return (x, new_y, new_z)

def project(point, scale=100, distance=4):
    x, y, z = point
    denom = distance + z
    factor = distance / denom if denom != 0 else 1
    proj_x = x * factor * scale
    proj_y = y * factor * scale
    return (proj_x, proj_y)

def draw_wireframe(image, vertices_3d, edges, rotation_x, rotation_y,
                    scale_x, scale_y, scale_z, center_2d, color):
    projected_points = []
    for vertex in vertices_3d:
        scaled = scale_point(vertex, scale_x, scale_y, scale_z)
        rotated = rotate_y(scaled, rotation_y)
        rotated = rotate_x(rotated, rotation_x)
        px, py = project(rotated)
        projected_points.append((int(px + center_2d[0]), int(py + center_2d[1])))

    for (i, j) in edges:
        cv2.line(image, projected_points[i], projected_points[j], color, thickness=2)


# ============================================================
# 3D SHAPE INSTANCES
# ============================================================

cube_v, cube_e = make_cube(size=1)
cylinder_v, cylinder_e = make_cylinder()
sphere_v, sphere_e = make_sphere()

shapes_3d = [
    {"name": "cube", "vertices": cube_v, "edges": cube_e, "center_2d": (220, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (0, 255, 0)},
    {"name": "cylinder", "vertices": cylinder_v, "edges": cylinder_e, "center_2d": (640, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (0, 200, 255)},
    {"name": "sphere", "vertices": sphere_v, "edges": sphere_e, "center_2d": (1060, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (255, 100, 100)},
]

def find_3d_shape_at_point(x, y):
    for shape in shapes_3d:
        cx, cy = shape["center_2d"]
        distance = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        if distance < shape["grab_radius"]:
            return shape
    return None


# ============================================================
# CAMERA SETUP
# ============================================================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

success, first_frame = cap.read()
h, w, _ = first_frame.shape
print(f"Actual resolution: {w}x{h}")

selected_3d_shape = None
last_hand_pos = None
ROTATION_SENSITIVITY = 0.01
STRETCH_SENSITIVITY = 0.01
stretch_axis = None  # None = rotate mode; 'x'/'y'/'z' = stretch that axis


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
            pinching = is_pinching(hand_landmarks)
            index_tip = hand_landmarks.landmark[8]
            current_point = (int(index_tip.x * w), int(index_tip.y * h))
            gesture = "PINCH" if pinching else "OPEN"

    # Pinch-to-rotate OR pinch-to-stretch, depending on stretch_axis
    if gesture == "PINCH" and current_point is not None:
        if selected_3d_shape is None:
            selected_3d_shape = find_3d_shape_at_point(current_point[0], current_point[1])
            last_hand_pos = current_point
        else:
            dx = current_point[0] - last_hand_pos[0]
            dy = current_point[1] - last_hand_pos[1]

            if stretch_axis is not None:
                movement = (dx + dy) * STRETCH_SENSITIVITY
                if stretch_axis == 'x':
                    selected_3d_shape["scale_x"] = max(0.2, selected_3d_shape["scale_x"] + movement)
                elif stretch_axis == 'y':
                    selected_3d_shape["scale_y"] = max(0.2, selected_3d_shape["scale_y"] + movement)
                elif stretch_axis == 'z':
                    selected_3d_shape["scale_z"] = max(0.2, selected_3d_shape["scale_z"] + movement)
            else:
                selected_3d_shape["rot_y"] += dx * ROTATION_SENSITIVITY
                selected_3d_shape["rot_x"] += dy * ROTATION_SENSITIVITY

            last_hand_pos = current_point
    else:
        selected_3d_shape = None
        last_hand_pos = None

    # Draw everything
    display = frame.copy()

    for shape in shapes_3d:
        is_selected = (shape is selected_3d_shape)
        draw_color = (255, 255, 255) if is_selected else shape["color"]
        draw_wireframe(display, shape["vertices"], shape["edges"],
                       shape["rot_x"], shape["rot_y"],
                       shape["scale_x"], shape["scale_y"], shape["scale_z"],
                       shape["center_2d"], draw_color)
        cv2.circle(display, shape["center_2d"], shape["grab_radius"], (80, 80, 80), 1)
        cv2.putText(display, shape["name"].upper(),
                    (shape["center_2d"][0] - 50, shape["center_2d"][1] + 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if current_point is not None:
        cursor_color = (0, 255, 255) if gesture == "PINCH" else (200, 200, 200)
        cv2.circle(display, current_point, 10, cursor_color, 2)
        cv2.circle(display, current_point, 3, cursor_color, -1)

    mode_text = f"MODE: {'STRETCH ' + stretch_axis.upper() if stretch_axis else 'ROTATE'}"
    status = f"{gesture} | {mode_text}"
    if selected_3d_shape is not None:
        status += f" | Active: {selected_3d_shape['name']}"
    cv2.putText(display, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, "Press X / Y / Z to toggle stretch axis, same key again to return to rotate",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("Dome - 3D hand rotation + stretch test", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('x'):
        stretch_axis = 'x' if stretch_axis != 'x' else None
    elif key == ord('y'):
        stretch_axis = 'y' if stretch_axis != 'y' else None
    elif key == ord('z'):
        stretch_axis = 'z' if stretch_axis != 'z' else None

cap.release()
cv2.destroyAllWindows()