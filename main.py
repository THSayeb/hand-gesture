import cv2
import numpy as np

# ── Canvas & state ────────────────────────────────────────────────────────
canvas = None          # Drawing layer
shape_x, shape_y = 320, 240   # Moving shape position
prev_cx, prev_cy = None, None  # Previous hand center
mode = "draw"          # Modes: draw | move | erase
trail = []             # Hand trail points

# ── Skin detection range (HSV) ────────────────────────────────────────────
LOWER_SKIN = np.array([0,  20,  70], dtype=np.uint8)
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)


def detect_hand(frame):
    """Detect hand using skin color filtering. Returns (mask, largest contour or None)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask, None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 3000:
        return mask, None

    return mask, largest


def count_fingers(contour, hull):
    """Estimate raised fingers via convexity defects."""
    try:
        defects = cv2.convexityDefects(contour, hull)
        if defects is None:
            return 0
        count = 0
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            depth = d / 256.0
            if depth > 20:   # significant defect → finger gap
                count += 1
        return min(count + 1, 5)   # fingers ≈ defects + 1
    except Exception:
        return 0


def draw_overlay(frame, mode, fingers):
    """Draw HUD on frame."""
    h, w = frame.shape[:2]

    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    mode_colors = {"draw": (0, 255, 180), "move": (0, 200, 255), "erase": (0, 80, 255)}
    color = mode_colors.get(mode, (255, 255, 255))

    cv2.putText(frame, f"MODE: {mode.upper()}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(frame, f"Fingers: {fingers}", (w - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 100), 2)

    # Bottom hint bar
    cv2.rectangle(frame, (0, h - 32), (w, h), (0, 0, 0), -1)
    hint = "D=Draw  M=Move Shape  E=Erase  C=Clear Canvas  Q=Quit"
    cv2.putText(frame, hint, (6, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    return frame


def main():
    global canvas, shape_x, shape_y, prev_cx, prev_cy, mode, trail

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot read from webcam.")
        cap.release()
        return

    h, w = frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)  # Black drawing canvas

    print("=" * 52)
    print("   Gesture Control with OpenCV")
    print("=" * 52)
    print("  D  →  Draw mode   (hand draws lines)")
    print("  M  →  Move mode   (hand moves shape)")
    print("  E  →  Erase mode  (hand erases drawing)")
    print("  C  →  Clear canvas")
    print("  Q  →  Quit")
    print("=" * 52)
    print("  Show your HAND to the webcam to interact!")
    print("=" * 52)

    fingers = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # Mirror for natural interaction
        h, w = frame.shape[:2]

        mask, contour = detect_hand(frame)

        cx, cy = None, None

        if contour is not None:
            # Bounding box
            x, y, bw, bh = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

            # Hand center
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

            # Convex hull & finger count
            hull_idx = cv2.convexHull(contour, returnPoints=False)
            hull_pts = cv2.convexHull(contour)
            cv2.drawContours(frame, [hull_pts], -1, (255, 100, 0), 2)
            fingers = count_fingers(contour, hull_idx)

            # Draw contour
            cv2.drawContours(frame, [contour], -1, (0, 180, 255), 1)

            # Trail
            if cx and cy:
                trail.append((cx, cy))
                if len(trail) > 30:
                    trail.pop(0)
                for i in range(1, len(trail)):
                    alpha = int(255 * i / len(trail))
                    cv2.line(frame, trail[i-1], trail[i], (0, alpha, 255), 2)

            # ── Gesture actions ───────────────────────────────────────────
            if cx and cy:
                if mode == "draw" and prev_cx is not None:
                    cv2.line(canvas, (prev_cx, prev_cy), (cx, cy), (0, 255, 180), 4)

                elif mode == "move" and prev_cx is not None:
                    dx = cx - prev_cx
                    dy = cy - prev_cy
                    shape_x = np.clip(shape_x + dx, 30, w - 30)
                    shape_y = np.clip(shape_y + dy, 30, h - 30)

                elif mode == "erase" and prev_cx is not None:
                    cv2.circle(canvas, (cx, cy), 25, (0, 0, 0), -1)

                prev_cx, prev_cy = cx, cy
        else:
            prev_cx, prev_cy = None, None
            trail.clear()

        # ── Compose output ────────────────────────────────────────────────

        # Blend canvas onto frame
        canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, canvas_mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY)
        frame[canvas_mask > 0] = canvas[canvas_mask > 0]

        # Draw moving shape (circle in MOVE mode, rect otherwise)
        if mode == "move":
            cv2.circle(frame, (shape_x, shape_y), 30, (0, 200, 255), -1)
            cv2.circle(frame, (shape_x, shape_y), 30, (255, 255, 255), 2)
        else:
            cv2.rectangle(frame,
                          (shape_x - 30, shape_y - 30),
                          (shape_x + 30, shape_y + 30),
                          (0, 200, 255), -1)
            cv2.rectangle(frame,
                          (shape_x - 30, shape_y - 30),
                          (shape_x + 30, shape_y + 30),
                          (255, 255, 255), 2)

        # Filtered/masked result window
        result = cv2.bitwise_and(frame, frame,
                                 mask=cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
                                 if np.any(canvas) else mask)
        skin_result = cv2.bitwise_and(frame, frame, mask=mask)

        frame = draw_overlay(frame, mode, fingers)

        cv2.imshow("Gesture Control", frame)
        cv2.imshow("Skin Mask", skin_result)

        # ── Keyboard input ────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('d'):
            mode = "draw";  print("Mode: Draw")
        elif key == ord('m'):
            mode = "move";  print("Mode: Move Shape")
        elif key == ord('e'):
            mode = "erase"; print("Mode: Erase")
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            print("Canvas cleared.")
        elif key == ord('q'):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    