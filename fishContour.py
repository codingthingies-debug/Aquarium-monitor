import cv2
import numpy as np
import math
from collections import defaultdict


# ==========================
# WEBCAM
# ==========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()


# ==========================
# SETTINGS
# ==========================

MAX_FISH = 30

fish_memory = {}
tracks = defaultdict(list)

next_id = 0
background = None


# ==========================
# LOOP
# ==========================

while True:

    ret, frame = cap.read()

    if not ret or frame is None:
        print("ERROR: Could not read webcam frame.")
        break

    display = frame.copy()

    height, width = frame.shape[:2]


    # ==========================
    # CONTRAST
    # ==========================

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )


    # ==========================
    # GAUSSIAN BLUR
    # ==========================

    gray = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (11, 11),
        0
    )


    # ==========================
    # BACKGROUND
    # ==========================

    if background is None:

        background = gray.astype(np.float32)

        continue


    cv2.accumulateWeighted(
        gray,
        background,
        0.002
    )

    bg = cv2.convertScaleAbs(background)


    # ==========================
    # MOVEMENT
    # ==========================

    diff = cv2.absdiff(
        gray,
        bg
    )

    diff = cv2.normalize(
        diff,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    _, mask = cv2.threshold(
        diff,
        24,
        255,
        cv2.THRESH_BINARY
    )


    # ==================================================
    # FIND MAJORITY TANK COLOR
    # ==================================================

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]


    color_pixels = (
        (s > 70) &
        (v > 30) &
        (v < 245)
    )


    if np.count_nonzero(color_pixels) > 100:

        # Create histogram

        histogram = cv2.calcHist(
            [h],
            [0],
            color_pixels.astype(np.uint8),
            [180],
            [0, 180]
        )


        # Flatten histogram so indexing is safe

        histogram = histogram.ravel()


        # Find most common hue

        dominant_hue = int(
            np.argmax(histogram)
        )


        # FIXED LINE

        dominant_strength = float(
            histogram[dominant_hue]
        )


        total_color_pixels = np.count_nonzero(
            color_pixels
        )


        # Only filter if the color is
        # actually common

        if dominant_strength > total_color_pixels * 0.04:

            hue_distance = np.abs(
                h.astype(np.int16) -
                dominant_hue
            )


            # Hue wraps around 0/179

            hue_distance = np.minimum(
                hue_distance,
                180 - hue_distance
            )


            majority_color = (
                (hue_distance < 12) &
                (s > 90) &
                (v > 35)
            )


            mask[majority_color] = 0


    # ==========================
    # CLEAN MASK
    # ==========================

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )


    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )


    mask = cv2.dilate(
        mask,
        kernel,
        iterations=1
    )


    # ==========================
    # FIND CONTOURS
    # ==========================

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    detections = []


    for c in contours:

        area = cv2.contourArea(c)


        if area < 120 or area > 100000:
            continue


        x, y, w, h = cv2.boundingRect(c)


        if w < 8 or h < 5:
            continue


        cx = x + w // 2
        cy = y + h // 2


        perimeter = cv2.arcLength(
            c,
            True
        )


        contour = cv2.approxPolyDP(
            c,
            0.015 * perimeter,
            True
        )


        detections.append(
            (
                cx,
                cy,
                contour
            )
        )


    detections = sorted(
        detections,
        key=lambda x: cv2.contourArea(x[2]),
        reverse=True
    )[:MAX_FISH]


    # ==========================
    # TRACKING
    # ==========================

    current = {}

    used = set()


    for cx, cy, contour in detections:

        best = None

        best_dist = float("inf")


        for fid, pos in fish_memory.items():

            if fid in used:
                continue


            dist = math.sqrt(
                (cx - pos[0]) ** 2 +
                (cy - pos[1]) ** 2
            )


            if dist < best_dist and dist < 100:

                best_dist = dist
                best = fid


        if best is None:

            if next_id < MAX_FISH:

                best = next_id
                next_id += 1


        if best is not None:

            used.add(best)

            current[best] = (
                cx,
                cy
            )


            tracks[best].append(
                (cx, cy)
            )


            if len(tracks[best]) > 200:
                tracks[best].pop(0)


    fish_memory = current


    # ==========================
    # DISPLAY
    # ==========================

    mask_view = cv2.cvtColor(
        mask,
        cv2.COLOR_GRAY2BGR
    )


    mask_view = cv2.resize(
        mask_view,
        (width, height)
    )


    output = np.hstack(
        [display, mask_view]
    )


    cv2.imshow(
        "Fish Tracker",
        output
    )


    # ==========================
    # QUIT
    # ==========================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================
# CLEAN UP
# ==========================

cap.release()

cv2.destroyAllWindows()