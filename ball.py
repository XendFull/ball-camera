import cv2
import numpy as np


ANGLES = np.linspace(0, 2 * np.pi, 24, endpoint=False)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES))).astype(np.float32)


def circle_crop(frame, circle, image_size):
    x, y, radius = circle
    side = max(2, round(2.35 * radius))
    crop = cv2.getRectSubPix(frame, (side, side), (float(x), float(y)))
    return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)


def rim_support(frame, circle):
    x, y, radius = circle
    offsets = radius * np.float32((0.77, 0.86, 1.10, 1.22))[:, None] * DIRECTIONS[:, None]
    pixels = cv2.remap(frame, x + offsets[0], y + offsets[1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    separation = pixels[2:].mean(axis=0) - pixels[:2].mean(axis=0)
    return float(np.maximum(np.mean(separation > 17, axis=0), np.mean(separation < -17, axis=0)).max())


def ball_circles(frame, *, live=False, roundness=None):
    height, width = frame.shape[:2]
    softened = cv2.GaussianBlur(frame, (5, 5), 0)
    gray = cv2.cvtColor(softened, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 20, 65)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)
    opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for level in (52, 78, 104):
        dark = cv2.inRange(gray, 0, level)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, opening)
        regions, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours.extend(regions)
    min_radius = max(7, (0.019 if live else 0.032) * min(width, height))
    max_radius = 0.48 * min(width, height)
    min_fill = roundness if roundness is not None else (0.57 if live else 0.68)
    min_support = 0.21 if live else 0.42
    circles = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if not min_radius <= radius <= max_radius:
            continue
        area = cv2.contourArea(contour)
        if area < min_fill * np.pi * radius**2 or x - radius < 0 or y - radius < 0:
            continue
        if x + radius >= width or y + radius >= height:
            continue
        circle = (x, y, radius)
        if rim_support(softened, circle) < min_support:
            continue
        if any(np.hypot(x - cx, y - cy) < 0.32 * max(radius, r) for cx, cy, r in circles):
            continue
        circles.append(circle)
        if len(circles) == (24 if live else 12):
            break
    if circles or live:
        return circles
    return ball_arcs(frame, live=False)


def ball_arcs(frame, *, live=True):
    # A shadow or highlight can interrupt a ball's outline while leaving a usable arc.
    height, width = frame.shape[:2]
    min_radius = max(7, (0.019 if live else 0.032) * min(width, height))
    max_radius = 0.48 * min(width, height)
    min_support = 0.21 if live else 0.42
    scale = min(1.0, 480 / max(width, height))
    reduced = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    arcs = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.25, minDist=max(12, min_radius * scale * 2),
                            param1=55 if live else 65, param2=22 if live else 27, minRadius=round(min_radius * scale),
                            maxRadius=round(max_radius * scale))
    if arcs is None:
        return []
    circles = []
    for x, y, radius in arcs[0, :12] / scale:
        circle = (float(x), float(y), float(radius))
        if radius <= x < width - radius and radius <= y < height - radius and rim_support(frame, circle) >= min_support:
            circles.append(circle)
    return circles


def dark_ball_circles(frame):
    """Find a round dark core when the outline touches a hand or shadow."""
    height, width = frame.shape[:2]
    scale = min(1.0, 300 / max(width, height))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    min_radius = max(6, 0.048 * min(gray.shape))
    max_radius = 0.34 * min(gray.shape)
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    candidates = []
    for level in (13, 18, 23, 30, 40):
        mask = cv2.inRange(gray, 0, level)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_5)
        peaks = (distance >= min_radius) & (distance <= max_radius) & (distance == cv2.dilate(distance, window))
        rows, columns = np.nonzero(peaks)
        strongest = np.argsort(distance[rows, columns])[-12:]
        for index in strongest:
            y, x = rows[index], columns[index]
            radius = float(distance[y, x]) * 1.12 / scale
            cx, cy = float(x) / scale, float(y) / scale
            if not (radius <= cx < width - radius and radius <= cy < height - radius):
                continue
            circle = (cx, cy, radius)
            support = rim_support(frame, circle)
            if support >= 0.18:
                candidates.append((support, circle))

    circles = []
    for _, circle in sorted(candidates, reverse=True):
        x, y, radius = circle
        if any(np.hypot(x - a, y - b) < 0.25 * radius and abs(radius - r) < 0.17 * radius
               for a, b, r in circles):
            continue
        circles.append(circle)
        if len(circles) == 16:
            break
    return circles


def training_photo(photo):
    height, width = photo.shape[:2]
    scale = min(1.0, 720 / max(width, height))
    if scale < 1:
        photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = photo.shape[:2]
    return photo


def training_circle(photo):
    height, width = photo.shape[:2]
    circles = ball_circles(photo)
    center_x, center_y = width / 2, height / 2
    if circles:
        circle = max(circles, key=lambda c: c[2] * (0.22 + rim_support(photo, c)) -
                     0.20 * np.hypot(c[0] - center_x, c[1] - center_y))
        if circle[2] >= 0.047 * min(width, height) and rim_support(photo, circle) >= 0.55:
            return circle
    return None


def ball_training_crop(photo, image_size):
    photo = training_photo(photo)
    height, width = photo.shape[:2]
    circle = training_circle(photo)
    if circle is None:
        circle = (width / 2, height / 2, 0.42 * min(width, height))
    return circle_crop(photo, circle, image_size)


def ball_photo_examples(photo, image_size):
    photo = training_photo(photo)
    height, width = photo.shape[:2]
    circle = training_circle(photo)
    if circle is None:
        return circle_crop(photo, (width / 2, height / 2, 0.42 * min(width, height)), image_size), None
    x, y, radius = circle
    positive = circle_crop(photo, circle, image_size)
    for ratio in (0.87, 0.55):
        half = min(round(radius * ratio), width // 4, height // 4)
        options = []
        for cx in (half, width // 2, width - half):
            for cy in (half, height // 2, height - half):
                distance_x = max(0, abs(cx - x) - half)
                distance_y = max(0, abs(cy - y) - half)
                if np.hypot(distance_x, distance_y) < radius * 1.45:
                    continue
                patch = photo[cy - half:cy + half, cx - half:cx + half]
                texture = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std()
                options.append((texture, patch))
        if options:
            background = max(options, key=lambda choice: choice[0])[1]
            return positive, cv2.resize(background, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return positive, None


def ball_backgrounds(count, image_size):
    rng = np.random.default_rng(360)
    samples = []
    for index in range(count):
        color = rng.integers(35, 225, size=3)
        sample = np.empty((image_size, image_size, 3), dtype=np.uint8)
        gradient = np.linspace(-23, 23, image_size) * rng.uniform(-1, 1)
        sample[:] = np.clip(color + gradient[:, None, None], 0, 255).astype(np.uint8)
        ink = tuple(int(channel) for channel in rng.integers(15, 240, size=3))
        center = (image_size // 2, image_size // 2)
        radius = round(image_size * rng.uniform(0.36, 0.44))
        if index % 3 == 0:
            cv2.circle(sample, center, radius, ink, 2, cv2.LINE_AA)
        elif index % 3 == 1:
            cv2.rectangle(sample, (6, 6), (image_size - 7, image_size - 7), ink, cv2.FILLED)
        else:
            cv2.line(sample, (0, 6), (image_size - 1, image_size - 8), ink, 3, cv2.LINE_AA)
        samples.append(sample)
    return samples


def ball_variations(photo, rng):
    size = len(photo)
    for index in range(5):
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-19, 19), rng.uniform(0.86, 1.13))
        matrix[:, 2] += rng.uniform(-2.5, 2.5, 2)
        sample = cv2.warpAffine(photo, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)
        if index < 2:
            sample = sample.astype(np.float32) * rng.uniform(0.6, 1.25)
        else:
            span = int(rng.choice((3, 5, 7)))
            blur = (span, 1) if rng.random() < 0.5 else (1, span)
            sample = cv2.blur(sample, blur).astype(np.float32)
            midpoint = rng.uniform(22, 155)
            sample = (sample - midpoint) * rng.uniform(0.37, 0.82) + midpoint
        yield np.clip(sample, 0, 255).astype(np.uint8)


class BallMotion:
    """Follow features inside a confirmed ball for a few missed frames."""

    def __init__(self):
        self.equalizer = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.state = None

    def gray(self, frame):
        return self.equalizer.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    def confirm(self, frame, circle):
        gray = self.gray(frame)
        x, y, radius = circle
        mask = np.zeros_like(gray)
        cv2.circle(mask, (round(x), round(y)), round(radius * 0.68), 255, cv2.FILLED)
        points = cv2.goodFeaturesToTrack(gray, maxCorners=30, qualityLevel=0.018, minDistance=4, mask=mask)
        self.state = (gray, points, circle, 0) if points is not None and len(points) >= 5 else None

    def advance(self, frame):
        if self.state is None:
            return None
        old, points, circle, misses = self.state
        self.state = None
        if misses >= 6 or old.shape != frame.shape[:2]:
            return None
        gray = self.gray(frame)
        moved, present, error = cv2.calcOpticalFlowPyrLK(old, gray, points, None, winSize=(21, 21), maxLevel=3)
        if moved is None:
            return None
        back, verified, _ = cv2.calcOpticalFlowPyrLK(gray, old, moved, None, winSize=(21, 21), maxLevel=3)
        if back is None:
            return None
        consistent = np.linalg.norm((back - points).reshape(-1, 2), axis=1) <= 1.6
        valid = (present.ravel() != 0) & (verified.ravel() != 0) & (error.ravel() < 29) & consistent
        if np.count_nonzero(valid) < 5:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(points[valid], moved[valid], method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.5, maxIters=100)
        if matrix is None or np.count_nonzero(inliers) < 5:
            return None
        x, y = matrix @ np.array((circle[0], circle[1], 1))
        change = np.linalg.norm(matrix[:, 0])
        radius = circle[2] * change
        height, width = gray.shape
        if not (0.79 <= change <= 1.25 and radius <= x < width - radius and radius <= y < height - radius):
            return None
        updated = (float(x), float(y), float(radius))
        self.state = (gray, moved[valid][inliers.ravel() != 0], updated, misses + 1)
        return updated
