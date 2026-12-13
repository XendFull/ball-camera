from itertools import combinations
from uuid import uuid4

import cv2
import numpy as np


def frame_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    outlines = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 18, 55)
    return cv2.morphologyEx(outlines, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))


def lens_boxes(outlines):
    frame_height, frame_width = outlines.shape
    contours, _ = cv2.findContours(outlines, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rims = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(contour)
        if not (0.06 * frame_width <= width <= 0.4 * frame_width and
                0.05 * frame_height <= height and 0.65 <= width / height <= 2.6):
            continue
        if cv2.contourArea(contour) < 0.43 * width * height:
            continue
        center = (x + width / 2, y + height / 2)
        if any(abs(center[0] - (a + w / 2)) < width * 0.2 and
               abs(center[1] - (b + h / 2)) < height * 0.2 for (a, b, w, h), _ in rims):
            continue
        rims.append(((x, y, width, height), contour))
        if len(rims) == 16:
            break
    return rims


def frame_crop(outlines, box, image_size):
    left, top, right, bottom = box
    margin = max(2, round((right - left) * 0.055))
    height, width = outlines.shape
    crop = outlines[max(0, top - margin):min(height, bottom + margin),
                    max(0, left - margin):min(width, right + margin)]
    crop = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def oriented_crop(outlines, axes, bounds):
    left, top, right, bottom = bounds
    transform = np.column_stack((axes, (-left, -top)))
    size = (max(1, int(np.ceil(right - left))), max(1, int(np.ceil(bottom - top))))
    return cv2.warpAffine(outlines, transform, size, flags=cv2.INTER_LINEAR)


def lens_pair(outlines, left, right):
    (lx, ly, lw, lh), left_contour = left
    (rx, ry, rw, rh), right_contour = right
    dx = rx + rw / 2 - lx - lw / 2
    dy = ry + rh / 2 - ly - lh / 2
    if not (0.65 * min(lw, rw) <= dx <= 2.1 * max(lw, rw) and abs(dy) < 0.55 * dx and
            min(lw, rw) >= 0.60 * max(lw, rw) and min(lh, rh) >= 0.60 * max(lh, rh)):
        return None

    axes = np.array(((dx, dy), (-dy, dx))) / np.hypot(dx, dy)
    left_xy = left_contour.reshape(-1, 2) @ axes.T
    right_xy = right_contour.reshape(-1, 2) @ axes.T
    lx1, ly1 = left_xy.min(axis=0)
    lx2, ly2 = left_xy.max(axis=0)
    rx1, ry1 = right_xy.min(axis=0)
    rx2, ry2 = right_xy.max(axis=0)
    gap = rx1 - lx2
    if not 2 <= gap <= 0.7 * min(lx2 - lx1, rx2 - rx1):
        return None

    lens_height = min(ly2 - ly1, ry2 - ry1)
    bridge_top = max(ly1, ry1) - 0.08 * lens_height
    bridge_bottom = min(ly1, ry1) + 0.73 * lens_height
    bridge = oriented_crop(outlines, axes, (lx2, bridge_top, rx1, bridge_bottom))
    coverage = (bridge >= 48).any(axis=0).mean()
    if coverage < 0.50:
        return None
    bounds = (lx1, min(ly1, ry1), rx2, max(ly2, ry2))
    return coverage, axes, bounds, (left_contour, right_contour)


def lens_crops(frame, image_size):
    outlines = frame_edges(frame)
    rims = sorted(lens_boxes(outlines), key=lambda rim: rim[0])
    matches = [pair for left, right in combinations(rims, 2)
               if (pair := lens_pair(outlines, left, right)) is not None]

    crops = []
    for _, axes, bounds, contours in sorted(matches, key=lambda match: match[0], reverse=True)[:8]:
        x1, y1, x2, y2 = bounds
        polygon = np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2))) @ axes
        margin = max(2, round((x2 - x1) * 0.055))
        view = oriented_crop(outlines, axes, (x1 - margin, y1 - margin, x2 + margin, y2 + margin))
        view = cv2.resize(view, (image_size, image_size), interpolation=cv2.INTER_AREA)
        crops.append((polygon.round().astype(np.int32), cv2.cvtColor(view, cv2.COLOR_GRAY2BGR), contours))
    return crops


def centered_lenses(frame, image_size):
    height, width = frame.shape[:2]
    center = np.array((width / 2, height / 2))
    reach = np.array((width * 0.29, height * 0.21))
    nearby = []
    for polygon, crop, _ in lens_crops(frame, image_size):
        distance = np.linalg.norm((polygon.mean(axis=0) - center) / reach)
        if distance <= 0.65 and np.all(np.abs(polygon - center) <= reach):
            nearby.append((distance, polygon, crop))
    return min(nearby, key=lambda match: match[0]) if nearby else None


def calibration_guide(frame):
    height, width = frame.shape[:2]
    half_width = round(width * 0.20)
    half_height = min(round(half_width / 3.25), round(height * 0.22))
    return (width // 2 - half_width, height // 2 - half_height,
            width // 2 + half_width, height // 2 + half_height)


def rim_regions(shape):
    height, width = shape
    top, bottom = round(height * 0.12), round(height * 0.88)
    left = np.s_[top:bottom, round(width * 0.06):round(width * 0.46)]
    right = np.s_[top:bottom, round(width * 0.54):round(width * 0.94)]
    bridge = np.s_[top:round(height * 0.72), round(width * 0.41):round(width * 0.59)]
    return left, right, bridge


def guided_sample(frame, guide, image_size):
    crop = frame_crop(frame_edges(frame), guide, image_size)
    edges = crop[..., 0]
    left, right, bridge = rim_regions(edges.shape)
    if (np.count_nonzero(edges[left] >= 32) < 15 or np.count_nonzero(edges[right] >= 32) < 15 or
            np.count_nonzero(edges[bridge] >= 32) < 3):
        return None
    x1, y1, x2, y2 = guide
    polygon = np.int32(((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
    return 0.0, polygon, crop


def rim_signature(edges):
    softened = cv2.GaussianBlur(edges, (9, 9), 2.0).ravel().astype(np.float32)
    return softened / max(np.linalg.norm(softened), 1.0)


def aligned_rim_score(edges, template, region, x, y):
    rows, columns = region
    margin = max(1, round(template.shape[1] * 0.025))
    height, width = edges.shape
    view = edges[max(0, y + rows.start - margin):min(height, y + rows.stop + margin),
                 max(0, x + columns.start - margin):min(width, x + columns.stop + margin)]
    scores = cv2.matchTemplate(view, template[region], cv2.TM_CCOEFF_NORMED)
    return float(scores.max())


class EyeglassesProfile:
    def __init__(self, path, image_size):
        self.path = path
        self.samples = np.empty((0, image_size, image_size), dtype=np.uint8)
        if path.is_file():
            samples = np.load(path, allow_pickle=False)
            if (not isinstance(samples, np.ndarray) or samples.ndim != 3 or
                    samples.shape[1:] != self.samples.shape[1:] or samples.dtype != np.uint8):
                raise ValueError(f"Invalid eyeglasses profile: {path}")
            self.samples = samples[-12:]
        self.signatures = [rim_signature(sample) for sample in self.samples]
        self.templates = self._make_templates()

    def compare(self, crops):
        signatures = np.stack([rim_signature(crop[..., 0]) for crop in crops])
        return (signatures @ np.stack(self.signatures).T).max(axis=1)

    def add(self, crop):
        sample = crop[..., 0]
        samples = np.concatenate((self.samples[-11:], sample[None]))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as file:
                np.save(file, samples, allow_pickle=False)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.samples = samples
        self.signatures = [*self.signatures[-11:], rim_signature(sample)]
        self.templates = self._make_templates()

    def _make_templates(self):
        templates = []
        for sample in self.samples[-4:]:
            for width in (65, 81, 96, 109, 125, 143, 167):
                height = round(width / 2.7)
                template = cv2.resize(sample, (width, height), interpolation=cv2.INTER_LINEAR)
                template = cv2.GaussianBlur(template, (3, 3), 0.85)
                left, right, bridge = rim_regions(template.shape)
                # Require two distinct rim patches and a visible bridge in each saved example.
                regions = (left, right, bridge)
                if all(template[region].std() >= 4 for region in regions):
                    templates.append((template, regions))
        return templates

    def match_partial_rims(self, frame):
        if not self.templates:
            return None
        height, width = frame.shape[:2]
        scale = min(1.0, 256 / width)
        edges = cv2.resize(frame_edges(frame), (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
        edges = cv2.GaussianBlur(edges, (3, 3), 0.85)
        best = None
        best_score = 0.57
        for template, regions in self.templates:
            h, w = template.shape
            if h > edges.shape[0] or w > edges.shape[1]:
                continue
            heatmap = cv2.matchTemplate(edges, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(heatmap)
            if score < best_score:
                continue
            left, right, bridge = (aligned_rim_score(edges, template, region, x, y) for region in regions)
            if min(left, right) >= 0.48 and bridge >= 0.31:
                best_score = score
                best = (x, y, template, regions[:2])
        if best is None:
            return None

        x, y, template, rims = best
        contours = []
        for rows, columns in rims:
            points = cv2.findNonZero((template[rows, columns] >= 24).astype(np.uint8))
            if points is None:
                return None
            points = (points + (x + columns.start, y + rows.start)) / scale
            contours.append(cv2.convexHull(points.round().astype(np.int32)))
        points = np.concatenate(contours)
        bx, by, bw, bh = cv2.boundingRect(points)
        polygon = np.int32(((bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)))
        return polygon, tuple(contours)


def rim_features(gray, contour):
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [contour], -1, 255, thickness=7)
    return cv2.goodFeaturesToTrack(gray, maxCorners=20, qualityLevel=0.015, minDistance=4, mask=mask)


class EyeglassesTracker:
    """Follow features on both rims between CNN detections."""

    def __init__(self):
        self.previous_gray = None
        self.rims = None

    def update(self, frame, recognize):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tracked = self._follow(gray)
        predicted = tracked[0] if tracked is not None else None
        match = recognize(frame, predicted)
        self.previous_gray = gray
        self.rims = tracked
        if match is None:
            return predicted.round().astype(np.int32) if predicted is not None else None

        polygon, contours = match
        left, right = (rim_features(gray, contour) for contour in contours)
        if left is not None and right is not None and min(len(left), len(right)) >= 3:
            self.rims = polygon.astype(np.float32), left, right
        return polygon

    def _follow(self, gray):
        if self.rims is None or self.previous_gray.shape != gray.shape:
            return None
        polygon, left, right = self.rims
        points = np.concatenate((left, right))
        is_left = np.arange(len(points)) < len(left)
        flow = {"winSize": (21, 21), "maxLevel": 3}
        moved, seen, error = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, points, None, **flow)
        if moved is None:
            return None
        returned, checked, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, moved, None, **flow)
        if returned is None:
            return None
        round_trip = np.linalg.norm((returned - points).reshape(-1, 2), axis=1)
        valid = (seen.ravel() != 0) & (checked.ravel() != 0) & (error.ravel() < 24) & (round_trip < 1.7)
        if np.count_nonzero(valid & is_left) < 3 or np.count_nonzero(valid & ~is_left) < 3:
            return None

        matrix, inliers = cv2.estimateAffinePartial2D(points[valid], moved[valid], method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.5, maxIters=100)
        if matrix is None:
            return None
        support = inliers.ravel().astype(bool)
        rim_ids = is_left[valid][support]
        if np.count_nonzero(rim_ids) < 3 or np.count_nonzero(~rim_ids) < 3:
            return None

        moved_polygon = cv2.transform(polygon[None], matrix)[0]
        frame_height, frame_width = gray.shape
        center_x, center_y = moved_polygon.mean(axis=0)
        scale = np.linalg.norm(matrix[:, 0])
        if not (0 <= center_x < frame_width and 0 <= center_y < frame_height and 0.75 <= scale <= 1.33):
            return None
        inlier_points = moved[valid][support]
        return moved_polygon, inlier_points[rim_ids], inlier_points[~rim_ids]


def render_example(rng, glasses):
    """Draw front views of eyeglass frames and similar-looking negative examples."""
    height, width = 144, 260
    shade = int(rng.integers(90, 247))
    ramp = np.linspace(-17, 10, width) * rng.uniform(-1, 1)
    noise = rng.normal(0, rng.uniform(0.5, 4), (height, width))
    gray = np.clip(shade + ramp + noise, 0, 255).astype(np.uint8)
    ink = int(rng.integers(5, shade - 55)) if rng.random() < 0.85 else min(255, shade + 70)
    stroke = int(rng.integers(2, 7))
    radius_x, radius_y = rng.uniform(33, 45), rng.uniform(21, 34)
    gap = rng.uniform(10, 30)
    middle_x, middle_y = 130, int(rng.integers(64, 80))
    centers = (middle_x - radius_x - gap / 2, middle_x + radius_x + gap / 2)
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    roundedness = rng.uniform(0.37, 1.05)
    bridge_y = round(middle_y - radius_y * rng.uniform(0.16, 0.57))
    distraction = int(rng.integers(0, 4)) if not glasses else -1
    boxes = []
    for index, center in enumerate(centers):
        shift_y = int(rng.integers(-3, 4))
        profile = roundedness if distraction != 1 or index == 0 else 1.8
        x = center + radius_x * np.sign(np.cos(theta)) * (np.abs(np.cos(theta)) ** profile)
        y = middle_y + shift_y + radius_y * np.sign(np.sin(theta)) * (np.abs(np.sin(theta)) ** profile)
        points = np.column_stack((x, y)).round().astype(np.int32)
        cv2.polylines(gray, [points], distraction != 2 or index == 0, ink, stroke, cv2.LINE_AA)
        boxes.append(cv2.boundingRect(points))
        if not glasses and distraction == 2:
            cv2.line(gray, tuple(points[8]), tuple(points[40]), ink, stroke, cv2.LINE_AA)

    x1 = round(middle_x - gap / 2 - radius_x * 0.22)
    x2 = round(middle_x + gap / 2 + radius_x * 0.22)
    rise = int(rng.integers(0, 6))
    if distraction == 3:
        bridge_y = round(middle_y + radius_y * 0.8)
    if glasses or distraction in (1, 2, 3):
        bridge = np.int32([(x1, bridge_y + rise), (middle_x - 3, bridge_y),
                           (middle_x + 3, bridge_y), (x2, bridge_y + rise)])
        cv2.polylines(gray, [bridge], False, ink, max(2, stroke - 1), cv2.LINE_AA)

    bx, by, bw, bh = boxes[1]
    lx, ly, lw, lh = boxes[0]
    if rng.random() < 0.65:
        for outer, sign in ((lx, -1), (bx + bw, 1)):
            end = (outer + sign * int(rng.integers(4, 19)), bridge_y - int(rng.integers(3, 14)))
            cv2.line(gray, (outer - sign * 3, bridge_y), end, ink, stroke, cv2.LINE_AA)
    bounds = (lx - stroke, min(ly, by) - stroke, bx + bw + stroke, max(ly + lh, by + bh) + stroke)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), bounds


def glasses_examples(image_size):
    rng = np.random.default_rng(151)
    groups = {}
    for label, is_glasses in (("background", False), ("eyeglasses", True)):
        samples = []
        for _ in range(256):
            photo, bounds = render_example(rng, is_glasses)
            samples.append(frame_crop(frame_edges(photo), bounds, image_size))
        groups[label] = samples
    return groups
