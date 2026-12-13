import argparse
import os
import random
import sys
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ball import (
    BallMotion, ball_arcs, ball_backgrounds, ball_circles, ball_photo_examples, ball_training_crop, ball_variations,
    circle_crop, dark_ball_circles, rim_support,
)
from ball_dataset import general_ball_examples
from eyeglasses import (
    EyeglassesProfile, EyeglassesTracker, calibration_guide, centered_lenses, glasses_examples, guided_sample,
    lens_crops,
)


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "demo.pt"
GLASSES_MODEL = HERE / "eyeglasses.pt"
GLASSES_PROFILE = HERE / "glasses_profile.npy"
BALL_PHOTOS = HERE / "ball_photos"
BALL_MODEL = HERE / "ball.pt"
GENERAL_BALL_MODEL = HERE / "ball_general.pt"
GENERAL_BALL_EPOCHS = 18
IMAGE_SIZE = 48
MARKER_SIZE = 80
MARKER_X, MARKER_Y = 40, 125
FACE_X, FACE_Y, FACE_SIZE = 28, 12, 104
CARD_WIDTH, CARD_HEIGHT = 160, 225
DEMO_CARDS = (("blue_square", "Blue square"), ("orange_circle", "Orange circle"),
              ("background", "Custom object"))
PHOTO_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CARD_TAGS = {0, 1, 2}


def square_corners(x, y, size):
    right, bottom = x + size - 1, y + size - 1
    return np.float32([(x, y), (right, y), (right, bottom), (x, bottom)])


MARKER_CORNERS = square_corners(MARKER_X, MARKER_Y, MARKER_SIZE)
FACE_CORNERS = square_corners(FACE_X, FACE_Y, FACE_SIZE)
INPUT_CORNERS = square_corners(0, 0, IMAGE_SIZE)


class ObjectCNN(nn.Sequential):
    def __init__(self, class_count):
        super().__init__(
            nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, class_count),
        )


def image_tensor(images):
    rgb = np.ascontiguousarray(np.stack(images)[..., ::-1])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255)


def folder_images(folder):
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in PHOTO_EXTENSIONS:
            continue
        photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError(f"Could not read image: {path}")
        yield photo


def load_photos(root):
    if not root.is_dir():
        raise ValueError(f"Image folder does not exist: {root}")
    groups = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        photos = [cv2.resize(photo, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
                  for photo in folder_images(folder)]
        if len(photos) < 2:
            raise ValueError(f"Add at least two readable images to {folder}.")
        groups[folder.name] = photos
    if len(groups) < 2:
        raise ValueError("Use at least two class folders. For one object, add a background folder.")
    return groups


def train(groups, output, epochs, augment=None, *, model_kind=None):
    torch.manual_seed(7)
    shuffle = random.Random(7)
    rng = np.random.default_rng(7)
    labels = list(groups)
    train_images, train_targets, val_images, val_targets = [], [], [], []
    for index, photos in enumerate(groups.values()):
        shuffled = list(photos)
        shuffle.shuffle(shuffled)
        cut = max(1, round(len(shuffled) * 0.2))
        val_images.extend(shuffled[:cut])
        val_targets.extend([index] * cut)
        for photo in shuffled[cut:]:
            train_images.append(photo)
            train_targets.append(index)
            if augment is not None:
                variations = list(augment(photo, rng))
                train_images.extend(variations)
                train_targets.extend([index] * len(variations))

    training = DataLoader(TensorDataset(image_tensor(train_images), torch.tensor(train_targets)),
                          batch_size=32, shuffle=True)
    validation = DataLoader(TensorDataset(image_tensor(val_images), torch.tensor(val_targets)),
                            batch_size=64)
    model = ObjectCNN(len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    best_loss, best_weights = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        for images, targets in training:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, correct = 0.0, 0
        with torch.inference_mode():
            for images, targets in validation:
                scores = model(images)
                total_loss += criterion(scores, targets).item() * len(targets)
                correct += int((scores.argmax(dim=1) == targets).sum())
        val_loss = total_loss / len(val_targets)
        print(f"Epoch {epoch:02d}  validation loss {val_loss:.3f}  "
              f"accuracy {correct}/{len(val_targets)} ({correct / len(val_targets):.0%})", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        checkpoint = {"labels": labels, "weights": best_weights}
        if model_kind is not None:
            checkpoint["kind"] = model_kind
        torch.save(checkpoint, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {output}")


def load_ball_samples(folder):
    if not folder.is_dir():
        return [], []
    examples = [ball_photo_examples(photo, IMAGE_SIZE) for photo in folder_images(folder)]
    positives = [positive for positive, _ in examples]
    background = folder / "background"
    negatives = [sample for _, sample in examples if sample is not None]
    if background.is_dir():
        negatives.extend(ball_training_crop(photo, IMAGE_SIZE) for photo in folder_images(background))
    return positives, negatives


def train_ball(folder, model, epochs):
    positives, negatives = load_ball_samples(folder)
    if len(positives) < 2:
        raise ValueError(f"Put at least two ball photos directly in {folder}, then run again.")
    print(f"Training on {len(positives)} ball photos and {len(negatives)} real background crops.", flush=True)
    negatives.extend(ball_backgrounds(max(2, len(positives) // 5, len(positives) - len(negatives)), IMAGE_SIZE))
    train({"background": negatives, "ball": positives}, model, epochs, augment=ball_variations)


def train_general_ball(folder, model, epochs):
    positives, negatives = load_ball_samples(folder)
    print("Rendering balls and round lookalikes with varied textures and lighting.", flush=True)
    groups = general_ball_examples(IMAGE_SIZE, negatives)
    groups["background"].extend(negatives)
    groups["ball"].extend(positives)
    print(f"Training on {len(groups['ball'])} ball crops and {len(groups['background'])} background crops.",
          flush=True)
    train(groups, model, epochs, model_kind="general_ball")


def marker_dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def make_face(label):
    face = np.full((FACE_SIZE, FACE_SIZE, 3), 255, dtype=np.uint8)
    if label == "blue_square":
        cv2.rectangle(face, (22, 22), (82, 82), (220, 95, 12), cv2.FILLED)
    if label == "orange_circle":
        cv2.circle(face, (52, 52), 35, (10, 124, 239), cv2.FILLED, cv2.LINE_AA)
    return face


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def demo_cards(path):
    sheet = np.full((295, 560, 3), 255, dtype=np.uint8)
    dictionary = marker_dictionary()
    for tag, (label, caption) in enumerate(DEMO_CARDS):
        left, top = 20 + tag * 180, 20
        card = sheet[top:top + CARD_HEIGHT, left:left + CARD_WIDTH]
        cv2.rectangle(card, (0, 0), (CARD_WIDTH - 1, CARD_HEIGHT - 1), (172, 172, 172), 1)
        card[FACE_Y:FACE_Y + FACE_SIZE, FACE_X:FACE_X + FACE_SIZE] = make_face(label)
        if label == "background":
            cv2.rectangle(card, (FACE_X, FACE_Y), (FACE_X + FACE_SIZE - 1, FACE_Y + FACE_SIZE - 1),
                          (204, 204, 204), 1)
        marker = cv2.aruco.generateImageMarker(dictionary, tag, MARKER_SIZE)
        card[MARKER_Y:MARKER_Y + MARKER_SIZE, MARKER_X:MARKER_X + MARKER_SIZE] = marker[..., None]
        cv2.putText(sheet, caption, (left + 15, 271), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 0, 0), 1,
                    cv2.LINE_AA)
    save_png(path, cv2.resize(sheet, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    print(f"Saved {path}")


def make_demo(output, cards, epochs):
    demo_cards(cards)
    rng = np.random.default_rng(27)
    groups = {}
    for label, _ in DEMO_CARDS:
        face = make_face(label)
        samples = []
        for _ in range(96):
            transform = cv2.getRotationMatrix2D((52, 52), rng.uniform(-12, 12), rng.uniform(0.8, 1.1))
            transform[:, 2] += rng.uniform(-7, 7, 2)
            sample = cv2.warpAffine(face, transform, (FACE_SIZE, FACE_SIZE), borderValue=(255, 255, 255))
            sample = cv2.resize(sample, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            sample = sample.astype(np.float32) * rng.uniform(0.55, 1.02)
            sample += rng.normal(0, 5, sample.shape)
            samples.append(np.clip(sample, 0, 255).astype(np.uint8))
        groups[label] = samples
    train(groups, output, epochs)


def find_faces(frame, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []

    faces = []
    height, width = gray.shape
    for detected, tag in zip(corners, ids.flat):
        marker = detected.reshape(4, 2)
        edge_lengths = np.linalg.norm(marker - np.roll(marker, -1, axis=0), axis=1)
        if tag not in CARD_TAGS or edge_lengths.min() < 28:
            continue
        card_to_frame = cv2.getPerspectiveTransform(MARKER_CORNERS, marker)
        face = cv2.perspectiveTransform(FACE_CORNERS[None], card_to_frame)[0]
        if (face < 0).any() or (face[:, 0] >= width).any() or (face[:, 1] >= height).any():
            continue
        frame_to_crop = cv2.getPerspectiveTransform(face, INPUT_CORNERS)
        crop = cv2.warpPerspective(frame, frame_to_crop, (IMAGE_SIZE, IMAGE_SIZE))
        faces.append((int(tag), face.round().astype(np.int32), crop))
    return faces


def annotate(frame, polygon, caption):
    green = (76, 235, 143)
    cv2.polylines(frame, [polygon], True, green, 2, cv2.LINE_AA)
    y = max(42, int(polygon[:, 1].min()) - 9)
    text_size, _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    x = max(0, min(int(polygon[:, 0].min()), frame.shape[1] - text_size[0] - 8))
    cv2.rectangle(frame, (x, y - 18), (x + text_size[0] + 8, y + 5), (24, 24, 24), cv2.FILLED)
    cv2.putText(frame, caption, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, green, 1, cv2.LINE_AA)


@torch.inference_mode()
def find_eyeglasses(frame, prediction, *, model, threshold, profile=None):
    crops = lens_crops(frame, IMAGE_SIZE)
    if prediction is not None:
        center = prediction.mean(axis=0)
        radius = np.ptp(prediction[:, 0]) * 0.24
        crops = [candidate for candidate in crops if np.linalg.norm(candidate[0].mean(axis=0) - center) < radius]
        threshold -= 0.15
    if crops:
        images = [crop for _, crop, _ in crops]
        scores = model(image_tensor(images)).softmax(dim=1)[:, 1].numpy()
        accepted = scores >= threshold
        ranking = scores
        if profile is not None and profile.signatures:
            similarity = profile.compare(images)
            accepted = (accepted & (similarity >= 0.76)) | ((scores >= 0.25) & (similarity >= 0.89))
            ranking = 0.45 * scores + 0.55 * similarity
        if accepted.any():
            index = np.where(accepted, ranking, -1).argmax()
            polygon, _, rims = crops[index]
            return polygon, rims
    if prediction is None and profile is not None:
        return profile.match_partial_rims(frame)
    return None


class EyeglassesPreview:
    def __init__(self, model, threshold, profile_path):
        self.profile = EyeglassesProfile(profile_path, IMAGE_SIZE)
        self.recognize = partial(find_eyeglasses, model=model, threshold=threshold, profile=self.profile)
        self.tracker = EyeglassesTracker()
        self.calibrating = False
        self.candidate = None
        self.message = ""

    def draw(self, frame, status):
        if not self.calibrating:
            polygon = self.tracker.update(frame, self.recognize)
            if polygon is None:
                return f"Show glasses | C: calibrate | {status}"
            annotate(frame, polygon, "Eyeglasses")
            return f"C: calibrate | {status}"

        guide = calibration_guide(frame)
        self.candidate = centered_lenses(frame, IMAGE_SIZE)
        if self.candidate is None:
            self.candidate = guided_sample(frame, guide, IMAGE_SIZE)
        x1, y1, x2, y2 = guide
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 196, 65), 1, cv2.LINE_AA)
        middle = (x1 + x2) // 2
        cv2.line(frame, (middle, y1), (middle, y1 + 8), (255, 196, 65), 1, cv2.LINE_AA)
        cv2.line(frame, (middle, y2 - 8), (middle, y2), (255, 196, 65), 1, cv2.LINE_AA)
        if self.candidate is None:
            return "Center both lenses in the guide | C: resume | Q: quit"
        _, polygon, _ = self.candidate
        cv2.polylines(frame, [polygon], True, (76, 235, 143), 2, cv2.LINE_AA)
        return f"{self.message or 'Space: save sample'} | C: resume | Q: quit"

    def key(self, key):
        if key == ord("c"):
            self.calibrating = not self.calibrating
            self.tracker = EyeglassesTracker()
            self.candidate = None
            self.message = ""
        elif key == ord(" ") and self.calibrating and self.candidate is not None:
            try:
                self.profile.add(self.candidate[2])
                self.message = f"Saved {len(self.profile.samples)} | Space: add"
            except OSError as error:
                self.message = "Couldn't save sample | Space: retry"
                print(error, file=sys.stderr)


class BallPreview:
    def __init__(self, model, threshold, general=False):
        self.model = model
        self.threshold = threshold
        self.general = general
        self.previous = None
        self.pending = None
        self.motion = BallMotion()
        self.tracked_circle = None
        self.confirmed_circle = None

    @staticmethod
    def nearby(circle, previous):
        x, y, radius = circle
        px, py, pr = previous
        return 0.60 <= radius / pr <= 1.67 and np.hypot(x - px, y - py) <= 1.65 * max(radius, pr)

    @torch.inference_mode()
    def classify(self, frame, circles, threshold=None):
        if not circles:
            return None
        crops = [circle_crop(frame, circle, IMAGE_SIZE) for circle in circles]
        confidence = self.model(image_tensor(crops)).softmax(dim=1)[:, 1].numpy()
        scores = confidence.copy()
        if self.previous is not None:
            nearby = np.array([self.nearby(circle, self.previous) for circle in circles])
            scores += 0.06 * nearby
        accepted = scores >= (self.threshold if threshold is None else threshold)
        if self.general and np.count_nonzero(accepted) > 1:
            centers = np.array(circles)[:, :2]
            radii = np.array(circles)[:, 2]
            distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
            smaller = radii[:, None] < 0.77 * radii[None, :]
            inside = distance + 0.68 * radii[:, None] < 0.94 * radii[None, :]
            accepted &= ~np.any(smaller & inside & accepted[None, :], axis=1)
        if not accepted.any():
            return None
        best = int(np.where(accepted, scores, -1).argmax())
        return circles[best], confidence[best]

    def draw(self, frame, status, *, display=None):
        self.tracked_circle = None
        self.confirmed_circle = None
        circles = ball_circles(frame, live=True, roundness=0.69 if self.general else None)
        match = self.classify(frame, circles)
        if self.general and (match is None or match[0][2] < 0.075 * min(frame.shape[:2])):
            arcs = [circle for circle in ball_arcs(frame) if rim_support(frame, circle) >= 0.54]
            match = self.classify(frame, circles + arcs)
        if match is None:
            match = self.classify(frame, dark_ball_circles(frame), threshold=max(self.threshold, 0.73))
        if match is None and not self.general:
            match = self.classify(frame, ball_arcs(frame))
        confirmed = match is not None
        if not confirmed:
            circle = self.motion.advance(frame)
            if circle is not None:
                match = self.classify(frame, [circle], threshold=max(0.34, self.threshold - 0.24))
        if match is None:
            self.previous = None
            self.pending = None
            self.motion.state = None
            return f"Show the ball | {status}"

        candidate, confidence = match
        reference = self.previous if self.previous is not None else self.pending
        if confidence < 0.84 and (reference is None or not self.nearby(candidate, reference)):
            self.previous = None
            self.pending = candidate
            return f"Show the ball | {status}"
        self.previous = candidate
        self.pending = None
        self.tracked_circle = candidate
        if confirmed:
            self.confirmed_circle = candidate
            self.motion.confirm(frame, candidate)
        x, y, radius = (round(value) for value in candidate)
        outline = np.int32([(x - radius, y - radius), (x + radius, y - radius),
                            (x + radius, y + radius), (x - radius, y + radius)])
        if display is not None and display is not frame:
            height, width = frame.shape[:2]
            display_height, display_width = display.shape[:2]
            outline = np.rint(outline * (display_width / width, display_height / height)).astype(np.int32)
        annotate(frame if display is None else display, outline, "Ball")
        return status


def webcam(camera_index, *, model_path=None, threshold=0.7, collection=None,
           glasses=False, profile_path=GLASSES_PROFILE, ball=False, mount=None):
    if model_path is not None:
        if not model_path.is_file():
            raise ValueError(f"Model missing: {model_path}. Run demo or train first.")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        labels = checkpoint["labels"]
        if ball and labels != ["background", "ball"]:
            raise ValueError("Use a checkpoint created by train-ball or train-general-ball.")
        model = ObjectCNN(len(labels))
        model.load_state_dict(checkpoint["weights"])
        model.eval()

    if glasses:
        preview = EyeglassesPreview(model, threshold, profile_path)
    elif ball:
        preview = BallPreview(model, threshold, general=checkpoint.get("kind") == "general_ball")
    else:
        detector = cv2.aruco.ArucoDetector(marker_dictionary(), cv2.aruco.DetectorParameters())
    is_stream = isinstance(camera_index, str)
    if mount is not None:
        camera = mount.open_stream()
    elif is_stream:
        timeouts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500]
        camera = cv2.VideoCapture(camera_index, cv2.CAP_FFMPEG, timeouts)
    else:
        camera = cv2.VideoCapture(camera_index)
    window = "Eyeglasses" if glasses else "Tabletop CNN"
    if ball:
        window = "Ball Camera Mount" if mount is not None else "Ball Tracker"
    window_opened = False
    try:
        if mount is None and not camera.isOpened():
            if is_stream:
                raise ValueError(f"Could not open {camera_index}. Join the BallCamera Wi-Fi and check the board address.")
            raise ValueError(f"Could not open camera {camera_index}. Choose another index with --camera.")
        if mount is None and not is_stream:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        window_opened = True
        previous_frame = perf_counter()
        fps = 0.0
        saved = 0
        waiting_for_video = False
        last_view = None
        while True:
            ok, frame = camera.read()
            if not ok:
                if mount is None:
                    raise ValueError(f"Camera {camera_index} stopped producing frames.")
                if camera.stale() and not waiting_for_video:
                    mount.observe(None, None)
                    preview = BallPreview(model, threshold, general=checkpoint.get("kind") == "general_ball")
                    if last_view is None:
                        waiting = np.full((360, 640, 3), 24, dtype=np.uint8)
                        message = "Connecting to camera | Q: quit"
                    else:
                        waiting = last_view.copy()
                        message = "Video paused | Reconnecting"
                    cv2.rectangle(waiting, (0, 0), (waiting.shape[1], 26), (24, 24, 24), cv2.FILLED)
                    cv2.putText(waiting, message, (8, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow(window, waiting)
                    waiting_for_video = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                mount.key(key)
                continue
            waiting_for_video = False
            if mount is not None:
                frame = mount.orient_frame(frame)
            faces = [] if glasses or ball else find_faces(frame, detector)
            now = perf_counter()
            fps = fps * 0.85 + 0.15 / max(now - previous_frame, 0.001)
            previous_frame = now
            status = f"{fps:.0f} FPS | Q: quit"
            if collection is not None:
                for tag, polygon, _ in faces:
                    annotate(frame, polygon, f"Card {tag}")
                status = f"Space: save {collection.name} ({saved}) | Q: quit"
                if len(faces) != 1:
                    status = "Show one card to collect an image | Q: quit"
            elif mount is not None:
                # Preserve the display resolution while keeping the detector at its original scale.
                height, width = frame.shape[:2]
                scale = min(320 / width, 240 / height, 1.0)
                tracking_frame = frame
                if scale < 1.0:
                    size = (max(1, round(width * scale)), max(1, round(height * scale)))
                    tracking_frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                status = preview.draw(tracking_frame, status, display=frame)
                mount.observe(tracking_frame, preview.tracked_circle,
                              confirmed=preview.confirmed_circle is not None)
                mount.draw_alignment_controls(frame)
                status = f"{mount.label()} | {status}"
            elif glasses or ball:
                status = preview.draw(frame, status)
            elif faces:
                with torch.inference_mode():
                    scores = model(image_tensor([crop for _, _, crop in faces])).softmax(dim=1)
                    confidences, indexes = scores.max(dim=1)
                for (tag, polygon, _), confidence, index in zip(faces, confidences, indexes):
                    label = labels[index.item()]
                    if confidence >= threshold and label.casefold() != "background":
                        annotate(frame, polygon, f"{tag}  {label.replace('_', ' ')}  {confidence:.0%}")
            else:
                status = f"Show a tabletop card | {status}"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 26), (24, 24, 24), cv2.FILLED)
            cv2.putText(frame, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imshow(window, frame)
            if mount is not None:
                last_view = frame
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if mount is not None:
                mount.key(key)
            if glasses:
                preview.key(key)
            elif key == ord(" ") and collection is not None and len(faces) == 1:
                save_png(collection / f"{uuid4().hex}.png", faces[0][2])
                saved += 1
        if collection is not None:
            print(f"Saved {saved} images to {collection}")
    finally:
        if window_opened:
            cv2.destroyAllWindows()
        camera.release()


def main():
    parser = argparse.ArgumentParser(description="Recognize and track balls in a webcam preview.")
    commands = parser.add_subparsers(dest="command", required=True)
    ball = commands.add_parser("ball", help="track the black ball in the webcam preview (default)")
    ball.add_argument("--camera", type=int, default=0)
    ball.add_argument("--model", type=Path, default=BALL_MODEL)
    ball.add_argument("--threshold", type=float, default=0.66)
    ball_training = commands.add_parser("train-ball", help="retrain the ball CNN from your photos")
    ball_training.add_argument("dataset", nargs="?", type=Path, default=BALL_PHOTOS)
    ball_training.add_argument("--model", type=Path, default=BALL_MODEL)
    ball_training.add_argument("--epochs", type=int, default=24)
    general_training = commands.add_parser("train-general-ball", help="train on balls of varied shapes and colors")
    general_training.add_argument("dataset", nargs="?", type=Path, default=BALL_PHOTOS)
    general_training.add_argument("--model", type=Path, default=GENERAL_BALL_MODEL)
    general_training.add_argument("--epochs", type=int, default=GENERAL_BALL_EPOCHS)
    eyewear = commands.add_parser("glasses", help="recognize eyeglasses without tags")
    eyewear.add_argument("--camera", type=int, default=0)
    eyewear.add_argument("--profile", type=Path, default=GLASSES_PROFILE)
    eyewear_model = commands.add_parser("train-glasses", help="rebuild the bundled eyeglasses CNN")
    eyewear_model.add_argument("--epochs", type=int, default=12)
    demo = commands.add_parser("demo", help="make the printable cards and train the sample CNN")
    demo.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    demo.add_argument("--cards", type=Path, default=HERE / "cards.png")
    demo.add_argument("--epochs", type=int, default=8)
    training = commands.add_parser("train", help="train with one folder per class")
    training.add_argument("dataset", type=Path)
    training.add_argument("--model", type=Path, default=HERE / "custom.pt")
    training.add_argument("--epochs", type=int, default=15)
    live = commands.add_parser("live", help="open the webcam preview and classify visible cards")
    live.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    live.add_argument("--camera", type=int, default=0)
    live.add_argument("--threshold", type=float, default=0.7)
    collection = commands.add_parser("collect", help="capture labeled webcam images with Space")
    collection.add_argument("dataset", type=Path)
    collection.add_argument("label")
    collection.add_argument("--camera", type=int, default=0)
    args = parser.parse_args(sys.argv[1:] or ["ball"])
    if getattr(args, "epochs", 1) < 1:
        parser.error("--epochs must be at least 1")
    if getattr(args, "camera", 0) < 0:
        parser.error("--camera must be nonnegative")
    if args.command in ("ball", "live") and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.command == "collect" and (not args.label or args.label.startswith(".") or
                                      any(character in args.label for character in '/\\:<>|?*"')):
        parser.error("label must be a folder name, such as blue_block")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        if args.command == "ball":
            if not args.model.is_file():
                if args.model.resolve() == GENERAL_BALL_MODEL:
                    train_general_ball(BALL_PHOTOS, args.model, GENERAL_BALL_EPOCHS)
                else:
                    train_ball(BALL_PHOTOS, args.model, 24)
            webcam(args.camera, model_path=args.model, threshold=args.threshold, ball=True)
        elif args.command == "train-ball":
            train_ball(args.dataset, args.model, args.epochs)
        elif args.command == "train-general-ball":
            train_general_ball(args.dataset, args.model, args.epochs)
        elif args.command == "glasses":
            webcam(args.camera, model_path=GLASSES_MODEL, threshold=0.75, glasses=True, profile_path=args.profile)
        elif args.command == "train-glasses":
            train(glasses_examples(IMAGE_SIZE), GLASSES_MODEL, args.epochs)
        elif args.command == "demo":
            make_demo(args.model, args.cards, args.epochs)
        elif args.command == "train":
            train(load_photos(args.dataset), args.model, args.epochs)
        elif args.command == "collect":
            webcam(args.camera, collection=args.dataset / args.label)
        else:
            webcam(args.camera, model_path=args.model, threshold=args.threshold)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
