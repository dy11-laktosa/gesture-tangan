"""
Hand Gesture Detection App
Real-time hand gesture detection using OpenCV and MediaPipe.
Supports multi-hand detection, face detection for nose touching, and resizable window.
"""

import cv2
import numpy as np
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.face_detection as mp_face
import time
import subprocess
from enum import Enum, auto

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame tidak tersedia. Fitur audio dinonaktifkan.")

# Audio paths
MUSIC_PATH = "FOTO KITA BLUR - SAL PRIADI (mp3cut.net).mp3"
MUSIC_PATH_2 = "Hidup jokowi  sound meme.mp3"
MUSIC_PATH_TWO_FISTS = "jokowi-saya-akan-lawan.mp3"
MUSIC_PATH_ONE_INDEX = "jokowi-dulu-saya-diam.mp3"
MUSIC_PATH_KICAU_MANIA = "dj-kicau-mania.mp3" 

BLUR_KERNEL_SIZE = 25
EDGE_CANNY_LOW = 50
EDGE_CANNY_HIGH = 150
FADE_DURATION = 0.4
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
FONT_SCALE_MAIN = 2.0
FONT_SCALE_STATUS = 0.6


class GestureMode(Enum):
    NORMAL = auto()
    V_SIGN = auto()
    THUMBS_UP = auto()
    FIST = auto()
    TWO_FISTS = auto()        
    ONE_INDEX_FINGER = auto() 
    KICAU_MANIA = auto()      


class AudioManager:
    """Manages audio playback via pygame with state tracking."""

    def __init__(self):
        self._initialized = False
        self._tracks: dict[str, pygame.mixer.Sound] = {}
        self._channels: dict[str, pygame.mixer.Channel | None] = {}

        if not PYGAME_AVAILABLE:
            return

        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._initialized = True
        except Exception as e:
            print(f"[AudioManager] Init failed: {e}")

    def load(self, name: str, path: str):
        if not self._initialized:
            return
        try:
            self._tracks[name] = pygame.mixer.Sound(path)
            self._channels[name] = None
        except Exception as e:
            print(f"[AudioManager] Failed to load '{path}': {e}")

    def play(self, name: str, loop: bool = True):
        if not self._initialized or name not in self._tracks:
            return
        if self._channels.get(name) and self._channels[name].get_busy():
            return
        try:
            ch = self._tracks[name].play(-1 if loop else 0)
            self._channels[name] = ch
        except Exception as e:
            print(f"[AudioManager] Playback error '{name}': {e}")

    def stop(self, name: str):
        if not self._initialized:
            return
        ch = self._channels.get(name)
        if ch and ch.get_busy():
            ch.stop()
            self._channels[name] = None

    def stop_all(self):
        if not self._initialized:
            return
        for name in list(self._channels.keys()):
            self.stop(name)


class GestureDetector:
    """Detects hand gestures from MediaPipe landmarks using finger position analysis."""

    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_PIPS = [6, 10, 14, 18]
    THUMB_TIP = 4
    INDEX_MCP = 5
    WRIST = 0
    DEBOUNCE_FRAMES = 3

    def __init__(self):
        self._debounce_buffer: list[GestureMode] = []
        self._stable_mode: GestureMode = GestureMode.NORMAL

    @staticmethod
    def _finger_up(lm, tip_idx: int, pip_idx: int) -> bool:
        return lm[tip_idx].y < lm[pip_idx].y

    def _is_thumbs_up(self, lm, fingers_up: list[bool]) -> bool:
        if any(fingers_up):
            return False
        thumb_tip = lm[self.THUMB_TIP]
        index_mcp = lm[self.INDEX_MCP]
        wrist = lm[self.WRIST]
        hand_height = abs(wrist.y - index_mcp.y)
        if hand_height < 0.01:
            return False
        thumb_above = index_mcp.y - thumb_tip.y
        return thumb_above > hand_height * 0.3

    def _is_fist_single(self, lm, fingers_up: list[bool]) -> bool:
        if any(fingers_up):
            return False
        thumb_tip = lm[self.THUMB_TIP]
        index_mcp = lm[self.INDEX_MCP]
        wrist = lm[self.WRIST]
        hand_height = abs(wrist.y - index_mcp.y)
        if hand_height < 0.01:
            return False
        thumb_above = index_mcp.y - thumb_tip.y
        return thumb_above <= hand_height * 0.3

    def _debounce(self, raw_mode: GestureMode) -> GestureMode:
        self._debounce_buffer.append(raw_mode)
        if len(self._debounce_buffer) > self.DEBOUNCE_FRAMES:
            self._debounce_buffer.pop(0)

        if (len(self._debounce_buffer) == self.DEBOUNCE_FRAMES
                and all(m == raw_mode for m in self._debounce_buffer)):
            self._stable_mode = raw_mode

        return self._stable_mode

    def detect_multi(self, multi_hand_landmarks, nose_coords=None) -> GestureMode:
        if not multi_hand_landmarks:
            return self._debounce(GestureMode.NORMAL)
        
        num_hands = len(multi_hand_landmarks)
        
        content_data = []
        for hand_lms in multi_hand_landmarks:
            lm = hand_lms.landmark
            fingers_up = [
                self._finger_up(lm, tip, pip)
                for tip, pip in zip(self.FINGER_TIPS, self.FINGER_PIPS)
            ]
            content_data.append((lm, fingers_up))

        # --- GESTURE KICAU MANIA (1 TANGAN MEMEGANG HIDUNG) ---
        if nose_coords is not None:
            nose_x, nose_y = nose_coords
            for lm, _ in content_data:
                # Cek jempol (4) atau telunjuk (8) apakah dekat dengan hidung
                for tip_idx in [self.THUMB_TIP, 8]:  
                    tip = lm[tip_idx]
                    distance = np.sqrt((tip.x - nose_x)**2 + (tip.y - nose_y)**2)
                    if distance < 0.06:
                        return self._debounce(GestureMode.KICAU_MANIA)

        # --- GESTURE 2 TANGAN ---
        if num_hands == 2:
            fist_hand1 = self._is_fist_single(content_data[0][0], content_data[0][1])
            fist_hand2 = self._is_fist_single(content_data[1][0], content_data[1][1])
            if fist_hand1 and fist_hand2:
                return self._debounce(GestureMode.TWO_FISTS)

        # --- GESTURE 1 TANGAN ---
        lm, fingers_up = content_data[0]
        index_up, middle_up, ring_up, pinky_up = fingers_up

        if index_up and not middle_up and not ring_up and not pinky_up:
            return self._debounce(GestureMode.ONE_INDEX_FINGER)

        if index_up and middle_up and not ring_up and not pinky_up:
            return self._debounce(GestureMode.V_SIGN)

        if self._is_thumbs_up(lm, fingers_up):
            return self._debounce(GestureMode.THUMBS_UP)

        if self._is_fist_single(lm, fingers_up):
            return self._debounce(GestureMode.FIST)

        return self._debounce(GestureMode.NORMAL)

class EffectRenderer:
    """Applies visual effects and text overlays to camera frames."""

    TYPEWRITER_TEXT = "Foto kita blur"
    TYPEWRITER_CHAR_DELAY = 0.12
    TYPEWRITER_FADE_DURATION = 0.08

    def __init__(self):
        self._thumbs_anim_start = 0.0
        self._fist_anim_start = 0.0
        self._two_fists_anim_start = 0.0
        self._one_index_anim_start = 0.0
        self._kicau_anim_start = 0.0
        self._vsign_start_time = 0.0

    def reset_vsign_anim(self):
        self._vsign_start_time = time.time()

    def _put_text_centered(self, frame, text, font_scale, color,
                           thickness=3, outline_color=(0, 0, 0), outline_thickness=6):
        font = cv2.FONT_HERSHEY_DUPLEX
        h, w = frame.shape[:2]
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x = (w - text_w) // 2
        y = (h + text_h) // 2

        cv2.putText(frame, text, (x, y), font, font_scale,
                    outline_color, outline_thickness, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), font, font_scale,
                    color, thickness, cv2.LINE_AA)

    def _put_text_typewriter(self, frame, full_text, elapsed, font_scale, color,
                             thickness=3, outline_color=(0, 0, 0), outline_thickness=7):
        font = cv2.FONT_HERSHEY_DUPLEX
        h, w = frame.shape[:2]

        (full_tw, text_h), _ = cv2.getTextSize(full_text, font, font_scale, thickness)
        base_x = (w - full_tw) // 2
        base_y = (h + text_h) // 2

        total_chars = len(full_text)
        char_progress = elapsed / self.TYPEWRITER_CHAR_DELAY
        visible_count = min(int(char_progress) + 1, total_chars)

        solid_text = full_text[:max(0, visible_count - 1)]
        if solid_text:
            cv2.putText(frame, solid_text, (base_x, base_y), font, font_scale,
                        outline_color, outline_thickness, cv2.LINE_AA)
            cv2.putText(frame, solid_text, (base_x, base_y), font, font_scale,
                        color, thickness, cv2.LINE_AA)

        if visible_count <= total_chars:
            fade_char = full_text[visible_count - 1]
            prefix = full_text[:visible_count - 1]
            (prefix_w, _), _ = cv2.getTextSize(prefix, font, font_scale, thickness)
            char_x = base_x + prefix_w

            frac = char_progress - int(char_progress)
            alpha = min(frac / (self.TYPEWRITER_FADE_DURATION / self.TYPEWRITER_CHAR_DELAY), 1.0)
            if visible_count > int(char_progress) + 1:
                alpha = 1.0

            fade_color = tuple(
                int(outline_color[i] + (color[i] - outline_color[i]) * alpha) for i in range(3)
            )
            fade_outline = tuple(int(outline_color[i] * alpha) for i in range(3))

            cv2.putText(frame, fade_char, (char_x, base_y), font, font_scale,
                        fade_outline, outline_thickness, cv2.LINE_AA)
            cv2.putText(frame, fade_char, (char_x, base_y), font, font_scale,
                        fade_color, thickness, cv2.LINE_AA)

    def apply_v_sign(self, frame: np.ndarray) -> np.ndarray:
        k = BLUR_KERNEL_SIZE if BLUR_KERNEL_SIZE % 2 == 1 else BLUR_KERNEL_SIZE + 1
        blurred = cv2.GaussianBlur(frame, (k, k), 0)
        elapsed = time.time() - self._vsign_start_time

        self._put_text_typewriter(
            blurred, self.TYPEWRITER_TEXT, elapsed,
            font_scale=FONT_SCALE_MAIN, color=(255, 255, 255),
            thickness=3, outline_color=(0, 0, 0), outline_thickness=7,
        )
        return blurred

    def apply_thumbs_up(self, frame: np.ndarray, first_frame: bool) -> np.ndarray:
        if first_frame:
            self._thumbs_anim_start = time.time()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, EDGE_CANNY_LOW, EDGE_CANNY_HIGH)

        edge_colored = np.zeros_like(frame)
        edge_colored[:, :, 0] = edges
        edge_colored[:, :, 1] = edges // 2
        edge_colored[:, :, 2] = edges

        output = cv2.addWeighted(frame, 0.7, edge_colored, 0.8, 0)
        elapsed = time.time() - self._thumbs_anim_start
        scale = 0.5 + (FONT_SCALE_MAIN - 0.5) * min(elapsed / FADE_DURATION, 1.0)

        self._put_text_centered(
            output, "Mantap!", font_scale=scale,
            color=(0, 255, 200), thickness=3,
            outline_color=(0, 0, 0), outline_thickness=7,
        )
        return output

    def apply_fist(self, frame: np.ndarray, first_frame: bool) -> np.ndarray:
        if first_frame:
            self._fist_anim_start = time.time()

        red_overlay = frame.copy()
        cv2.rectangle(red_overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 180), -1)
        output = cv2.addWeighted(frame, 0.7, red_overlay, 0.3, 0)

        elapsed = time.time() - self._fist_anim_start
        if elapsed < 0.15:
            scale = 0.3 + (FONT_SCALE_MAIN + 0.5 - 0.3) * (elapsed / 0.15)
        elif elapsed < 0.3:
            scale = (FONT_SCALE_MAIN + 0.5) - 0.5 * ((elapsed - 0.15) / 0.15)
        else:
            scale = FONT_SCALE_MAIN

        self._put_text_centered(
            output, "Hidup Jokowi!!!", font_scale=scale,
            color=(0, 0, 255), thickness=4,
            outline_color=(255, 255, 255), outline_thickness=8,
        )
        return output

    def apply_two_fists(self, frame: np.ndarray, first_frame: bool) -> np.ndarray:
        if first_frame:
            self._two_fists_anim_start = time.time()

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 100), -1)
        output = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        self._put_text_centered(
            output, "SAYA AKAN LAWAN!", font_scale=FONT_SCALE_MAIN,
            color=(0, 0, 255), thickness=4,
            outline_color=(255, 255, 255), outline_thickness=8
        )
        return output

    def apply_one_index(self, frame: np.ndarray, first_frame: bool) -> np.ndarray:
        if first_frame:
            self._one_index_anim_start = time.time()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_3ch = cv2.merge([gray, gray, gray])
        output = cv2.addWeighted(frame, 0.4, gray_3ch, 0.6, 0)

        self._put_text_centered(
            output, "Dulu Saya Diam...", font_scale=FONT_SCALE_MAIN,
            color=(255, 255, 255), thickness=3,
            outline_color=(0, 0, 0), outline_thickness=7
        )
        return output

    def apply_kicau_mania(self, frame: np.ndarray, first_frame: bool) -> np.ndarray:
        if first_frame:
            self._kicau_anim_start = time.time()

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 255), -1)
        output = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        self._put_text_centered(
            output, "KICAU MANIA BOS!!", font_scale=FONT_SCALE_MAIN,
            color=(0, 255, 0), thickness=4,
            outline_color=(0, 0, 0), outline_thickness=8
        )
        return output

    def draw_status(self, frame: np.ndarray, mode: GestureMode):
        status_map = {
            GestureMode.NORMAL:           ("NORMAL MODE",       (180, 180, 180)),
            GestureMode.V_SIGN:           ("V SIGN DETECTED",   (0, 220, 255)),
            GestureMode.THUMBS_UP:        ("THUMBS UP DETECTED", (0, 255, 100)),
            GestureMode.FIST:             ("FIST DETECTED",     (0, 0, 255)),
            GestureMode.TWO_FISTS:        ("2 FISTS DETECTED",  (0, 64, 255)),
            GestureMode.ONE_INDEX_FINGER: ("INDEX DETECTED",    (255, 255, 255)),
            GestureMode.KICAU_MANIA:      ("KICAU MANIA MODE",  (0, 255, 255)),
        }
        label, color = status_map[mode]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (340, 36), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, label, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE_STATUS,
                    color, 2, cv2.LINE_AA)

    def draw_hint(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        hint = "Q / ESC: Keluar"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, hint, (w - tw - 10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)


class HandGestureApp:
    """Main application: orchestrates webcam, MediaPipe, state management, and effects."""

    SKIP_CAMERAS = ["droidcam"]

    def __init__(self):
        self.mp_hands = mp_hands
        self.mp_draw = mp_drawing
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

        self.face_detection = mp_face.FaceDetection(
            min_detection_confidence=0.6,
            model_selection=0 
        )

        self.gesture_detector = GestureDetector()
        self.renderer = EffectRenderer()
        self.audio = AudioManager()
        
        self.audio.load("vsign", MUSIC_PATH)
        self.audio.load("fist", MUSIC_PATH_2)
        self.audio.load("two_fists", MUSIC_PATH_TWO_FISTS)
        self.audio.load("one_index", MUSIC_PATH_ONE_INDEX)
        self.audio.load("kicau_mania", MUSIC_PATH_KICAU_MANIA)

        self.current_mode: GestureMode = GestureMode.NORMAL
        self._thumbs_first_frame = False
        self._fist_first_frame = False
        self._two_fists_first_frame = False
        self._one_index_first_frame = False
        self._kicau_first_frame = False

    def _handle_mode_transition(self, new_mode: GestureMode):
        if new_mode == self.current_mode:
            return

        leaving = self.current_mode
        if leaving == GestureMode.V_SIGN:
            self.audio.stop("vsign")
        elif leaving == GestureMode.FIST:
            self.audio.stop("fist")
        elif leaving == GestureMode.TWO_FISTS:
            self.audio.stop("two_fists")
        elif leaving == GestureMode.ONE_INDEX_FINGER:
            self.audio.stop("one_index")
        elif leaving == GestureMode.KICAU_MANIA:
            self.audio.stop("kicau_mania")

        entering = new_mode
        if entering == GestureMode.V_SIGN:
            self.audio.play("vsign")
            self.renderer.reset_vsign_anim()
        elif entering == GestureMode.THUMBS_UP:
            self._thumbs_first_frame = True
        elif entering == GestureMode.FIST:
            self.audio.play("fist", loop=True)
            self._fist_first_frame = True
        elif entering == GestureMode.TWO_FISTS:
            self.audio.play("two_fists", loop=True)
            self._two_fists_first_frame = True
        elif entering == GestureMode.ONE_INDEX_FINGER:
            self.audio.play("one_index", loop=True)
            self._one_index_first_frame = True
        elif entering == GestureMode.KICAU_MANIA:
            self.audio.play("kicau_mania", loop=True)
            self._kicau_first_frame = True

        self.current_mode = entering

    @staticmethod
    def _get_camera_names() -> list[str]:
        try:
            cmd = (
                'powershell -Command "Get-PnpDevice -Class Camera -Status OK '
                '| Select-Object -ExpandProperty FriendlyName"'
            )
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5, shell=True)
            return [n.strip() for n in result.stdout.strip().splitlines() if n.strip()]
        except Exception:
            return []

    def _find_camera_index(self) -> int:
        names = self._get_camera_names()
        if names:
            print(f"[INFO] Cameras detected: {names}")
            for idx, name in enumerate(names):
                if not any(skip in name.lower() for skip in self.SKIP_CAMERAS):
                    print(f"[INFO] Using: {name} (index {idx})")
                    return idx
            print("[WARNING] All cameras skipped, falling back to index 0")
        return 0

    def run(self):
        cam_index = self._find_camera_index()

        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam. Ensure camera is not in use by another app.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        window_name = "Hand Gesture Detection"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        print("[INFO] App running. Anda bisa menggeser dan mengubah ukuran jendela kamera.")

        while True:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[INFO] Tombol X diklik. Menutup aplikasi...")
                break

            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            nose_coords = None
            face_results = self.face_detection.process(rgb_frame)
            if face_results.detections:
                detection = face_results.detections[0]
                
                if detection.location_data and detection.location_data.relative_keypoints:
                    nose_kp = detection.location_data.relative_keypoints[2]
                    nose_coords = (nose_kp.x, nose_kp.y)

            hands_results = self.hands.process(rgb_frame)

            raw_mode = self.gesture_detector.detect_multi(hands_results.multi_hand_landmarks, nose_coords)
            self._handle_mode_transition(raw_mode)

            if self.current_mode == GestureMode.V_SIGN:
                frame = self.renderer.apply_v_sign(frame)
            elif self.current_mode == GestureMode.THUMBS_UP:
                frame = self.renderer.apply_thumbs_up(frame, self._thumbs_first_frame)
                self._thumbs_first_frame = False
            elif self.current_mode == GestureMode.FIST:
                frame = self.renderer.apply_fist(frame, self._fist_first_frame)
                self._fist_first_frame = False
            elif self.current_mode == GestureMode.TWO_FISTS:
                frame = self.renderer.apply_two_fists(frame, self._two_fists_first_frame)
                self._two_fists_first_frame = False
            elif self.current_mode == GestureMode.ONE_INDEX_FINGER:
                frame = self.renderer.apply_one_index(frame, self._one_index_first_frame)
                self._one_index_first_frame = False
            elif self.current_mode == GestureMode.KICAU_MANIA:
                frame = self.renderer.apply_kicau_mania(frame, self._kicau_first_frame)
                self._kicau_first_frame = False

            if hands_results.multi_hand_landmarks:
                for hand_landmarks in hands_results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )

            self.renderer.draw_status(frame, self.current_mode)
            self.renderer.draw_hint(frame)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break

        self.audio.stop_all()
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        self.face_detection.close()
        print("[INFO] App closed.")


if __name__ == "__main__":
    app = HandGestureApp()
    app.run()