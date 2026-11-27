import math
import queue
import threading
import time

import cv2
import mediapipe as mp


def classify_arms(landmarks):

    nose = landmarks[0]

    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    left_elbow = landmarks[13]
    right_elbow = landmarks[14]

    left_wrist = landmarks[15]
    right_wrist = landmarks[16]

    left_hip = landmarks[23]
    right_hip = landmarks[24]

    points = [
        nose,
        left_shoulder,
        right_shoulder,
        left_elbow,
        right_elbow,
        left_wrist,
        right_wrist,
        left_hip,
        right_hip,
    ]

    if any(point.visibility < 0.5 for point in points):
        return "UNKNOWN"

    shoulder_width = abs(
        left_shoulder.x - right_shoulder.x
    )

    if shoulder_width < 0.05:
        return "UNKNOWN"

    wrist_distance = abs(
        left_wrist.x - right_wrist.x
    )

    elbow_distance = abs(
        left_elbow.x - right_elbow.x
    )

    # =================================
    # O 동작: 머리 위로 양손 올리기
    # =================================

    wrists_above_head = (
        left_wrist.y < nose.y
        and right_wrist.y < nose.y
    )

    wrists_close = (
        wrist_distance < shoulder_width * 0.9
    )

    elbows_open = (
        elbow_distance > shoulder_width * 0.8
    )

    if (
        wrists_above_head
        and wrists_close
        and elbows_open
    ):
        return "O"

    # =================================
    # X 동작: 가슴 앞에서 양팔 교차
    # =================================

    shoulder_center_x = (
        left_shoulder.x + right_shoulder.x
    ) / 2

    shoulder_center_y = (
        left_shoulder.y + right_shoulder.y
    ) / 2

    hip_center_y = (
        left_hip.y + right_hip.y
    ) / 2

    # 각 손목이 가슴과 배 사이에 있는지 확인
    wrists_in_chest_area = (
        left_wrist.y > shoulder_center_y
        and right_wrist.y > shoulder_center_y
        and left_wrist.y < hip_center_y
        and right_wrist.y < hip_center_y
    )

    # 손목이 서로 충분히 가까운지 확인
    wrists_near = (
        wrist_distance < shoulder_width * 0.95
    )

    # 손목이 몸의 중앙선을 기준으로 반대편에 있는지 확인
    margin = shoulder_width * 0.05

    left_wrist_crossed = (
        (left_wrist.x - shoulder_center_x)
        * (left_shoulder.x - shoulder_center_x) < 0
        and abs(left_wrist.x - shoulder_center_x) > margin
    )

    right_wrist_crossed = (
        (right_wrist.x - shoulder_center_x)
        * (right_shoulder.x - shoulder_center_x) < 0
        and abs(right_wrist.x - shoulder_center_x) > margin
    )

    # 기존 팔꿈치-손목 좌우 순서도 보조 조건으로 활용
    elbow_order = left_elbow.x - right_elbow.x
    wrist_order = left_wrist.x - right_wrist.x

    arms_crossed = elbow_order * wrist_order < 0

    # 중앙선을 넘어간 손목 두 개 또는 기존 교차 판정
    crossed_condition = (
        (left_wrist_crossed and right_wrist_crossed)
        or arms_crossed
    )

    if (
        wrists_in_chest_area
        and wrists_near
        and crossed_condition
    ):
        return "X"


    # 기존에 확인한 팔 교차 보완 판정
    # 기존 판정에 팔꿈치부터 손목까지의 교차 판정을 추가합니다.
    ls, rs = landmarks[11], landmarks[12]
    le, re = landmarks[13], landmarks[14]
    lw, rw = landmarks[15], landmarks[16]
    lh, rh = landmarks[23], landmarks[24]

    width = abs(ls.x - rs.x)
    shoulder_y = (ls.y + rs.y) / 2
    hip_y = (lh.y + rh.y) / 2

    def side(a, b, c):
        return (
            (b.x - a.x) * (c.y - a.y)
            - (b.y - a.y) * (c.x - a.x)
        )

    # 왼쪽과 오른쪽 팔꿈치부터 손목까지의 선분을 비교합니다.
    crossed = (
        side(le, lw, re) * side(le, lw, rw) < -1e-8
        and side(re, rw, le) * side(re, rw, lw) < -1e-8
    )

    wrists_near_chest = (
        shoulder_y - width * 0.6 < lw.y < hip_y
        and shoulder_y - width * 0.6 < rw.y < hip_y
    )

    if width > 0.05 and crossed and wrists_near_chest:
        return "X"

    return "UNKNOWN"


def count_fingers(landmarks, width, height):
    points = [
        (p.x * width, p.y * height)
        for p in landmarks
    ]

    def distance(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def angle(a, b, c):
        u = (a[0] - b[0], a[1] - b[1])
        v = (c[0] - b[0], c[1] - b[1])
        denominator = math.hypot(*u) * math.hypot(*v)

        if denominator < 0.000001:
            return 0

        cosine = (
            u[0] * v[0] + u[1] * v[1]
        ) / denominator

        return math.degrees(
            math.acos(max(-1, min(1, cosine)))
        )

    palm = distance(points[0], points[9])

    if palm < 8:
        return None, []

    # 엄지도 하나의 손가락으로 계산합니다.
    thumb = (
        angle(points[2], points[3], points[4]) > 145
        and distance(points[4], points[5]) > palm * 0.5
        and distance(points[4], points[0])
        > distance(points[3], points[0]) * 1.03
    )

    states = [thumb]

    # 검지·중지·약지·새끼손가락
    for mcp, pip, dip, tip in (
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ):
        extended = (
            angle(points[mcp], points[pip], points[dip]) > 145
            and distance(points[tip], points[0])
            > distance(points[pip], points[0]) * 1.08
            and distance(points[tip], points[mcp]) > palm * 0.45
        )
        states.append(extended)

    return sum(states), states


def voice_number(text):
    text = "".join(c for c in text.lower() if c.isalnum())

    values = {
        "1": 1, "1번": 1, "일번": 1,
        "하나": 1, "한개": 1, "한개요": 1,
        "네": 1, "예": 1, "응": 1, "오케이": 1,

        "2": 2, "2번": 2, "이번": 2,
        "둘": 2, "두개": 2, "두개요": 2,
        "아니": 2, "아니요": 2, "아뇨": 2, "놉": 2,

        "3": 3, "3번": 3, "삼번": 3,
        "셋": 3, "세개": 3, "세개요": 3,
    }

    return values.get(text)


class InputGate:
    """인식 결과를 질문별 한 번의 선택으로 확정합니다."""
    def __init__(self):
        self.allowed = (1, 2)
        self.release_required = False
        self.neutral_since = None
        self.last_source = ""
        self.pause()

    def pause(self):
        self.pending = None
        self.held_value = None
        self.held_since = 0.0
        self.last_good = 0.0

    def configure(self, allowed, preserve_release=True):
        self.allowed = tuple(allowed)
        self.pause()
        self.neutral_since = None
        if not preserve_release:
            self.release_required = False

    def step(self, value, neutral, key, active, voices, now):
        if self.release_required:
            if neutral:
                if self.neutral_since is None:
                    self.neutral_since = now
                if now - self.neutral_since >= 0.25:
                    self.release_required = False
                    self.neutral_since = None
                    self.held_value = None
            else:
                self.neutral_since = None
        if not active:
            self.pause()
            return None
        if key in tuple(ord(str(n)) for n in self.allowed):
            self.last_source = "버튼"
            self.pause()
            return key - ord("0")
        # 허용되지 않은 번호가 들어오면 이전 동작 유지 시간을 이어 쓰지 않습니다.
        if value in self.allowed and not self.release_required:
            if value != self.held_value or now - self.last_good > 0.25:
                self.held_value = value
                self.held_since = now
            self.last_good = now
        elif value is not None or now - self.last_good > 0.15:
            self.held_value = None
        candidates = [(1, n, "음성") for n in voices if n in self.allowed]
        if (not self.release_required and value in self.allowed
                and self.held_value == value and now - self.held_since >= 0.5):
            candidates.append((2, value, "모션"))
        for priority, number, source in candidates:
            if self.pending is None:
                self.pending = (priority, number, source, now)
            elif priority > self.pending[0]:
                self.pending = (priority, number, source, self.pending[3])
        if self.pending is not None and (self.pending[2] == "모션" or now - self.pending[3] >= 0.25):
            _, number, source, _ = self.pending
            self.last_source = source
            if source == "모션":
                self.release_required = True
                self.neutral_since = None
            self.pause()
            return number
        return None


class MultiInput:
    def __init__(self, microphone_index=None):
        self.classify_arms = classify_arms

        self.body_module = mp.solutions.pose
        self.hand_module = mp.solutions.hands
        self.draw = mp.solutions.drawing_utils

        self.body = self.body_module.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        try:
            self.hands = self.hand_module.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        except Exception:
            self.body.close()
            raise

        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.events = queue.Queue()

        self.gate = InputGate()
        self.question_id = None
        self.last_source = ""
        self.voice_status = "음성 준비 중"
        self.microphone_index = microphone_index
        self.mode = "OX"
        self.active = False
        self.token = 0
        self.pending = None


        print("[준비 완료] 팔과 손가락을 항상 함께 추적합니다.")
        print("[손가락] 어떤 손가락이든 펼친 개수로 선택합니다.")

        self.voice_thread = threading.Thread(
            target=self.microphone_worker, daemon=True
        )
        self.voice_thread.start()

    def set_context(self, state, survey, reorder=None, question_id=None, allowed=None):
        mode = "OX"
        field = None
        if state == "SURVEY" and reorder is None and survey is not None and not survey.confirming:
            field = survey.sections[survey.section][0]
            if field != "soda":
                mode = "NUMBER"
        identity = question_id if question_id is not None else (state, field, bool(survey and survey.confirming))
        choices = tuple(allowed) if allowed is not None else ((1, 2) if mode == "OX" else (1, 2, 3))
        if identity != self.question_id or mode != self.mode or choices != self.gate.allowed:
            same_mode = mode == self.mode
            self.question_id = identity
            self.mode = mode
            self.gate.configure(choices, preserve_release=same_mode)
            self.set_active(False)
            with self.lock:
                self.token += 1
            print("[입력 방식]", "팔 동그라미·엑스" if mode == "OX" else "손가락 개수")

    def set_active(self, active, reset_gate=True):
        with self.lock:
            if active == self.active:
                return
            self.active = active
            self.token += 1
        if reset_gate:
            self.gate.pause()

    def consume(self):
        with self.lock:
            self.token += 1
        self.gate.pause()

    def microphone_worker(self):
        try:
            import speech_recognition as sr

            recognizer = sr.Recognizer()
            recognizer.operation_timeout = 5

            with sr.Microphone(device_index=self.microphone_index) as source:
                recognizer.adjust_for_ambient_noise(source, duration=1)
                self.voice_status = "음성 입력 준비 완료"
                print("[음성] 준비 완료")

                while not self.stop.is_set():
                    with self.lock:
                        active = self.active
                        token = self.token

                    if not active:
                        self.stop.wait(0.1)
                        continue

                    try:
                        audio = recognizer.listen(
                            source, timeout=1, phrase_time_limit=3
                        )

                        with self.lock:
                            if not self.active or token != self.token:
                                continue

                        text = recognizer.recognize_google(
                            audio, language="ko-KR"
                        )
                        number = voice_number(text)

                        print("[음성 인식]", text)

                        if number is not None:
                            with self.lock:
                                if not self.active or token != self.token:
                                    continue
                            self.events.put((
                                token, number, time.monotonic()
                            ))

                    except (
                        sr.WaitTimeoutError,
                        sr.UnknownValueError,
                    ):
                        continue

                    except sr.RequestError as error:
                        self.voice_status = "음성 서비스 연결 오류 · 모션과 버튼 사용 가능"
                        print("[음성 서비스 오류]", error)
                        self.stop.wait(1)

        except Exception as error:
            self.voice_status = "마이크 사용 불가 · 모션과 버튼 사용 가능"
            print("[음성 사용 불가]", error)
            print("팔·손가락·키보드는 계속 사용할 수 있습니다.")

    def poll(self, frame, key, active, reason="", voice_active=None):
        # 모션·버튼 입력 허용과 마이크 허용을 분리합니다.
        self.set_active(active if voice_active is None else active and voice_active,
                        reset_gate=False)
        height, width = frame.shape[:2]

        # 인식용 영상은 줄이고, 뼈대는 원래 영상에 표시합니다.
        detect_width = min(640, width)
        detect_height = max(1, round(height * detect_width / width))

        small = cv2.resize(
            frame, (detect_width, detect_height)
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # 질문 종류와 관계없이 두 추적기를 모두 실행합니다.
        body_result = self.body.process(rgb)
        hand_result = self.hands.process(rgb)

        arm = "UNKNOWN"

        if body_result.pose_landmarks:
            self.draw.draw_landmarks(
                frame,
                body_result.pose_landmarks,
                self.body_module.POSE_CONNECTIONS,
            )
            arm = self.classify_arms(
                body_result.pose_landmarks.landmark
            )

        detected_hands = hand_result.multi_hand_landmarks or []
        number = None
        finger_states = []

        for hand in detected_hands:
            self.draw.draw_landmarks(
                frame,
                hand,
                self.hand_module.HAND_CONNECTIONS,
                self.draw.DrawingSpec(
                    color=(0, 255, 255),
                    thickness=1,
                    circle_radius=2,
                ),
                self.draw.DrawingSpec(
                    color=(255, 120, 0),
                    thickness=1,
                ),
            )

        if len(detected_hands) == 1:
            number, finger_states = count_fingers(
                detected_hands[0].landmark,
                width,
                height,
            )

        if not detected_hands:
            hand_text = "손 감지 안 됨: 손바닥을 카메라 쪽으로 보여주세요."
        elif len(detected_hands) > 1:
            hand_text = "두 손 감지: 번호 선택은 한 손으로 해주세요."
        elif number is None:
            hand_text = "손 감지됨: 손을 조금 더 가까이 보여주세요."
        else:
            hand_text = f"손 감지됨 · 펼친 손가락 {number}개"

        if finger_states:
            names = ("엄지", "검지", "중지", "약지", "새끼")
            detail = " / ".join(
                f"{name}:{'폄' if opened else '접음'}"
                for name, opened in zip(names, finger_states)
            )
        else:
            detail = "손가락 마디와 손끝을 확인하는 중"


        now = time.monotonic()
        if self.mode == "OX":
            value = 1 if arm == "O" else 2 if arm == "X" else None
            neutral = bool(body_result.pose_landmarks) and arm == "UNKNOWN"
            label = {"O": "동그라미", "X": "엑스"}.get(arm, "확인 중")
            mode_text = f"팔 답변: 동그라미는 예 / 엑스는 아니오 · 감지: {label}"
        else:
            value = number if number in (1, 2, 3) else None
            neutral = not detected_hands or (len(detected_hands) == 1 and number == 0)
            mode_text = "손가락 답변: 어떤 손가락이든 한 개·두 개·세 개"

        voices = []
        while True:
            try:
                token, voice_value, received = self.events.get_nowait()
            except queue.Empty:
                break
            with self.lock:
                valid = token == self.token
            if valid and self.active and now - received <= 2:
                voices.append(voice_value)

        selected = self.gate.step(value, neutral, key, active, voices, now)
        self.last_source = self.gate.last_source
        if not active:
            progress = reason or "질문 대기 중 · 인식 화면만 표시"
        elif self.gate.release_required:
            progress = "다음 답변 준비: 팔을 내리거나 주먹을 쥐어주세요."
        elif self.gate.pending is not None:
            progress = "선택 확정 중 · 잠시 기다려주세요."
        elif self.gate.held_value is not None:
            elapsed = min(0.5, max(0, now - self.gate.held_since))
            progress = f"선택 후보 {self.gate.held_value}번 · 유지 {elapsed:.1f}초 / 0.5초"
        else:
            progress = "답변 가능 · 화면에 표시된 동작이나 번호를 선택하세요."
        self.status_lines = [mode_text, hand_text, detail, progress, self.voice_status]
        if key in (ord("q"), 27):
            return key
        if selected is not None:
            print(f"[최종 입력] {self.last_source}: {selected}번")
            # 같은 질문에 대한 늦은 음성 결과를 폐기합니다.
            with self.lock:
                self.token += 1
            return ord(str(selected))
        return 255

    def close(self):
        self.stop.set()

        with self.lock:
            self.active = False
            self.token += 1

        try:
            self.body.close()
        finally:
            self.hands.close()
        self.voice_thread.join(timeout=0.2)
