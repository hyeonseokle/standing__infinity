
import cv2
from pathlib import Path


class YuNetDetector:

    def __init__(self):

        # 현재 파일이 있는 폴더
        BASE_DIR = Path(__file__).resolve().parent

        # YuNet 모델 경로
        MODEL_PATH = (
            BASE_DIR
            / "models"
            / "face_detection_yunet_2023mar.onnx"
        )

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"YuNet 모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
            )

        self.detector = cv2.FaceDetectorYN_create(
            str(MODEL_PATH),
            "",
            (640, 360),
            0.7,
            0.3,
            5000
        )

        print("[완료] YuNet 모델 로딩 성공")

    # 얼굴 위치와 랜드마크 반환
    def detect_raw(self, frame):

        height, width = frame.shape[:2]

        # 720p 영상 비율에 맞춰 크기 조정
        small = cv2.resize(frame, (640, 360))

        self.detector.setInputSize((640, 360))

        _, results = self.detector.detect(small)

        faces = []

        if results is not None:

            scale_x = width / 640
            scale_y = height / 360

            for face in results:

                converted = face.copy()

                # 얼굴 위치 좌표 변환
                converted[0] *= scale_x
                converted[1] *= scale_y
                converted[2] *= scale_x
                converted[3] *= scale_y

                # 눈, 코, 입 랜드마크 좌표 변환
                for i in range(4, 14, 2):

                    converted[i] *= scale_x
                    converted[i + 1] *= scale_y

                faces.append(converted)

        return faces

    # 얼굴 위치만 반환
    def detect(self, frame):

        raw_faces = self.detect_raw(frame)

        boxes = []

        for face in raw_faces:

            x, y, w, h = face[:4]

            boxes.append((
                int(x),
                int(y),
                int(w),
                int(h)
            ))

        return boxes
