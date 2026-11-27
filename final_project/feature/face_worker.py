"""기존 YuNet·SFace 얼굴 인식과 명시적 얼굴 등록을 담당합니다."""
import os
from pathlib import Path

import cv2
import numpy as np
from yunet import YuNetDetector


class FaceWorker:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.face_dir = self.base_dir / 'registered_faces'
        self.face_path = self.face_dir / 'my_face.npy'
        models = [self.base_dir / 'models' / 'face_recognition_sface_2021dec.onnx',
                  self.base_dir / 'face_recognition_sface_2021dec.onnx']
        self.model_path = next((p for p in models if p.is_file()), models[0])
        if not self.model_path.is_file():
            raise FileNotFoundError(f'얼굴 인식 모델을 찾지 못했습니다: {self.model_path}')
        self.detector = YuNetDetector()
        self.recognizer = cv2.FaceRecognizerSF.create(str(self.model_path), '')
        self.similarity_threshold = 0.363
        self.registered_feature = None
        # 기존 파일은 삭제·이동하지 않습니다. 기존 main.py의 등록 경로도 지원합니다.
        legacy = self.face_dir / '이현석.npy'
        existing = self.face_path if self.face_path.is_file() else legacy
        if existing.is_file():
            self.registered_feature = self._normalize(np.load(existing, allow_pickle=False))
        self.registering = False
        self.registration_count = 0
        self.register_features = []
        print('[완료] 얼굴 인식 준비 · 등록 정보 있음' if self.registered_feature is not None
              else '[완료] 얼굴 인식 준비 · 미등록 주문 가능, 대기 중 등록 가능')

    @staticmethod
    def _normalize(feature):
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if vector.size != 128 or not np.isfinite(vector).all() or norm < 1e-8:
            raise ValueError('얼굴 특징 데이터가 올바르지 않습니다. 기존 파일은 유지됩니다.')
        return (vector / norm).reshape(1, -1)

    def start_registration(self):
        # 대기 화면의 등록 키 입력을 본인 등록 동의로 취급합니다.
        self.registering = True
        self.registration_count = 0
        self.register_features = []
        print('[얼굴 등록] 기존 특징을 덮어쓰는 본인 등록을 시작합니다. 한 명만 정면을 봐주세요.')

    def _save_registration(self):
        feature = self._normalize(np.mean(self.register_features, axis=0))
        self.face_dir.mkdir(exist_ok=True)
        temporary = self.face_path.with_suffix('.npy.tmp')
        try:
            with temporary.open('wb') as stream:
                np.save(stream, feature.reshape(-1), allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.face_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        self.registered_feature = feature
        self.registering = False
        self.register_features = []
        print('[얼굴 등록 완료] 등록 고객으로 인식합니다.')

    def recognize(self, frame):
        faces = self.detector.detect_raw(frame)
        if self.registering and len(faces) != 1:
            # 서로 다른 사람의 특징이 섞이지 않도록 다시 수집합니다.
            self.register_features = []
            self.registration_count = 0
        results = []
        for face in faces:
            aligned = self.recognizer.alignCrop(frame, face)
            feature = self._normalize(self.recognizer.feature(aligned))
            if self.registering and len(faces) == 1:
                self.register_features.append(feature.reshape(-1))
                self.registration_count = len(self.register_features)
                if self.registration_count >= 20:
                    self._save_registration()
            score = 0.0
            if self.registered_feature is not None:
                score = float(self.recognizer.match(self.registered_feature, feature,
                                                   cv2.FaceRecognizerSF_FR_COSINE))
            is_me = self.registered_feature is not None and score >= self.similarity_threshold
            x, y, width, height = face[:4]
            results.append({
                'name': '등록 고객' if is_me else '미등록 고객',
                'customer_id': 'lee_hyunseok' if is_me else None,
                'similarity': score,
                'is_me': bool(is_me),
                'box': (int(x), int(y), int(width), int(height)),
            })
        return results
