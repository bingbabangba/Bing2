"""머리 회전 궤적으로부터 모션 블러를 합성한다.

방법: 노출 시간 동안의 카메라 회전 R(t) 를 여러 시점에서 샘플링하고, 각 시점마다
순수 회전 호모그래피 H = K R^T K^-1 로 원본 영상을 와핑한 뒤 평균한다.
-> 영상 위치마다 블러 방향/길이가 달라지는(공간적으로 변하는) 회전 블러가 된다.
(roll 이 있으면 가장자리일수록 블러가 길어진다.)

가정:
  * 핀홀 카메라, 렌즈 왜곡 없음, 글로벌 셔터 (롤링 셔터는 TODO).
  * 카메라 병진은 무시 (먼 물체 기준). 노출 중 장면은 정지.
  * 노출 '중간' 시점을 기준 자세로 둬서 GT 박스는 원본 그대로 사용.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .gait_motion import HeadMotion


def intrinsics(width: int, height: int, hfov_deg: float = 90.0) -> np.ndarray:
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def rot_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """카메라 좌표계(x 오른쪽, y 아래, z 앞): roll=z축, pitch=x축, yaw=y축 회전."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return Ry @ Rx @ Rz


def homographies(rel_angles: np.ndarray, K: np.ndarray) -> list[np.ndarray]:
    Kinv = np.linalg.inv(K)
    return [K @ rot_matrix(*a).T @ Kinv for a in rel_angles]


def blur_extent_px(rel_angles: np.ndarray, K: np.ndarray, width: int, height: int) -> float:
    """노출 동안 영상 점들이 그리는 궤적 길이(px)의 평균. 블러 강도 지표로 쓴다."""
    if len(rel_angles) < 2:
        return 0.0
    xs = np.linspace(0, width - 1, 5)
    ys = np.linspace(0, height - 1, 5)
    pts = np.array([[x, y, 1.0] for y in ys for x in xs]).T  # (3, 25)
    proj = []
    for H in homographies(rel_angles, K):
        q = H @ pts
        proj.append(q[:2] / q[2:])
    proj = np.stack(proj)  # (n, 2, 25)
    seg = np.linalg.norm(np.diff(proj, axis=0), axis=1)  # (n-1, 25)
    return float(seg.sum(axis=0).mean())


def apply_motion_blur(img: np.ndarray, motion: HeadMotion, t_mid: float, exposure_s: float,
                      hfov_deg: float = 90.0, max_samples: int = 64) -> tuple[np.ndarray, float]:
    """img(uint8, HxWxC) 에 시각 t_mid, 노출 exposure_s 의 회전 블러를 적용.

    반환: (블러 영상 uint8, 평균 블러 길이 px)
    """
    h, w = img.shape[:2]
    K = intrinsics(w, h, hfov_deg)
    if exposure_s <= 0:
        return img.copy(), 0.0
    # 대략적인 블러 길이로 샘플 수 결정 (1 px 당 1 샘플 이상)
    coarse = motion.exposure_samples(t_mid, exposure_s, 9)
    length = blur_extent_px(coarse, K, w, h)
    n = int(np.clip(math.ceil(length * 1.5) + 1, 2, max_samples))
    rel = motion.exposure_samples(t_mid, exposure_s, n)
    length = blur_extent_px(rel, K, w, h)
    if length < 0.25:
        return img.copy(), length
    acc = np.zeros(img.shape, dtype=np.float32)
    for H in homographies(rel, K):
        acc += cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
    out = np.clip(acc / len(rel) + 0.5, 0, 255).astype(np.uint8)
    return out, length
