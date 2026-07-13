from __future__ import annotations

INTERNAL_KEYPOINT_INDICES = (0, 1, 2, 3, 4, 5, 6)
FLIP_INDEX_7 = (3, 4, 5, 0, 1, 2, 6)
SINGLE_ROOT_CLASS = 0
DOUBLE_ROOT_CLASS = 1
TRIPLE_ROOT_CLASS = 2
TOOTH_CLASSES = (SINGLE_ROOT_CLASS, DOUBLE_ROOT_CLASS, TRIPLE_ROOT_CLASS)


def reported_keypoint_indices(class_id: int) -> tuple[int, int, int, int, int, int]:
    if class_id == SINGLE_ROOT_CLASS:
        return (0, 1, 6, 3, 4, 6)
    if class_id in (DOUBLE_ROOT_CLASS, TRIPLE_ROOT_CLASS):
        return (0, 1, 2, 3, 4, 5)
    raise ValueError(f"unsupported tooth class for reported landmarks: {class_id}")
