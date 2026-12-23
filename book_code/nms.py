import numpy as np

def nms(boxes: np.ndarray, scores: np.ndarray, limit: float = 0.5) -> list[int]:
    """boxes: (n, 4) with x1, y1, x2, y2. Return the boxes to keep."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = np.argsort(-scores), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        low = np.maximum(boxes[i, :2], boxes[rest, :2])
        high = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(high - low, 0, None).prod(1)
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[iou <= limit]
    return keep
