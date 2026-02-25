from collections import Counter

def get_detection_stats(results, model):
    boxes = results[0].boxes

    if boxes is None or len(boxes.cls) == 0:
        return 0, {}

    classes = [model.names[int(cls)] for cls in boxes.cls]
    counts = Counter(classes)

    total = sum(counts.values())
    return total, dict(counts)