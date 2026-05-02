import cv2

def segment_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = sorted(boxes, key=lambda b: b[0])

    symbols = []

    for (x, y, w, h) in boxes:
        if w * h < 50:
            continue

        roi = thresh[y:y+h, x:x+w]
        roi = cv2.resize(roi, (28, 28))

        symbols.append(roi)

    return symbols