import cv2

def open_camera(index=0):
    """Opens webcam at 1280x720 using cv2.VideoCapture."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap

def read_frame(cap):
    """Returns frame or None."""
    if cap is None or not cap.isOpened():
        return None
    ret, frame = cap.read()
    if not ret:
        return None
    return frame

def release_camera(cap):
    """Releases cap and destroys all windows."""
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
