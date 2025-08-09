import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def detect_liveness(face_img):
    """
    Deteksi liveness sederhana berbasis tekstur menggunakan LBP.
    Parameter:
      face_img: gambar wajah (BGR)
    Return:
      True jika dianggap wajah asli
      False jika spoof (foto, video, print, masker)
    """

    # Konversi ke grayscale
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    
    # Resize ke ukuran kecil untuk konsistensi (misal 100x100)
    gray = cv2.resize(gray, (100, 100))

    # Parameter LBP
    radius = 3
    n_points = 8 * radius

    # Hitung LBP
    lbp = local_binary_pattern(gray, n_points, radius, method="uniform")

    # Hitung histogram LBP
    (hist, _) = np.histogram(lbp.ravel(),
                             bins=np.arange(0, n_points + 3),
                             range=(0, n_points + 2))

    # Normalisasi histogram
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)

    # Hitung entropy histogram sebagai fitur tekstur
    entropy = -np.sum(hist * np.log2(hist + 1e-7))

    # Threshold entropy (hasil threshold ini bisa kamu sesuaikan)
    # Asumsi: wajah asli punya tekstur lebih kompleks → entropy lebih tinggi
    if entropy > 3.95:
        return True  # wajah asli
    else:
        return False  # kemungkinan spoof
