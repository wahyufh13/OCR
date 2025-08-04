import cv2
import string
from paddleocr import PaddleOCR

# Initialize PaddleOCR
ocr = PaddleOCR(lang='en', use_angle_cls=True)  # hanya English, sudah cukup untuk huruf+angka plat

# Mapping dictionaries untuk koreksi OCR
dict_char_to_int = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
dict_int_to_char = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}


def license_complies_format(text):
    """
    Validasi plat Indonesia:
    1 huruf depan + 1-4 angka + 1-3 huruf belakang
    """
    text = text.upper().replace(' ', '')

    # Cek panjang minimal dan maksimal
    if len(text) < 3 or len(text) > 8:
        return False

    # Harus mulai dengan huruf
    if not (text[0].isalpha() or text[0] in dict_int_to_char):
        return False

    # Cari panjang angka di tengah
    digit_count = 0
    for c in text[1:]:
        if c.isdigit() or c in dict_char_to_int:
            digit_count += 1
        else:
            break

    # Minimal 1 angka, maksimal 4 angka
    if digit_count < 1 or digit_count > 4:
        return False

    # Sisa huruf belakang 1-3 huruf (kalau ada)
    back_len = len(text) - (1 + digit_count)
    if back_len < 0 or back_len > 3:
        return False

    return True


def format_license(text):
    """
    Format plat nomor Indonesia:
    H N HHH (1 huruf depan, 1-4 angka, 1-3 huruf belakang)
    Koreksi kesalahan OCR berdasarkan posisi karakter.
    """
    text = text.upper().replace(' ', '')

    # Cari panjang angka di tengah
    digit_count = 0
    for c in text[1:]:
        if c.isdigit() or c in dict_char_to_int.keys():
            digit_count += 1
        else:
            break

    # Pisahkan bagian depan, angka, dan belakang
    front_letter = text[0]
    middle_digits = text[1 : 1 + digit_count]
    back_letters = text[1 + digit_count :]

    # --- Koreksi huruf depan (pastikan huruf)
    if front_letter in dict_int_to_char:  # jika angka yg mirip huruf
        front_letter = dict_int_to_char[front_letter]

    # --- Koreksi angka tengah (pastikan angka)
    fixed_middle = ""
    for c in middle_digits:
        if c in dict_char_to_int:  # misal S → 5
            fixed_middle += dict_char_to_int[c]
        else:
            fixed_middle += c

    # --- Koreksi huruf belakang (pastikan huruf)
    fixed_back = ""
    for c in back_letters:
        if c in dict_int_to_char:  # misal 1 → I
            fixed_back += dict_int_to_char[c]
        else:
            fixed_back += c

    return front_letter + fixed_middle + fixed_back


def read_license_plate(license_plate_crop):
    """
    OCR plat nomor menggunakan PaddleOCR
    """
    # Preprocessing agar kontras lebih baik
    gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    # PaddleOCR bisa menerima numpy array (BGR atau grayscale)
    result = ocr.ocr(thresh, cls=True)

    for line in result[0]:  # ambil hasil OCR per-baris
        text = line[1][0]
        score = line[1][1]

        text = text.upper().replace(' ', '')
        if license_complies_format(text):
            return format_license(text), score

    return None, None
