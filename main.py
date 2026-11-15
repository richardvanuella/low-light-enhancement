
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


# 1. KONFIGURASI FOLDER
INPUT_FOLDER = Path("input_images")

SUPPORTED_FORMATS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
]

# 2. GAMMA CORRECTION
def gamma_correction(image, gamma=0.5):

    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(image, table)

# 3. CLAHE
def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((
        enhanced_l,
        a_channel,
        b_channel
    ))

    return cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2BGR
    )

# 4. MEDIAN FILTERING
def apply_median_filter(image):
    return cv2.medianBlur(image, 3)


# 5. IMAGE SHARPENING
def apply_sharpening(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(image, -1, kernel)

# 6. KOMBINASI METODE
def combined_enhancement(image):
    result = gamma_correction(image, gamma=0.5)
    result = apply_clahe(result)
    result = apply_median_filter(result)
    result = apply_sharpening(result)
    return result

# 7. EVALUASI KUALITAS CITRA
def calculate_metrics(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )
    brightness = np.mean(gray)
    contrast = np.std(gray)
    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    probability = histogram / histogram.sum()
    probability = probability[probability > 0]
    entropy = -np.sum(
        probability * np.log2(probability)
    )
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return {
        "Brightness": round(float(brightness), 2),
        "Contrast": round(float(contrast), 2),
        "Entropy": round(float(entropy), 2),
        "Sharpness": round(float(sharpness), 2)
    }

# 8. MENAMPILKAN HASIL ENHANCEMENT
def show_comparison(images):
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    fig.canvas.manager.set_window_title(
        "Image Enhancement - Comparison"
    )

    for ax, (title, image) in zip(
        axes.flatten(),
        images.items()
    ):

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        ax.imshow(rgb_image)

        ax.set_title(title, fontsize=12)

        ax.axis("off")

    fig.suptitle(
        "Low-Light Image Enhancement",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

# 9. MENAMPILKAN HISTOGRAM
def show_histogram(original, enhanced):
    original_gray = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    enhanced_gray = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2GRAY
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.canvas.manager.set_window_title(
        "Image Enhancement - Histogram"
    )

    ax.hist(
        original_gray.ravel(),
        bins=256,
        range=(0, 256),
        alpha=0.5,
        label="Original"
    )

    ax.hist(
        enhanced_gray.ravel(),
        bins=256,
        range=(0, 256),
        alpha=0.5,
        label="Combined Enhancement"
    )

    ax.set_title("Histogram Comparison")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()

# 10. MENAMPILKAN TABEL EVALUASI
def show_evaluation(images):
    evaluation = []
    for name, image in images.items():
        metrics = calculate_metrics(image)
        metrics["Method"] = name
        evaluation.append(metrics)

    dataframe = pd.DataFrame(evaluation)
    dataframe = dataframe[
        [
            "Method",
            "Brightness",
            "Contrast",
            "Entropy",
            "Sharpness"
        ]
    ]

    print("\n========== HASIL EVALUASI ==========")
    print(dataframe.to_string(index=False))
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.canvas.manager.set_window_title(
        "Image Enhancement - Evaluation"
    )

    ax.axis("off")

    table = ax.table(
        cellText=dataframe.values,
        colLabels=dataframe.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    ax.set_title(
        "Image Enhancement Evaluation",
        fontsize=14,
        pad=20
    )

    plt.tight_layout()
    return dataframe

# 11. MEMILIH GAMBAR
def select_image():
    image_files = sorted([
        path for path in INPUT_FOLDER.iterdir()
        if path.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not image_files:
        print("Tidak ada gambar di folder input_images!")
        return None

    # print("\n====================================")
    print("       LOW-LIGHT ENHANCEMENT")
    # print("====================================")

    print("\nPilih gambar yang ingin diproses:\n")
    for index, image_path in enumerate(image_files, start=1):
        print(f"{index}. {image_path.name}")

    print("0. Keluar")

    while True:
        try:
            choice = int(input("\nMasukkan nomor gambar: "))
            if choice == 0:
                return None
            if 1 <= choice <= len(image_files):
                return image_files[choice - 1]
            print("Nomor tidak tersedia. Silakan coba lagi.")
        except ValueError:
            print("Masukkan angka yang valid!")

# 12. PROSES GAMBAR
def process_image(image_path): 
    print("\nMemproses:", image_path.name)
    original = cv2.imread(str(image_path))
    if original is None:
        print("Gagal membaca gambar!")
        return
    
    # Menjalankan metode enhancement
    images = {
        "Original": original,
        "Gamma Correction": gamma_correction(
            original,
            gamma=0.5
        ),

        "CLAHE": apply_clahe(original),

        "Median Filtering": apply_median_filter(
            original
        ),

        "Sharpening": apply_sharpening(
            original
        ),

        "Combined Enhancement": combined_enhancement(
            original
        )
    }

    print("Pemrosesan berhasil!")

    # Menampilkan perbandingan gambar
    show_comparison(images)

    # Menampilkan histogram
    show_histogram(
        original,
        images["Combined Enhancement"]
    )

    # Menampilkan evaluasi
    dataframe = show_evaluation(images)

    print("\nTutup seluruh jendela visualisasi untuk selesai.")

    # Menampilkan semua jendela
    plt.show()

# 13. PROGRAM UTAMA
def main():
    while True:
        image_path = select_image()
        if image_path is None:
            print("\nProgram selesai.")
            break

        process_image(image_path)
        # print("\n====================================")
        print("Pemrosesan gambar selesai!")
        # print("====================================")
        again = input(
            "\nApakah ingin memproses gambar lain? (y/n): "
        ).lower().strip()
        if again != "y":
            print("\nProgram selesai.")
            break


if __name__ == "__main__":

    main()