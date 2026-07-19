import cv2
import numpy as np
import os
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

def color_correction(img):
    """
    Thuật toán Gray World cải tiến: Giới hạn hệ số khuếch đại (gain)
    để tránh hiện tượng nhiễu đỏ (red artifacts) ở vùng nước sâu tối.
    """
    b, g, r = cv2.split(img.astype(np.float32))

    avg_b = np.mean(b)
    avg_g = np.mean(g)
    avg_r = np.mean(r)

    # Tránh chia cho 0 nếu ảnh quá tối
    avg_b = max(avg_b, 1.0)
    avg_g = max(avg_g, 1.0)
    avg_r = max(avg_r, 1.0)

    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    kb = avg_gray / avg_b
    kg = avg_gray / avg_g
    kr = avg_gray / avg_r

    # Giới hạn tối đa hệ số khuếch đại không quá 2.5 lần để tránh cháy màu
    kb = min(kb, 2.5)
    kg = min(kg, 2.5)
    kr = min(kr, 2.5)

    b = np.clip(b * kb, 0, 255)
    g = np.clip(g * kg, 0, 255)
    r = np.clip(r * kr, 0, 255)

    return cv2.merge([b, g, r]).astype(np.uint8)

def apply_clahe(img):
    """
    Áp dụng CLAHE lên kênh L của không gian màu LAB.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # clipLimit=2.0, tileGridSize=(8,8) là tỷ lệ vàng để tăng chi tiết vật thể nhỏ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def process_single_image(args):
    """
    Hàm xử lý cho từng ảnh đơn lẻ (để chạy đa luồng)
    """
    in_path, out_path = args
    img = cv2.imread(in_path)
    if img is None:
        return
    
    img_corrected = color_correction(img)
    img_enhanced = apply_clahe(img_corrected)
    cv2.imwrite(out_path, img_enhanced)

def process_dataset(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(image_extensions)]

    tasks = []
    for filename in image_files:
        in_path = os.path.join(input_folder, filename)
        out_path = os.path.join(output_folder, filename)
        tasks.append((in_path, out_path))

    print(f"\n[Xử lý] Đang tăng cường {len(image_files)} ảnh từ: {input_folder}")
    
    with ThreadPoolExecutor() as executor:
        list(tqdm(executor.map(process_single_image, tasks), total=len(tasks), desc="Progress"))

if __name__ == "__main__":
    src_root = "data/URPC2020_YOLO"
    dst_root = "data/URPC2020_CLAHE"

    for folder_name in ["train", "val", "test"]:
        input_img_dir = f"{src_root}/images/{folder_name}"
        output_img_dir = f"{dst_root}/images/{folder_name}"
        
        input_label_dir = f"{src_root}/labels/{folder_name}"
        output_label_dir = f"{dst_root}/labels/{folder_name}"

        # Xóa output cũ để tránh lẫn ảnh split trước
        if os.path.exists(output_img_dir):
            shutil.rmtree(output_img_dir)

        # 1. Xử lý ảnh
        if os.path.exists(input_img_dir):
            process_dataset(input_img_dir, output_img_dir)
        else:
            print(f"Không tìm thấy thư mục ảnh: {input_img_dir}")

        # 2. Sao chép nhãn (Labels)
        if os.path.exists(input_label_dir):
            if os.path.exists(output_label_dir):
                shutil.rmtree(output_label_dir) # Xóa nếu đã tồn tại để tránh copy đè lồng thư mục
            shutil.copytree(input_label_dir, output_label_dir)
