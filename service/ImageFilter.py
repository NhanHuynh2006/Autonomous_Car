# import cv2
# import numpy as np
# import time

# class ImageFilter:
#     def __init__(self):
#         self.DIFF_THRESHOLD = 25        # Ngưỡng chênh lệch pixel
#         self.EMPTY_FRAME_RATIO = 0.02   # % pixel thay đổi tối thiểu để coi là "không rỗng"
#         self.SKIP_MAX = 5               # Số frame tối đa bỏ qua liên tục
#         self.DISPLAY = True             # Hiện hình để debug
#         self.skip_count = 0
#         self.prev_gray = None

#     def __call__(self, frame):
#         return self.run_filter(frame)

#     def run_filter(self, frame):
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#         if self.prev_gray is None:
#             self.prev_gray = gray.copy()
#             return True

#         # Tính chênh lệch giữa frame hiện tại & frame trước đó
#         diff = cv2.absdiff(gray, self.prev_gray)
#         _, diff_bin = cv2.threshold(diff, self.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

#         changed_pixels = np.count_nonzero(diff_bin)
#         total_pixels = diff_bin.size
#         ratio = changed_pixels / total_pixels

#         # --- Check empty / no-change frame ---
#         if ratio < self.EMPTY_FRAME_RATIO:
#             self.skip_count += 1
#             if self.skip_count <= self.SKIP_MAX:
#                 # Bỏ qua frame
#                 print(f"[SKIP] Empty frame detected (ratio={ratio:.4f})")
#                 return False
#         self.skip_count = 0
#         self.prev_gray = gray.copy()
#         return True
        

#     # --- MAIN ---
#     def main():
#         cap = cv2.VideoCapture(0)
#         ret, prev = cap.read()

#         if not ret:
#             print("Không lấy được frame đầu tiên!")
#             return

#         prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
#         skip_count = 0

#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#             # Tính chênh lệch giữa frame hiện tại & frame trước đó
#             diff = cv2.absdiff(gray, prev_gray)
#             _, diff_bin = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

#             changed_pixels = np.count_nonzero(diff_bin)
#             total_pixels = diff_bin.size
#             ratio = changed_pixels / total_pixels

#             # --- Check empty / no-change frame ---
#             if ratio < EMPTY_FRAME_RATIO:
#                 skip_count += 1
#                 if skip_count <= SKIP_MAX:
#                     # Bỏ qua frame
#                     print(f"[SKIP] Empty frame detected (ratio={ratio:.4f})")
#                     if DISPLAY:
#                         cv2.imshow("Frame", frame)
#                     if cv2.waitKey(1) == ord('q'):
#                         break
#                     continue

#             # Reset skip counter
#             skip_count = 0

#             # --- Run model inference ---
#             output = run_inference(frame)
#             print("Inference:", output)

#             # Update reference frame
#             prev_gray = gray.copy()

#             if DISPLAY:
#                 cv2.imshow("Frame", frame)
#             if cv2.waitKey(1) == ord('q'):
#                 break

#         cap.release()
#         cv2.destroyAllWindows()

#     if __name__ == "__main__":
#         main()

import cv2
import numpy as np

class ImageFilter:
    def __init__(self):
        self.prev_small = None
        self.scale = 0.25      # 640×360 -> 160×90
        self.mad_threshold = 3 # ngưỡng khung không thay đổi
        self.check_every = 3
        self.skip_count = 0
        self.skip_max = 5
        self.frame_id = 0

    def __call__(self, frame):
        self.frame_id += 1

        # Chỉ check mỗi N frame (tăng hiệu suất)
        if self.frame_id % self.check_every != 0:
            return True

        # Convert nhanh sang grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Resize xuống size nhỏ (tăng tốc ~16 lần)
        small = cv2.resize(gray, (0,0), fx=self.scale, fy=self.scale)

        if self.prev_small is None:
            self.prev_small = small.copy()
            return True

        # Mean Absolute Difference (rất nhanh)
        mad = np.mean(cv2.absdiff(small, self.prev_small))

        if mad < self.mad_threshold:
            self.skip_count += 1
            if self.skip_count <= self.skip_max:
                print(f"[SKIP] MAD={mad:.2f}")
                return False

        # reset
        self.skip_count = 0
        self.prev_small = small.copy()
        return True
