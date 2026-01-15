import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
import math 

class FuzzyPID:
    # # def __init__(self, kp_base=0.369, ki_base=0.00113, kd_base=0.1):
    # def __init__(self, kp_base=0.18, ki_base=0.0, kd_base=0.125):
    # day
    # def __init__(self, kp_base=0.215, ki_base=0.0, kd_base=0.08):
    # night 
    # def __init__(self, kp_base=0.14, ki_base=0.0, kd_base=0.07):

    # def __init__(self, kp_base=0.21453, ki_base=0.000005, kd_base=0.08):
    #duong to
    # def __init__(self, kp_base=0.18, ki_base=0.0, kd_base=0.08):
    #state khuc cuoi (quanh co + len cau + ve dich)
    # def __init__(self, kp_base=0.35, ki_base=0.0005, kd_base=0.145, offset = int(0), look_ahead = 0.4795):
    # def __init__(self, kp_base=0.335, ki_base=0.0005, kd_base=0.145, offset = int(0), look_ahead = 0.4795):
    def __init__(self, kp_base=0.335, ki_base=0.0005, kd_base=0.145, offset = int(5), look_ahead = 0.4795):
    # #speed 13-15 (min-max)
    # def __init__(self, kp_base=0.375, ki_base=0.0015, kd_base=0.01, offset = int(5)):
    # speed 15-20 (min, max)
    # def __init__(self, kp_base=0.375, ki_base=0.0, kd_base=0.0, offset = 0):
        # PID cơ bản
        self.kp_base = kp_base
        self.ki_base = ki_base
        self.kd_base = kd_base
        self.prev_angle = 0.0
        self.offset = offset
        # self.interval = 0.060
        self.interval = 0.070

        # Lưu trữ trạng thái PID
        self.prev_error = 0
        self.integral = 0
        self.sto_integral = []
        self.prev_time = 0
        self.derivative = 0
        self.look_ahead = look_ahead

        #Warp
        # src_pts = np.float32([
        #     [320*0.05, 320*0.87],
        #     [320*0.95, 320*0.87],
        #     [320*0.8,  320*0.3],
        #     [320*0.2,  320*0.3],
        # ])
        src_pts = np.float32([
            [320*0.01, 320*0.75],
            [320*0.99, 320*0.75],
            [320*0.8,  320*0.35],
            [320*0.2,  320*0.35],
        ])
        dst_pts = np.float32([[0, 319],[319,319],[319,0],[0,0]])
        self.M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # ----------------------------
    #  HÀM THUỘC FUZZY
    # ----------------------------
    def fuzzify(self, x):
        """Trả về mức độ thuộc về 3 tập mờ: Negative, Zero, Positive"""
        neg = max(0, min(1, -x))
        zero = max(0, 1 - abs(x))
        pos = max(0, min(1, x))
        return neg, zero, pos

    # ----------------------------
    #  LUẬT FUZZY SỬA Kp, Ki, Kd
    # ----------------------------
    def fuzzy_rules(self, e_norm, de_norm):
        eN, eZ, eP = self.fuzzify(e_norm)
        dN, dZ, dP = self.fuzzify(de_norm)

        # Kp tăng khi lỗi lớn
        Kp_scale = (
            1.2 * (eN + eP) +
            1.0 * eZ
        )

        # Ki thấp để tránh tích lũy sai nhiều
        Ki_scale = (
            0.2 * eZ +
            0.0 * (eN + eP)
        )

        # Kd tăng khi đạo hàm lớn để giảm dao động
        Kd_scale = (
            1.2 * (dN + dP) +
            1.0 * dZ
        )

        return Kp_scale, Ki_scale, Kd_scale

    # ----------------------------
    #  TÍNH GÓC LÁI
    # ----------------------------
    def __call__(self, mask, image, debug = True, extreme_turn = False):
        return self.compute_steering(mask, image, debug, extreme_turn)
    
    def update_lookahead(self, look_ahead = 0.5, kd = 0.05):
        self.look_ahead = look_ahead
        self.kd_base = kd

    def warp_mask_to_bev(self, mask, dst_size=(255, 255)):
        """
        Chuyển mask nhị phân 255×255 sang Bird's‑Eye View.
        
        Args:
            mask: numpy array shape (255,255), giá trị 0 hoặc 255.
            src_pts: 4 điểm nguồn trong ảnh gốc (pixel coords):
                    [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
                    Nếu None, ví dụ mặc định dưới.
            dst_size: kích thước output (width, height).
        
        Returns:
            bev_mask: numpy array shape dst_size, giá trị 0 hoặc 255.
        """

        bev_mask = cv2.warpPerspective(mask, self.M, dst_size,
                                    flags=cv2.INTER_NEAREST)
        return bev_mask
    
    # @staticmethod
    def check_road(self, mask, look_ahead = 0.5):
        h, w = mask.shape
        y_look = int(h*look_ahead)
        xs = np.where(mask[y_look] == 1)[0]
        if xs.size < 2:
            return False
        return True

    def return_size_road(self, mask, look_ahead = 0.5):
        h, w = mask.shape
        y_look = int(h*look_ahead)
        xs = np.where(mask[y_look] == 1)[0]
        print(f"size of road {xs.size} with y_look {look_ahead}")
        return xs.size

    # @staticmethod
    def save_graph(self):
        error_indices = self.sto_integral
        # Giả sử đây là mảng chứa các chỉ số lỗi (Error Indices) của bạn
        # Ví dụ: lỗi giảm dần theo các lần lặp (epochs) trong machine learning
        # error_indices = np.array([1.5, 1.2, 0.9, 0.75, 0.6, 0.5, 0.45, 0.4, 0.38, 0.35])

        # Tạo mảng cho trục X (ví dụ: các bước, lần lặp, hoặc điểm dữ liệu)
        # Trục X sẽ có cùng số lượng phần tử với mảng lỗi, bắt đầu từ 1
        error_indices = np.array(error_indices)
        data_points = np.arange(1, len(error_indices) + 1)

        # --- Bắt đầu Vẽ Biểu Đồ ---
        plt.figure(figsize=(10, 6)) # Thiết lập kích thước biểu đồ

        # Vẽ biểu đồ đường
        plt.plot(data_points, 
                error_indices, 
                label='Chỉ số Lỗi (Error Index)',
                color='red', 
                linestyle='-', 
                marker='o',
                markersize=6,
                linewidth=2)

        # Thêm các thành phần biểu đồ
        plt.title('Chi so Integral', fontsize=16) 
        plt.xlabel('Bước/Lần lặp (Iteration/Step)', fontsize=12) 
        plt.ylabel('Chi so integral', fontsize=12)            

        # Hiển thị chú thích (legend), lưới và điều chỉnh trục
        plt.legend()                                    
        plt.grid(True, linestyle='--', alpha=0.6) # Thêm lưới với nét đứt
        plt.xticks(data_points) # Đảm bảo các mốc trên trục X trùng với các điểm dữ liệu

        # Đánh dấu điểm lỗi thấp nhất (tuỳ chọn)
        min_error = error_indices.min()
        min_index = np.argmin(error_indices)
        plt.axhline(min_error, color='green', linestyle=':', linewidth=1.5, label=f'Lỗi Thấp Nhất: {min_error:.2f}')
        plt.annotate(f'Min: {min_error:.2f}', 
                    (data_points[min_index], min_error), 
                    textcoords="offset points", 
                    xytext=(0,10), 
                    ha='center', 
                    color='green', 
                    fontweight='bold')

        # Hiển thị Biểu Đồ
        plt.savefig('bieu_do_integral.png')
        # plt.show() 
    #Old

    def compute_steering(self, mask, image, debug, extreme_turn = False, max_angle=25):
        look_ahead = self.look_ahead
        # mask = self.warp_mask_to_bev(mask, (320, 320))
        # cv2.imshow("Warped mask", mask)
        h, w = mask.shape
        center_img = w//2

        y_look = int(h*look_ahead)
        xL, xR = 0, 0

        xs = np.where(mask[y_look] == 1)[0]
        if xs.size < 2:
            # return 0, image
            flag = False
            i = self.look_ahead
            while i <= 0.6:
                i += 0.05
                ylook = int(h*i)
                lenx = np.where(mask[ylook] == 1)[0]
                if lenx.size >= 2:
                    flag = True
                    xL, xR = lenx[0], lenx[-1]
                    break
            if not flag:
                return 0, image
        else:
            xL, xR = xs[0], xs[-1]  
        center_mask = (xL + xR) // 2
        # if(xL <= 5):
        #     center_mask = xR - 40
        
        # # Chuẩn hóa error và derivative về [-1, 1]
        # e_norm = np.clip(error / center_img, -1, 1)
        # de = error - self.prev_error
        # de_norm = np.clip(de / center_img, -1, 1)

        # # Fuzzy điều chỉnh hệ số PID
        # Kp_s, Ki_s, Kd_s = self.fuzzy_rules(e_norm, de_norm)

        # Kp = self.kp_base * Kp_s
        # Ki = self.ki_base * Ki_s
        # Kd = self.kd_base * Kd_s

        #Tu code
        # # Sai số giữa tâm ảnh và tâm mask

        error = (center_mask - center_img) + self.offset
        # if self.check_road(mask, 0.395):
        if self.check_road(mask, 0.3975) or extreme_turn == True:
            print("\t\t\t\t\t PIDDDDDDDDDDD!")
            size_of_road = self.return_size_road(mask, 0.5)
            if size_of_road <= 500:
                if size_of_road >= 190:
                    error += 30
                    print("\t\t\t\t Đi bên phải!")
                # elif self.prev_angle > 22.5 and self.check_road(mask, 0.45) == False:
                #     print("\t Đang kéo!")
                #     error -= 25
            Kp = self.kp_base
            Ki = self.ki_base
            Kd = self.kd_base
            print(f"Kp {Kp}, Ki {Ki}, Kd {Kd}")
            self.integral = self.integral + (error * self.interval)
            # self.integral = np.clip(self.integral, -150, 150)
            self.sto_integral.append(self.integral)
            derivative = (error - self.prev_error) / self.interval
            output = (Kp * error) + (Ki * self.integral) + (Kd * derivative)
            self.prev_error = error
        else: 
            print("\t\t\t\t\t NORMALLLLLLLLLLLLl!")
            if self.check_road(mask, 0.49):
                xss = np.where(mask[int(h*0.49)] == 1)[0]
                xL, xR = xss[0], xss[-1]
                center_mask = (xL + xR) // 2
                output = (center_mask - center_img) + self.offset
            else:
                output = error
        output = math.atan((output)/(h - y_look)) * 100

        if debug:
            cv2.circle(image, (center_mask, y_look), 6, (255, 0, 0), -1)
            cv2.circle(image, (center_img, y_look), 6, (0, 0, 255), -1)
            cv2.line(image, (center_mask, y_look), (center_img, y_look), (0, 255, 0), 2)
            cv2.circle(image, (int(center_img + output), y_look), 6, (0, 255, 255), -1)

        # Giới hạn góc lái
        steering = np.clip(output, -max_angle, max_angle)
        steering = np.clip(steering, steering - 1.5, steering + 1.5)
        self.prev_angle = steering

        return steering, image

    #PID có dt

    # def compute_steering(self, mask, image, debug, max_angle=25, look_ahead=0.5):

    #     # ==== 1. Tính error (giữ nguyên phần tìm center_mask của bạn) ====
    #     h, w = mask.shape
    #     center_img = w // 2
    #     y_look = int(h * look_ahead)
    #     xs = np.where(mask[y_look] == 1)[0]

    #     if xs.size < 2:
    #         return 0, image

    #     xL, xR = xs[0], xs[-1]
    #     center_mask = (xL + xR) // 2
    #     error = center_mask - center_img   # Sai số ngang

    #     # ==== 2. Tính thời gian mẫu dt ====
    #     now = time.time()
    #     dt = now - self.prev_time
    #     self.prev_time = now

    #     # dt quá nhỏ hoặc quá lớn → gây nhiễu
    #     if dt < 0.01:      # tránh chia 0 khi FPS tăng đột ngột
    #         dt = 0.01
    #     if dt > 0.1:       # giới hạn dt max ~100ms (FPS ~10)
    #         dt = 0.1

    #     # ==== 3. Derivative có lọc (Low-pass) ====
    #     # derivative_raw = (e - e_prev) / dt
    #     derivative_raw = (error - self.prev_error) / dt

    #     # Lọc thông thấp (alpha 0.2 → mượt mạnh, alpha 0.4 → phản ứng nhanh hơn)
    #     alpha = 0.2
    #     self.derivative = alpha * derivative_raw + (1 - alpha) * self.derivative

    #     self.prev_error = error

    #     #test
    #     Ki = self.ki_base
    #     # PID
    #     self.integral += error
    #     # ==== 4. PD output ====
    #     Kp = self.kp_base
    #     Kd = self.kd_base

    #     print(f"Kp {Kp}, Ki {Ki}, Kd {Kd}")

    #     output = Kp * error + Kd * self.derivative + Ki * self.integral

    #     if debug:
    #         cv2.circle(image, (center_mask, y_look), 6, (255, 0, 0), -1)
    #         cv2.circle(image, (center_img, y_look), 6, (0, 0, 255), -1)
    #         cv2.line(image, (center_mask, y_look), (center_img, y_look), (0, 255, 0), 2)
    #         cv2.circle(image, (int(center_img + output), y_look), 6, (0, 255, 255), -1)

    #     # ==== 5. Giới hạn góc lái ====
    #     steering = np.clip(output, -max_angle, max_angle)

    #     return steering, image


    # def compute_steering(self, mask, image, debug, 
    #                  max_angle=25, 
    #                  Z_look=0.5,       # lookahead theo mét (0.5m)
    #                  alpha=0.15):       # smoothing cho derivative

    #     h, w = mask.shape
    #     cx = w / 2

    #     # ======== 1) Xác định hàng ảnh (v) theo Z_look ========
    #     # Nếu có intrinsics và pitch thì tính theo hình học
    #     if hasattr(self, 'fx') and self.fx and self.fy:
    #         # gamma = angle ray intersects ground
    #         gamma = math.atan(self.h / Z_look)
    #         phi = gamma - self.pitch_rad
    #         v_look = int(self.fy * phi + self.cy)
    #         v_look = np.clip(v_look, 0, h - 1)
    #     else:
    #         # fallback: dùng lookahead theo tỉ lệ ảnh như cũ
    #         print("\t\tfall back!")
    #         v_look = int(h * 0.5)   # lookahead 50% như bạn đang dùng

    #     # ======== 2) Tìm xL, xR tại hàng v_look ========
    #     xs = np.where(mask[v_look] == 1)[0]
    #     if xs.size < 2:
    #         return 0, image

    #     xL, xR = xs[0], xs[-1]
    #     center_u = (xL + xR) // 2

    #     # ======== 3) Áp offset do camera không thẳng ========
    #     # Nếu dùng pixel -> offset theo pixel
    #     # Nếu dùng metric -> offset theo mét
    #     # if hasattr(self, 'fx') and self.fx:
    #     #     # offset 20 px đổi sang mét
    #     #     offset_m = 20 * 0.001  # ~1.0–2.0 mm/pixel tuỳ v_look
    #     #                         # nếu có intrinsics thì chính xác hơn
    #     #     # sẽ áp dưới phần metric
    #     # else:
    #     #     # đang dùng pixel → offset pixel (giữ nguyên logic của bạn)
    #     #     center_u = center_u - 20

    #     if debug:
    #         cv2.circle(image, (int(center_u), v_look), 6, (255, 0, 0), -1)
    #         cv2.circle(image, (int(cx), v_look), 6, (0, 0, 255), -1)
    #         cv2.line(image, (int(center_u), v_look),
    #                 (int(cx), v_look), (0, 255, 0), 2)

    #     # ======== 4) Tính error: ưu tiên đơn vị mét nếu có intrinsics ========
    #     if hasattr(self, 'fx') and self.fx and self.fy:

    #         # ---- 4.1 tính phi & gamma cho pixel ở v_look ----
    #         phi = (v_look - self.cy) / self.fy
    #         gamma = phi + self.pitch_rad
    #         if gamma <= 1e-6:
    #             gamma = 1e-6

    #         # ---- 4.2 tính khoảng cách Z (m) tại lookahead này ----
    #         Z = self.h / math.tan(gamma)

    #         # ---- 4.3 lateral offset của pixel center_u ----
    #         X_center = (center_u - self.cx) / self.fx * Z

    #         # ---- 4.4 offset camera (1–2 cm) theo mét ----
    #         X_center -= 0.02   # offset = 2cm, tương đương ~20px tại tầm nhìn này

    #         # ---- error theo mét ----
    #         error = X_center  # (m)

    #     else:
    #         # ===== fallback: error normalized [-1, 1] =====
    #         error = (center_u - cx) / cx  # normalized error

    #     # ======== 5) Tính dt ổn định ========
    #     now = time.time()
    #     dt = now - self.prev_time
    #     self.prev_time = now

    #     if dt < 0.01: dt = 0.01
    #     if dt > 0.1:  dt = 0.1   # chống giật khi FPS drop

    #     # ======== 6) Derivative có lọc (low-pass) ========
    #     derivative_raw = (error - self.prev_error) / dt
    #     self.derivative = alpha * derivative_raw + (1 - alpha) * self.derivative
    #     self.prev_error = error

    #     # ======== 7) PD output ========
    #     output = self.kp_base * error + self.kd_base * self.derivative

    #     # ======== 8) Giới hạn góc ========
    #     steering = float(np.clip(output*100, -max_angle, max_angle))

    #     return steering, image