import numpy as np

class Speed:
    @staticmethod
    def compute_speed(angle_deg, v_max, v_min, brake_max=1.0):
        """
        Tính tốc độ và phanh phi tuyến dựa trên góc lái.
        
        angle_deg : góc lái hiện tại (âm hoặc dương), đơn vị độ
        v_min     : tốc độ nhỏ nhất khi cua gắt
        v_max     : tốc độ lớn nhất khi chạy thẳng
        brake_max : giá trị phanh tối đa (0–1 hoặc tuỳ bạn quy định)
        """

        # Giới hạn góc lái trong phạm vi [-25, 25]
        angle_clamped = max(min(angle_deg, 25), -25)

        # Chuẩn hoá góc về [0,1]
        alpha = abs(angle_clamped) / 25.0

        # Phi tuyến bậc hai
        nonlinear = alpha ** 2.0

        # Tính tốc độ theo phi tuyến
        speed = v_max - nonlinear * (v_max - v_min)

        # # Tính phanh phi tuyến (nếu cần)
        # brake = nonlinear * brake_max

        return speed
    # def compute_speed(steering_angle, base_speed=32, min_speed=30, max_angle=25):
    #     # Chuẩn hóa góc lái về khoảng [0, 1] dựa trên max_angle
    #     normalized_angle = abs(steering_angle) / max_angle  # max_angle = 30 độ
    #     normalized_angle = np.clip(normalized_angle, 0, 1)

    #     # Giảm tốc độ theo hàm mũ để phản ứng nhanh với góc lớn
    #     speed_reduction = (normalized_angle ** 2.0)  # Thử nghiệm với số mũ 1.5 hoặc 2
    #     speed = base_speed * (1 - 0.7 * speed_reduction)  # Giảm tối đa 60% tốc độ

    #     return int(max(speed, min_speed))

    @staticmethod
    def speed_plus(unity_speed, angle, base_speed = 32, min_speed = 30):
        def calculate_speed(speed_received, min_speed):
            if(speed_received < min_speed*0.75):
                return 100
            elif(speed_received < min_speed*0.9):
                return 150
            else:
                return 200

        if abs(angle) >= 15:
            base_speed = 25
            min_speed = 23
        if(unity_speed <= min_speed and abs(angle) <= 5.0):
            return int(min_speed + calculate_speed(unity_speed, min_speed))
        if(unity_speed >= base_speed):
            return int(-50)
        return int(base_speed)
    
    @staticmethod
    def return_speed(prev_fps = 30):
        minspeed, basespeed = 0, 0
        if(prev_fps > 25):
            minspeed = 13
            basespeed = 17
        elif(prev_fps > 10):
            minspeed = 13
            basespeed = 17
        else:
            minspeed = 13
            basespeed = 17
        return minspeed, basespeed