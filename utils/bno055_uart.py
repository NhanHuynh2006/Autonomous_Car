import struct
import time
import serial

class BNO055_UART:
    def __init__(self, uart, timeout=0.1):
        self.uart = uart
        self.timeout = timeout

    # Gửi lệnh & nhận phản hồi từ BNO055
    def _send_cmd(self, reg, length):
        cmd = bytes([0xAA, 0x01, reg, length])
        self.uart.reset_input_buffer()
        self.uart.write(cmd)

        start = time.time()
        while self.uart.in_waiting < (length + 2):
            if time.time() - start > self.timeout:
                return None

        data = self.uart.read(self.uart.in_waiting)
        if len(data) < length + 2 or data[0] != 0xBB:
            return None

        return data[2:2+length]

    # Đọc vector (magnetic, accel, gyro)
    def read_vector(self, reg):
        raw = self._send_cmd(reg, 6)
        if raw is None:
            return None
        return struct.unpack("<hhh", raw)

    # Magnetic field (microTesla)
    def magnetic(self):
        return self.read_vector(0x0E)

    # Euler angles (heading, roll, pitch)
    def euler(self):
        raw = self._send_cmd(0x1A, 6)
        if raw is None:
            return None
        h, r, p = struct.unpack("<hhh", raw)
        return h / 16.0, r / 16.0, p / 16.0

    # Set operating mode
    def set_mode(self, mode):
        # Command: Write register 0x3D (operation mode)
        self.uart.write(bytes([0xAA, 0x00, 0x3D, 0x01, mode]))
        time.sleep(0.1)

# ---- REGISTER DEFINITIONS ----
BNO055_ACCEL_DATA_X_LSB_ADDR = 0x08
BNO055_EULER_H_LSB_ADDR      = 0x1A

class BridgeProcessor:
    # def __init__(self):
    #     # --- CẤU HÌNH NGƯỠNG (Cần tinh chỉnh thực tế) ---
    #     self.PITCH_UP_THRESH = 10.0   # Độ: > 10 độ là đang lên dốc
    #     self.PITCH_DOWN_THRESH = -9.5 # Độ: < -10 độ là đang xuống dốc
    #     self.PITCH_LEVEL = 5.0      # Độ: Về khoảng -4 đến 4 coi như đường bằng
        
    #     # Hệ số lọc nhiễu (0 < alpha < 1). 0.1: lọc mạnh/trễ cao, 0.5: lọc yếu/nhạy
    #     self.ALPHA = 0.25
        
    #     # Biến nội bộ
    #     self.filtered_pitch = 0.0
    #     self.state = "NORMAL" # Các trạng thái: NORMAL, UP, TOP, DOWN

    # def update(self, raw_pitch):
    #     """
    #     Hàm này cần được gọi liên tục trong vòng lặp chính.
    #     Input: raw_pitch (góc pitch thô từ cảm biến)
    #     Output: Dictionary chứa thông tin điều khiển
    #     """
        
    #     # 1. Lọc nhiễu (Low Pass Filter - Exponential Moving Average)
    #     # Giúp đường tín hiệu mượt hơn, tránh xe rung làm code nhảy trạng thái sai
    #     self.filtered_pitch = (self.ALPHA * raw_pitch) + ((1.0 - self.ALPHA) * self.filtered_pitch)

    #     # 2. Máy trạng thái (State Machine)
    #     if self.state == "NORMAL":
    #         # Nếu ngóc đầu lên quá ngưỡng -> Chuyển sang LÊN DỐC
    #         if self.filtered_pitch > self.PITCH_UP_THRESH:
    #             self.state = "UP"

    #     elif self.state == "UP":
    #         # Đang lên dốc mà góc giảm về gần 0 -> Đã LÊN ĐỈNH CẦU
    #         if self.filtered_pitch < self.PITCH_LEVEL:
    #             self.state = "TOP"

    #     elif self.state == "TOP":
    #         # Đang trên đỉnh mà chúi đầu xuống quá ngưỡng -> Chuyển sang XUỐNG DỐC
    #         if self.filtered_pitch < self.PITCH_DOWN_THRESH:
    #             self.state = "DOWN"
                
    #     elif self.state == "DOWN":
    #         # Đang xuống dốc mà góc tăng về gần 0 -> Đã XUỐNG ĐẤT (Về Normal)
    #         if self.filtered_pitch > -self.PITCH_LEVEL:
    #             self.state = "NORMAL"

    #     # 3. Trả về giá trị điều khiển
    #     return self._get_control_values()

    def __init__(self):
        # --- CẤU HÌNH NGƯỠNG (Cần tinh chỉnh thực tế) ---
        self.PITCH_UP_THRESH = 10.0   # Độ: > 10 độ là đang lên dốc
        self.PITCH_DOWN_THRESH = -10.0 # Độ: < -10 độ là đang xuống dốc
        self.PITCH_LEVEL = 5.0      # Độ: Về khoảng -4 đến 4 coi như đường bằng
        
        # Hệ số lọc nhiễu (0 < alpha < 1). 0.1: lọc mạnh/trễ cao, 0.5: lọc yếu/nhạy
        self.ALPHA = 0.4
        
        # Biến nội bộ
        self.filtered_pitch = 0.0
        self.prev_pitch = 0.0
        self.first_update = False
        self.state = "NORMAL" # Các trạng thái: NORMAL, UP, TOP, DOWN

    def update(self, raw_pitch):
        """
        Hàm này cần được gọi liên tục trong vòng lặp chính.
        Input: raw_pitch (góc pitch thô từ cảm biến)
        Output: Dictionary chứa thông tin điều khiển
        """
        
        # 1. Lọc nhiễu (Low Pass Filter - Exponential Moving Average)
        # Giúp đường tín hiệu mượt hơn, tránh xe rung làm code nhảy trạng thái sai
        self.filtered_pitch = (self.ALPHA * raw_pitch) + ((1.0 - self.ALPHA) * self.filtered_pitch)

        if self.first_update == False:
            self.prev_pitch = self.filtered_pitch
            self.first_update = True

        # 2. Máy trạng thái (State Machine)
        if self.state == "NORMAL":
            # Nếu ngóc đầu lên quá ngưỡng -> Chuyển sang LÊN DỐC
            if self.filtered_pitch >= self.prev_pitch + self.PITCH_UP_THRESH:
                self.state = "UP"

        elif self.state == "UP":
            # Đang lên dốc mà góc giảm về gần 0 -> Đã LÊN ĐỈNH CẦU
            if self.filtered_pitch <= self.prev_pitch + self.PITCH_LEVEL:
                self.prev_pitch = self.filtered_pitch
                self.state = "TOP"

        elif self.state == "TOP":
            # Đang trên đỉnh mà chúi đầu xuống quá ngưỡng -> Chuyển sang XUỐNG DỐC
            if self.filtered_pitch <= self.prev_pitch + self.PITCH_DOWN_THRESH:
                self.state = "DOWN"
                
        elif self.state == "DOWN":
            # Đang xuống dốc mà góc tăng về gần 0 -> Đã XUỐNG ĐẤT (Về Normal)
            if self.filtered_pitch >= self.prev_pitch + -self.PITCH_LEVEL:
                self.state = "NORMAL"

        # 3. Trả về giá trị điều khiển
        return self._get_control_values()

    def update_state(self, state):
        self.state = state

    def _get_control_values(self):
        """Ánh xạ trạng thái sang thông số xe"""
        result = {
            "state": self.state,
            "pitch_filtered": round(self.filtered_pitch, 2),
            "speed_coeff": 1.0, # Hệ số nhân với tốc độ cơ bản
            "roi_offset": 0     # Dời vùng xử lý ảnh (pixel)
        }

        if self.state == "NORMAL":
            result["speed_coeff"] = 1.0
            result["roi_offset"] = 0
            
        elif self.state == "UP":
            result["speed_coeff"] = 1.5  # Tăng 40% ga để leo dốc
            result["roi_offset"] = 30    # Nhìn cao hơn (dời ROI lên trên)
            
        elif self.state == "TOP":
            result["speed_coeff"] = 0.9  # Giảm nhẹ ga trên đỉnh
            result["roi_offset"] = 0     # Nhìn bình thường
            
        elif self.state == "DOWN":
            result["speed_coeff"] = 0.0  # Cắt ga hoặc phanh (số 0 hoặc số âm tùy driver)
            result["roi_offset"] = -40   # Nhìn thấp xuống sát mũi xe
            
        return result

class BNO055Compass:
    def __init__(self, baudrate=115200, timeout=0.1):
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None
        self.sensor = None
        self.connect()
        # time.sleep(2.0)

    def connect(self):
        # Cấu hình cứng cổng Serial như bạn yêu cầu
        port = "/dev/ttyS4"
        
        try:
            self.ser = serial.Serial(port, baudrate=self.baudrate, timeout=self.timeout)
            self.sensor = BNO055_UART(self.ser)

            # Reset buffer để tránh dữ liệu rác
            self.ser.reset_input_buffer()
            
            # Set NDOF Mode (Mode 9 trục - Fusion)
            # Cần delay một chút sau khi mở cổng trước khi gửi lệnh
            time.sleep(0.1)
            self.sensor.set_mode(0x0C) 
            
            # Đợi sensor ổn định sau khi chuyển mode (rất quan trọng)
            time.sleep(0.8)

            print(f"📡 Connected to IMU on {port}")
        except Exception as e:
            print(f"❌ Connection Error: {e}")

    def _read_vector(self, reg_addr, count):
        """
        Hàm đọc raw data từ thanh ghi qua UART
        Protocol: 0xAA | 0x01 | RegAddr | Length
        """
        if self.ser is None: return None
        
        try:
            # Xóa buffer cũ
            self.ser.reset_input_buffer()
            
            # Gửi lệnh đọc
            # 0xAA: Start byte, 0x01: Read, reg_addr: địa chỉ, count: số byte
            cmd = bytes([0xAA, 0x01, reg_addr, count])
            self.ser.write(cmd)

            # Đợi phản hồi (Header + Length + Data) -> 2 header bytes + data bytes
            # Header response: 0xBB | Length
            expected_len = 2 + count
            
            # Đọc dữ liệu (có timeout set ở self.ser)
            resp = self.ser.read(expected_len)

            # Kiểm tra tính hợp lệ (Byte đầu phải là 0xBB và độ dài đủ)
            if len(resp) == expected_len and resp[0] == 0xBB:
                return resp[2:] # Bỏ 2 byte đầu, lấy data
            
        except Exception as e:
            print(f"Read Error: {e}")
        
        return None

    def get_acceleration(self):
        """
        Đọc gia tốc (m/s^2). Scale 1m/s^2 = 100 LSB
        """
        data = self._read_vector(BNO055_ACCEL_DATA_X_LSB_ADDR, 6)
        if data:
            # Unpack 3 số nguyên 16-bit có dấu (signed short)
            x, y, z = struct.unpack('<hhh', data)
            # Chia 100.0 để ra m/s^2
            return (x / 100.0, y / 100.0, z / 100.0)
        return None

    def get_euler_angles(self):
        """
        Đọc góc Euler (Heading, Roll, Pitch). Scale 1 Degree = 16 LSB
        """
        data = self._read_vector(BNO055_EULER_H_LSB_ADDR, 6)
        if data:
            # Unpack 3 số nguyên 16-bit có dấu
            h, r, p = struct.unpack('<hhh', data)
            # Chia 16.0 để ra độ (degree)
            heading = h / 16.0
            roll    = r / 16.0
            pitch   = p / 16.0
            return (heading, roll, pitch)
        return None

if __name__ == "__main__":
    imu = BNO055Compass()
    bridge_proc = BridgeProcessor() # <--- Khởi tạo bộ xử lý cầu
    
    print("📡 Bắt đầu chạy xe...")

    try:
        while True:
            # 1. Đọc dữ liệu cảm biến
            euler = imu.get_euler_angles()

            if euler:
                heading, roll, pitch = euler
                
                # Lưu ý: Kiểm tra chiều lắp cảm biến của bạn!
                # Nếu ngóc đầu lên mà pitch bị âm, hãy đổi dấu: pitch = -pitch
                
                # 2. Đưa vào bộ xử lý cầu
                control_data = bridge_proc.update(pitch)
                
                # 3. Lấy kết quả để điều khiển
                state = control_data["state"]
                speed_k = control_data["speed_coeff"]
                roi_adj = control_data["roi_offset"]
                f_pitch = control_data["pitch_filtered"]

                # --- ĐIỀU KHIỂN XE CỦA BẠN ---
                # Ví dụ: set_motor_speed(BASE_SPEED * speed_k)
                # Ví dụ: set_camera_roi(DEFAULT_ROI_Y + roi_adj)

                # In debug gọn gàng
                print(f"State: {state:<7} | Pitch: {pitch:5.1f}° -> {f_pitch:5.1f}° | Speed x{speed_k} | ROI {roi_adj:+d}")
            
            else:
                print("⚠️ Sensor read failed")

            # Tốc độ vòng lặp (quan trọng cho bộ lọc)
            # Xe chạy nhanh nên để sleep thấp (ví dụ 0.02s = 50Hz)
            time.sleep(0.02) 

    except KeyboardInterrupt:
        print("\nDừng chương trình.")