import RTIMU
import math
import time

class BNO055:
    def __init__(self):
        # Load RTIMU settings file (RTIMULib.ini)
        self.settings = RTIMU.Settings("RTIMULib")
        self.imu = RTIMU.RTIMU(self.settings)

        if not self.imu.IMUInit():
            raise RuntimeError("Không thể khởi tạo IMU")

        # Enable sensors
        self.imu.setSlerpPower(0.02)
        self.imu.setAccelEnable(True)
        self.imu.setGyroEnable(True)
        self.imu.setCompassEnable(True)

        print("BNO055 initialized (RTIMU mode)")

    # Read Euler angles: yaw (Z), pitch (Y), roll (X)
    def read_euler(self):
        if self.imu.IMURead():
            data = self.imu.getIMUData()
            fusion_pose = data["fusionPose"]  # (roll, pitch, yaw) in radians

            roll = math.degrees(fusion_pose[0])
            pitch = math.degrees(fusion_pose[1])
            yaw = math.degrees(fusion_pose[2])

            return yaw, pitch, roll

        return None, None, None

    # Optional: Degree turning logic
    # def compute_delta_yaw(self, initial_yaw):
    #     yaw, _, _ = self.read_euler()
    #     if yaw is None:
    #         return 0

    #     delta = yaw - initial_yaw

    #     # Normalize angle
    #     if delta < -180:
    #         delta += 360
    #     elif delta > 180:
    #         delta -= 360

    #     return delta


if __name__ == "__main__":
    imu = BNO055()

    print("Reading yaw/pitch/roll...")
    time.sleep(1)

    while True:
        yaw, pitch, roll = imu.read_euler()

        print(f"Yaw: {yaw:.2f}°, Pitch: {pitch:.2f}°, Roll: {roll:.2f}°")
        time.sleep(0.01)
