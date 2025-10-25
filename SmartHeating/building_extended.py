import numpy as np
import pandas as pd
import random

# ======= HẰNG SỐ HỆ THỐNG =======
R_IA = 0.5     # điện trở nhiệt giữa trong và ngoài nhà
C_I  = 5e7      # nhiệt dung trong nhà
A_w  = 0.001    # hệ số nhận bức xạ mặt trời
TIME_STEP_SIZE = 3600   # 1 giờ (s)
NUM_HOURS = 24
NUM_TIME_STEPS = NUM_HOURS

# ======= NGƯỠNG VÀ HÌNH PHẠT =======
T_MIN, T_MAX = 25, 28          # khoảng nhiệt độ thoải mái (°C)
COMFORT_PENALTY = 10           # hệ số phạt độ lệch nhiệt độ
PRICE_PENALTY   = 1            # hệ số phạt giá điện
NOMINAL_HEAT_PUMP_POWER = 5000 # W (5kW max)

# ======= THÔNG SỐ PIN =======
BATTERY_CAPACITY = 10_000      # 10 kWh
BATTERY_EFF = 0.95             # hiệu suất sạc/xả
BATTERY_DEGRADATION_COEFF = 0.001  # hệ số hao mòn pin


class BuildingExtended:
    """
    Môi trường mô phỏng tòa nhà có pin và heat pump.

    Hành động (action):
        - x_t ∈ [0, 1]: tỷ lệ công suất máy bơm nhiệt (Heat Pump)
        - e_t ∈ [-1, 1]: điều khiển pin (âm = xả, dương = sạc)

    Trạng thái (state):
        [T_in, T_out, Solar, Price, SOE, TOD]
        - T_in  : nhiệt độ trong nhà (°C)
        - T_out : nhiệt độ ngoài trời (°C)
        - Solar : cường độ bức xạ mặt trời (W/m²)
        - Price : giá điện tại thời điểm hiện tại (€/kWh)
        - SOE   : mức năng lượng pin (0..1)
        - TOD   : time-of-day (giờ trong ngày)
    """

    def __init__(self, T_out=None, Solar=None, prices=None, dynamic=True, eval=False):
        self.eval = eval
        self.dynamic = dynamic
        
        # Trạng thái khởi tạo
        self.T_in = 21.0     # nhiệt độ trong nhà ban đầu
        self.SOE = 0.5       # trạng thái sạc pin ban đầu (State of Energy)
        self.time = 0
        self.done = False

        # Dữ liệu môi trường bên ngoài
        self.T_out = T_out
        self.Solar = Solar
        self.prices = prices

        # Gán giá trị ban đầu
        self.total_steps = len(T_out) if T_out is not None else NUM_HOURS
        self.ambient_temperature = self.T_out[0]
        self.sun_power = self.Solar[0]
        self.price = self.prices[0]

    # =====================
    # Tính năng mô phỏng
    # =====================

    def heat_pump_power(self, phi_e):
        """Tính công suất nhiệt từ công suất điện (hiệu suất phụ thuộc T_out)."""
        return phi_e * (0.0606 * self.ambient_temperature + 2.612)

    def step(self, action):
        """
        Thực hiện một bước mô phỏng.
        action = [x_t, e_t]
        Trả về: (state, reward, done)
        """
        x_t = np.clip(action[0], 0.0, 1.0)
        e_t = np.clip(action[1], -1.0, 1.0)

        if self.T_in >= T_MAX:
            x_t = 0.0

        # --- Máy bơm nhiệt ---
        phi_e = NOMINAL_HEAT_PUMP_POWER * x_t      # công suất điện tiêu thụ
        phi_heat = self.heat_pump_power(phi_e)     # công suất nhiệt sinh ra

        # --- Cập nhật nhiệt độ trong nhà ---
        delta_T = (1/(R_IA*C_I))*(self.ambient_temperature - self.T_in) \
                  + phi_heat/C_I + A_w*self.sun_power/C_I
        self.T_in += delta_T * TIME_STEP_SIZE

        # --- Cập nhật trạng thái pin ---
        energy_change = e_t * BATTERY_CAPACITY * BATTERY_EFF / NUM_HOURS  # Wh mỗi giờ
        self.SOE = np.clip(self.SOE + energy_change / BATTERY_CAPACITY, 0, 1)

        # --- Tính thưởng (reward) ---
        reward = self.reward(x_t, e_t)

        # --- Cập nhật thời gian và dữ liệu ---
        self.time += 1

        if self.dynamic:
            # nếu còn trong phạm vi dữ liệu, cập nhật theo chỉ số self.time
            if self.time < self.total_steps:
                self.ambient_temperature = self.T_out[self.time]
                self.sun_power = self.Solar[self.time]
                self.price = self.prices[self.time]
            else:
                # khi vượt quá dữ liệu, giữ nguyên giá trị cuối cùng (hoặc set done)
                self.ambient_temperature = self.T_out[-1]
                self.sun_power = self.Solar[-1]
                self.price = self.prices[-1]

        if self.time >= self.total_steps:
            self.done = True


        TOD = self.time % 24

        # --- Trạng thái mới ---
        state = [self.T_in, self.ambient_temperature, 
                 self.sun_power, self.price, self.SOE, TOD]

        return state, reward, self.done

    def reward(self, x_t, e_t):
        """Tính toán phần thưởng (reward) dựa trên comfort, chi phí điện, hao mòn pin."""

        # Phạt comfort
        penalty = np.maximum(0, self.T_in - T_MAX) + np.maximum(0, T_MIN - self.T_in)
        penalty *= COMFORT_PENALTY

        # Chi phí điện
        cost = x_t * PRICE_PENALTY * NOMINAL_HEAT_PUMP_POWER / 1000 \
               * self.price * TIME_STEP_SIZE / 3600

        # Hao mòn pin
        battery_penalty = np.abs(e_t) * BATTERY_DEGRADATION_COEFF * TIME_STEP_SIZE

        return -cost - penalty - battery_penalty

    def reset(self):
        """Đặt lại môi trường."""
        self.T_in = 21.0
        self.SOE = 0.5
        self.time = 0
        self.done = False

        self.ambient_temperature = self.T_out[0]
        self.sun_power = self.Solar[0]
        self.price = self.prices[0]

        TOD = self.time % 24
        return [self.T_in, self.ambient_temperature, 
                self.sun_power, self.price, self.SOE, TOD]
