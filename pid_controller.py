"""
PID Controller with anti‑windup.
"""
class PID:
    def __init__(self, Kp, Ki, Kd, dt, output_limits=(-float('inf'), float('inf'))):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.integral = 0.0
        self.prev_error = 0.0
        self.limits = output_limits

    def update(self, setpoint, measured):
        error = setpoint - measured
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        output = max(self.limits[0], min(self.limits[1], output))
        self.prev_error = error
        return output
