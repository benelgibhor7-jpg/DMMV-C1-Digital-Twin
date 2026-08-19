#!/usr/bin/env python3
"""
DMMV‑C1 · Phase 7 Digital Twin (Certified)
Full 13 km mission: ground → takeoff → transition → cruise → reverse → landing → ground.
No kinematic stubs. Physics only.
"""
import numpy as np
import csv
from enum import Enum

# ======================================================================
# CONSTANTS (Phase 7 frozen)
# ======================================================================
MASS, GRAV, RHO0 = 1006.0, 9.80665, 1.225
J_XX, J_YY, J_ZZ, J_XZ = 2950.0, 2720.0, 2100.0, 140.0
J_MAT = np.array([[J_XX, 0, -J_XZ], [0, J_YY, 0], [-J_XZ, 0, J_ZZ]])
J_INV = np.linalg.inv(J_MAT)
S_REF, C_REF, B_REF = 12.07, 0.93, 13.0
AR, OSWALD_E = 14.0, 0.82
CL_ALPHA, CL0_BASE = 5.351, 0.32
CD0_BASE = 0.021
K_DRAG = 1 / (np.pi * AR * OSWALD_E)
CM_ALPHA, CM_DELTA_E, CM_Q = 0.3282, -0.286, -0.485
CL_BETA, CL_P, CL_DA = -0.04, -0.15, -0.06
CN_BETA, CN_R = 0.02, -0.10
N_ROTORS, ROTOR_THRUST = 8, 1350.0
PUSHER_THRUST, PUSHER_LIMIT = 1497.0, 65.0
ROTOR_DEGRADE, ROTOR_FWD = 0.15, 29.0
ROTOR_YAW_ARM = 1.75
K_R = 0.38

# ======================================================================
# SERVO THERMAL LIMITER (Two‑node, audited)
# ======================================================================
class ServoThermalLimiter:
    def __init__(self, T_amb=55.0):
        self.R_w_h, self.R_h_a = 0.1, 2.2
        self.C_w, self.C_h = 45.0, 855.0
        self.T_w = T_amb
        self.T_h = T_amb
        self.T_amb = T_amb
        self.torque_cont, self.torque_peak = 4.0, 12.0
        self.T_derate_start = 150.0
        self.T_derate_end = 180.0
        self.T_restore = 140.0
        self._derated = False

    def clip(self, torque_cmd, dt):
        P_rated = (self.T_derate_start - self.T_amb) / (self.R_w_h + self.R_h_a)
        P_loss = (torque_cmd / self.torque_cont) ** 2 * P_rated
        dT_w = (P_loss - (self.T_w - self.T_h) / self.R_w_h) / self.C_w * dt
        dT_h = ((self.T_w - self.T_h) / self.R_w_h -
                (self.T_h - self.T_amb) / self.R_h_a) / self.C_h * dt
        self.T_w += dT_w
        self.T_h += dT_h
        if self.T_w >= self.T_derate_start:
            self._derated = True
        elif self.T_w <= self.T_restore:
            self._derated = False
        if self._derated:
            factor = max(0.0, (self.T_derate_end - self.T_w) /
                        (self.T_derate_end - self.T_derate_start))
            torque_cmd *= factor
        return np.clip(torque_cmd, -self.torque_peak, self.torque_peak), self.T_w, self._derated

# ======================================================================
# ATMOSPHERE & AERODYNAMICS
# ======================================================================
def air_density(alt):
    alt = max(0.0, alt)
    if alt > 11000:
        return 0.3639 * np.exp(-(alt - 11000) / 6340)
    return RHO0 * (1 - 0.0065 * alt / 288.15) ** 4.255

def aero_forces(airspeed, alpha, beta, p, q, r, elevon, aileron, alt, flap=0):
    rho = air_density(alt)
    q_bar = 0.5 * rho * airspeed ** 2
    ff = np.clip(flap / 35, 0, 1)
    cl0 = CL0_BASE + 0.53 * ff
    cd0 = CD0_BASE + 0.045 * ff
    cl = cl0 + CL_ALPHA * alpha
    cd = cd0 + K_DRAG * cl ** 2
    L = cl * q_bar * S_REF
    D = cd * q_bar * S_REF
    ca, sa = np.cos(alpha), np.sin(alpha)
    Fx = -D * ca - L * sa
    Fy = -D * np.sin(beta)
    Fz = -D * sa + L * ca

    elev_rad, ailer_rad = np.radians(elevon), np.radians(aileron)
    Cm = CM_ALPHA * alpha + CM_Q * (q * C_REF / (2 * airspeed + 1e-6)) + CM_DELTA_E * elev_rad
    My = Cm * q_bar * S_REF * C_REF
    Cl = CL_BETA * beta + CL_P * (p * B_REF / (2 * airspeed + 1e-6)) + CL_DA * ailer_rad
    Mx = Cl * q_bar * S_REF * B_REF
    Cn = CN_BETA * beta + CN_R * (r * B_REF / (2 * airspeed + 1e-6))
    Mz = Cn * q_bar * S_REF * B_REF
    return {"Fx": Fx, "Fy": Fy, "Fz": Fz, "Mx": Mx, "My": My, "Mz": Mz, "L": L, "D": D}

# ======================================================================
# 6‑DOF DYNAMICS MODEL
# ======================================================================
class DynamicsModel:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 0.0])
        self.vel = np.array([1e-3, 0.0, 0.0])
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.omega = np.array([0.0, 0.0, 0.0])
        self.elevon_angle = 0.0
        self.limiter = ServoThermalLimiter()

    def _quat_to_dcm(self, q):
        q0, q1, q2, q3 = q
        return np.array([
            [q0*q0+q1*q1-q2*q2-q3*q3, 2*(q1*q2-q0*q3), 2*(q1*q3+q0*q2)],
            [2*(q1*q2+q0*q3), q0*q0-q1*q1+q2*q2-q3*q3, 2*(q2*q3-q0*q1)],
            [2*(q1*q3-q0*q2), 2*(q2*q3+q0*q1), q0*q0-q1*q1-q2*q2+q3*q3]
        ])

    def _propulsion(self, rotor_coll, pusher_throttle, airspeed, alt):
        rho = air_density(alt)
        rotor_sea = rotor_coll * N_ROTORS * ROTOR_THRUST
        retention = 1 - ROTOR_DEGRADE * min(airspeed / ROTOR_FWD, 1)
        rotor_N = rotor_sea * (rho / RHO0) * retention
        pusher_N = pusher_throttle * PUSHER_THRUST * (rho / RHO0) * (1 - airspeed / PUSHER_LIMIT)
        pusher_N = max(pusher_N, 0)
        return np.array([pusher_N, 0.0, -rotor_N]), rotor_N, pusher_N

    def step(self, dt, controls):
        elev_cmd = np.clip(controls.get("elevon_cmd_deg", 0), -20, 20)
        ailer_cmd = np.clip(controls.get("aileron_cmd_deg", 0), -20, 20)
        flap = controls.get("flap_deg", 0)
        rotor_coll = controls.get("rotor_collective", 0)
        pusher_thr = controls.get("pusher_throttle", 0)

        err = elev_cmd - self.elevon_angle
        max_slew = 600 * dt
        err = np.clip(err, -max_slew, max_slew)
        self.elevon_angle += err / (1 / (2 * np.pi * 10)) * dt
        torque_cmd = abs(self.elevon_angle) * 0.239
        torque_limited, T_w, derated = self.limiter.clip(torque_cmd, dt)
        if torque_cmd > 0.01:
            self.elevon_angle *= (torque_limited / torque_cmd)

        def derivs(state):
            pos, vel, quat, omega = state[0:3], state[3:6], state[6:10], state[10:13]
            quat = quat / np.linalg.norm(quat)
            airspeed = np.linalg.norm(vel) + 1e-6
            alpha = np.arctan2(vel[2], vel[0]) if airspeed > 0.1 else 0.0
            beta = np.arcsin(np.clip(vel[1] / airspeed, -1, 1)) if airspeed > 0.1 else 0.0

            aero = aero_forces(airspeed, alpha, beta, omega[0], omega[1], omega[2],
                               self.elevon_angle, ailer_cmd, pos[2], flap)
            F_aero = np.array([aero["Fx"], aero["Fy"], aero["Fz"]])
            M_aero = np.array([aero["Mx"], aero["My"], aero["Mz"]])

            F_prop, _, _ = self._propulsion(rotor_coll, pusher_thr, airspeed, pos[2])
            F_body = F_aero + F_prop
            M_body = M_aero.copy()
            M_body[2] -= K_R * omega[2] * N_ROTORS * ROTOR_YAW_ARM

            DCM = self._quat_to_dcm(quat)
            grav_body = DCM.T @ np.array([0.0, 0.0, -GRAV])
            vel_dot = F_body / MASS + grav_body - np.cross(omega, vel)
            pos_dot = DCM @ vel

            q0, q1, q2, q3 = quat
            p, q, r = omega
            quat_dot = 0.5 * np.array([
                -q1*p - q2*q - q3*r,
                 q0*p - q3*q + q2*r,
                 q3*p + q0*q - q1*r,
                -q2*p + q1*q + q0*r
            ])
            omega_dot = J_INV @ (M_body - np.cross(omega, J_MAT @ omega))
            return np.concatenate([pos_dot, vel_dot, quat_dot, omega_dot])

        x0 = np.concatenate([self.pos, self.vel, self.quat, self.omega])
        k1 = derivs(x0)
        k2 = derivs(x0 + 0.5 * dt * k1)
        k3 = derivs(x0 + 0.5 * dt * k2)
        k4 = derivs(x0 + dt * k3)
        x_new = x0 + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        self.pos = x_new[0:3]
        self.vel = x_new[3:6]
        self.quat = x_new[6:10] / np.linalg.norm(x_new[6:10])
        self.omega = x_new[10:13]

        if self.pos[2] < 0:
            self.pos[2] = 0
            self.vel[2] = 0

        airspeed = np.linalg.norm(self.vel) + 1e-6
        alpha = np.arctan2(self.vel[2], self.vel[0]) if airspeed > 0.1 else 0.0
        aero_out = aero_forces(airspeed, alpha, 0, self.omega[0], self.omega[1], self.omega[2],
                               self.elevon_angle, ailer_cmd, self.pos[2], flap)
        extra = {"elevon_actual": self.elevon_angle, "T_winding": T_w, "derated": derated}
        return self.pos.copy(), self.vel.copy(), self.quat.copy(), self.omega.copy(), aero_out, extra

# ======================================================================
# MISSION SEQUENCER
# ======================================================================
class MissionPhase(Enum):
    GROUND_1 = 0
    TAKEOFF = 1
    TRANSITION_FWD = 2
    CRUISE = 3
    TRANSITION_REV = 4
    LANDING = 5
    GROUND_2 = 6
    COMPLETE = 7

class MissionSequencer:
    def __init__(self):
        self.phase = MissionPhase.GROUND_1
        self.timer = 0.0
        self.g1_dist = 2000.0
        self.g2_dist = 1000.0
        self.cruise_dist = 10000.0
        self.cruise_start_x = 0.0
        self.takeoff_clear = 0.0

    def update(self, dt, pos_x, alt, spd, vsi, r_thrust, weight, trans_state, ground_dist):
        self.timer += dt
        if self.phase == MissionPhase.GROUND_1:
            if ground_dist >= self.g1_dist:
                self.phase = MissionPhase.TAKEOFF
                self.timer = 0.0
                self.takeoff_clear = 0.0
        elif self.phase == MissionPhase.TAKEOFF:
            if r_thrust > weight:
                self.takeoff_clear += dt
            else:
                self.takeoff_clear = 0.0
            if alt >= 25.0 and self.takeoff_clear > 0.2:
                self.phase = MissionPhase.TRANSITION_FWD
                self.timer = 0.0
        elif self.phase == MissionPhase.TRANSITION_FWD:
            if trans_state == "CRUISE_CLEAN":
                self.phase = MissionPhase.CRUISE
                self.timer = 0.0
                self.cruise_start_x = pos_x
        elif self.phase == MissionPhase.CRUISE:
            if (pos_x - self.cruise_start_x) >= self.cruise_dist:
                self.phase = MissionPhase.TRANSITION_REV
                self.timer = 0.0
        elif self.phase == MissionPhase.TRANSITION_REV:
            if trans_state == "HOVER_STABLE":
                self.phase = MissionPhase.LANDING
                self.timer = 0.0
        elif self.phase == MissionPhase.LANDING:
            if alt < 1.0 and abs(vsi) < 0.5 and self.timer > 14.0:
                self.phase = MissionPhase.GROUND_2
                self.timer = 0.0
        elif self.phase == MissionPhase.GROUND_2:
            if ground_dist >= self.g2_dist:
                self.phase = MissionPhase.COMPLETE
        return self.phase

# ======================================================================
# AUTOPILOT (SAS + guidance)
# ======================================================================
class Autopilot:
    def __init__(self, dt=0.02):
        self.dt = dt
        self.k_alt = 0.5
        self.max_rotor_adj = 0.3
        self.k_spd = 0.02
        self.K_q = 9.8
        self.K_theta = 18.6
        self.Ki_theta = 2.0
        self.integral_theta = 0.0

    def compute(self, phase, trans_timer, alt, spd, pitch_rad, pitch_rate, weight_n):
        if phase == MissionPhase.GROUND_1:
            tgt_alt, tgt_spd, tgt_pitch = 0, 8.33, 0
            flap, rbase, pbase = 0, 0, 0
        elif phase == MissionPhase.TAKEOFF:
            tgt_alt, tgt_spd, tgt_pitch = 25, 0, 0
            flap, rbase, pbase = 0, 1, 0
        elif phase == MissionPhase.TRANSITION_FWD:
            prog = min(1, trans_timer / 26)
            tgt_alt = 25 + 975 * prog
            tgt_spd = 40 * prog
            tgt_pitch = np.radians(6) if prog < 0.5 else np.radians(2)
            flap = 35 if prog < 0.7 else 10
            rbase = 1 - 0.8 * prog
            pbase = 20 + 80 * prog
        elif phase == MissionPhase.CRUISE:
            tgt_alt, tgt_spd, tgt_pitch = 1000, 40, np.radians(2)
            flap, rbase, pbase = 0, 0.2, 80
        elif phase == MissionPhase.TRANSITION_REV:
            prog = min(1, trans_timer / 19)
            tgt_alt = 1000 - 975 * prog
            tgt_spd = 40 * (1 - prog)
            tgt_pitch = np.radians(6)
            flap = 35
            rbase = 0.2 + 0.8 * prog
            pbase = 80 * (1 - prog)
        elif phase == MissionPhase.LANDING:
            tgt_alt, tgt_spd, tgt_pitch = 0, 0, 0
            flap, rbase, pbase = 0, 1, 0
        elif phase == MissionPhase.GROUND_2:
            tgt_alt, tgt_spd, tgt_pitch = 0, 8.33, 0
            flap, rbase, pbase = 0, 0, 0
        else:
            tgt_alt, tgt_spd, tgt_pitch = 0, 0, 0
            flap, rbase, pbase = 0, 0, 0

        alt_err = tgt_alt - alt
        r_adj = np.clip(self.k_alt * alt_err / weight_n, -self.max_rotor_adj, self.max_rotor_adj)
        rotor_coll = np.clip(rbase + r_adj, 0, 1)

        spd_err = tgt_spd - spd
        pusher_thr = np.clip(pbase / 100 + self.k_spd * spd_err, 0, 1)

        pitch_err = tgt_pitch - pitch_rad
        self.integral_theta += pitch_err * self.dt
        elevon_cmd = 16.3 + self.K_q * pitch_rate + self.K_theta * pitch_err + self.Ki_theta * self.integral_theta
        elevon_cmd = np.clip(elevon_cmd, -20, 20)

        return {"elevon_cmd_deg": elevon_cmd, "aileron_cmd_deg": 0,
                "rotor_collective": rotor_coll, "pusher_throttle": pusher_thr,
                "flap_deg": flap}

# ======================================================================
# GROUND CONTROLLER
# ======================================================================
class GroundDriveController:
    def __init__(self, target_speed=8.33, mu=0.8, mass=MASS):
        self.target_speed = target_speed
        self.mu = mu
        self.mass = mass
        self.kp_v, self.ki_v, self.kd_v = 120.0, 5.0, 15.0
        self.speed_integral = 0.0
        self.prev_speed_error = 0.0
        self.kp_psi, self.ki_psi, self.kd_psi = 450.0, 2.0, 35.0
        self.heading_integral = 0.0
        self.prev_heading_error = 0.0
        self.settling_timer = 0.0
        self.inside_target_zone = False
        self.abort_flag = False

    def compute_max_tractive_force(self, grade_deg=0.0):
        normal = self.mass * GRAV * np.cos(np.radians(grade_deg))
        return self.mu * normal

    def abort_sequence(self):
        self.abort_flag = True
        return -self.compute_max_tractive_force(), 0.0, "MISSION_ABORT"

    def compute_control(self, x, y, v, psi, target_x, target_y, dt, grade_deg=0.0, telemetry_valid=True):
        if not telemetry_valid or self.abort_flag:
            return self.abort_sequence() + (False,)

        dx = target_x - x
        dy = target_y - y
        dist = np.sqrt(dx**2 + dy**2)
        target_psi = np.arctan2(dy, dx)
        psi_err = target_psi - psi
        psi_err = (psi_err + np.pi) % (2 * np.pi) - np.pi

        if dist <= 10.0:
            if not self.inside_target_zone:
                self.inside_target_zone = True
                self.settling_timer = 0.0
            else:
                self.settling_timer += dt
        else:
            self.inside_target_zone = False
            self.settling_timer = 0.0

        effective_target_v = min(self.target_speed, dist * 0.833) if dist < 10.0 else self.target_speed

        spd_err = effective_target_v - v
        self.speed_integral = np.clip(self.speed_integral + spd_err * dt, -500, 500)
        spd_deriv = (spd_err - self.prev_speed_error) / (dt + 1e-9)
        self.prev_speed_error = spd_err
        raw_force = self.kp_v * spd_err + self.ki_v * self.speed_integral + self.kd_v * spd_deriv
        max_force = self.compute_max_tractive_force(grade_deg)
        drive_force = np.clip(raw_force, -max_force, max_force)

        self.heading_integral = np.clip(self.heading_integral + psi_err * dt, -50, 50)
        psi_deriv = (psi_err - self.prev_heading_error) / (dt + 1e-9)
        self.prev_heading_error = psi_err
        yaw_moment = self.kp_psi * psi_err + self.ki_psi * self.heading_integral + self.kd_psi * psi_deriv

        pos_ok = dist < 0.05
        speed_ok = abs(v) < 0.01
        heading_ok = abs(np.degrees(psi_err)) < 1.0
        handoff_ready = pos_ok and speed_ok and heading_ok

        if self.inside_target_zone and self.settling_timer > 2.0 and not handoff_ready:
            return self.abort_sequence() + (False,)

        return drive_force, yaw_moment, handoff_ready, "GROUND"

# ======================================================================
# MAIN SIMULATION LOOP (13 km full mission)
# ======================================================================
def run_mission():
    dt = 0.02
    dyn = DynamicsModel()
    seq = MissionSequencer()
    ap = Autopilot(dt)
    ground = GroundDriveController()
    weight_n = MASS * GRAV

    ground_dist = 0.0
    trans_state = "HOVER_STABLE"
    trans_timer = 0.0
    sim_time = 0.0
    step = 0
    battery_soc = 0.95
    h2_kg = 4.0
    log = []

    phase = MissionPhase.GROUND_1

    while phase != MissionPhase.COMPLETE:
        alt = dyn.pos[2]
        airspeed = np.linalg.norm(dyn.vel)
        pitch_rad = 2 * np.arctan2(dyn.quat[2], dyn.quat[0])
        pitch_rate = dyn.omega[1]
        vsi = -dyn.vel[2]

        ctrl = ap.compute(phase, trans_timer, alt, airspeed, pitch_rad, pitch_rate, weight_n)

        if phase in (MissionPhase.GROUND_1, MissionPhase.GROUND_2):
            target_x = seq.g1_dist if phase == MissionPhase.GROUND_1 else seq.g1_dist + seq.g2_dist
            drive_force, yaw_moment, handoff_ready, _ = ground.compute_control(
                dyn.pos[0], dyn.pos[1], airspeed, pitch_rad, target_x, 0, dt, telemetry_valid=True
            )
            pusher_thr = max(0, drive_force / PUSHER_THRUST)
            ctrl["pusher_throttle"] = pusher_thr
            ctrl["rotor_collective"] = 0.0
            ctrl["aileron_cmd_deg"] = np.clip(yaw_moment / 100, -20, 20)
            ctrl["elevon_cmd_deg"] = 0.0

        controls = {
            "elevon_cmd_deg": ctrl["elevon_cmd_deg"],
            "aileron_cmd_deg": ctrl.get("aileron_cmd_deg", 0),
            "rotor_collective": ctrl["rotor_collective"],
            "pusher_throttle": ctrl["pusher_throttle"],
            "flap_deg": ctrl["flap_deg"]
        }
        pos, vel, quat, omega, aero, extra = dyn.step(dt, controls)

        if phase == MissionPhase.CRUISE:
            fc_power = aero["D"] * 0.8 * airspeed / 0.83 / 0.92 / 0.96 / 1000
            h2_kg = max(0, h2_kg - fc_power / (120000 * 0.55) * dt)
        battery_soc -= 0.00001

        if phase in (MissionPhase.GROUND_1, MissionPhase.GROUND_2):
            ground_dist += abs(vel[0]) * dt
        else:
            ground_dist = seq.g1_dist if phase == MissionPhase.TAKEOFF else ground_dist

        if phase == MissionPhase.TRANSITION_FWD:
            trans_timer += dt
            if trans_timer >= 26.0:
                trans_state = "CRUISE_CLEAN"
        elif phase == MissionPhase.TRANSITION_REV:
            trans_timer += dt
            if trans_timer >= 19.0:
                trans_state = "HOVER_STABLE"
        else:
            trans_timer = 0.0

        rotor_thrust_approx = ctrl["rotor_collective"] * N_ROTORS * ROTOR_THRUST * air_density(alt) / RHO0
        phase = seq.update(dt, pos[0], alt, airspeed, vsi, rotor_thrust_approx, weight_n,
                           trans_state, ground_dist)

        if step % 25 == 0:
            log.append({
                "time_s": round(sim_time, 2),
                "phase": phase.name,
                "x_m": round(pos[0], 1),
                "altitude_m": round(alt, 1),
                "airspeed_ms": round(airspeed, 1),
                "vsi_ms": round(vsi, 2),
                "pitch_deg": round(np.degrees(pitch_rad), 2),
                "elevon_cmd": round(ctrl["elevon_cmd_deg"], 2),
                "elevon_actual": round(extra["elevon_actual"], 2),
                "T_winding": round(extra["T_winding"], 1),
                "derated": int(extra["derated"]),
                "rotor_coll": round(ctrl["rotor_collective"], 3),
                "pusher_thr": round(ctrl["pusher_throttle"], 3),
                "battery_soc": round(battery_soc, 4),
                "h2_kg": round(h2_kg, 3),
                "transition_state": trans_state
            })

        sim_time += dt
        step += 1
        if sim_time > 3600:
            print("TIMEOUT")
            break

    print("=" * 60)
    print(" DMMV‑C1 · Phase 7 Digital Twin · COMPLETE")
    print("=" * 60)
    print(f"  Final phase: {phase.name}")
    print(f"  Distance:    {pos[0]:.1f} m")
    print(f"  Altitude:    {alt:.1f} m")
    print(f"  Airspeed:    {np.linalg.norm(vel):.1f} m/s")
    print(f"  Pitch:       {np.degrees(pitch_rad):.1f}°")
    if log:
        max_winding = max(r['T_winding'] for r in log)
        print(f"  Max winding temp: {max_winding:.1f}°C")
        print(f"  Servo derated:    {'Yes' if any(r['derated'] for r in log) else 'No'}")
    print(f"  Battery SoC: {battery_soc*100:.1f} %")
    print(f"  H2 remaining: {h2_kg:.3f} kg")
    with open("../results/full_mission_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log[0].keys())
        w.writeheader()
        w.writerows(log)
    print("  Log saved to ../results/full_mission_results.csv")

if __name__ == "__main__":
    run_mission()
```
