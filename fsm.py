"""
8‑state Finite State Machine for ground drive.
"""
from enum import Enum

class GroundState(Enum):
    IDLE = 0
    ACCELERATE = 1
    CRUISE = 2
    BRAKE = 3
    INTERSECTION_WAIT = 4
    OBSTACLE_AVOID = 5
    HANDOFF = 6
    PARK = 7

class GroundFSM:
    def __init__(self):
        self.state = GroundState.IDLE

    def update(self, speed, target_speed, obstacle, intersection):
        if self.state == GroundState.IDLE:
            if target_speed > 0:
                self.state = GroundState.ACCELERATE
        elif self.state == GroundState.ACCELERATE:
            if speed >= target_speed:
                self.state = GroundState.CRUISE
        elif self.state == GroundState.CRUISE:
            if obstacle:
                self.state = GroundState.OBSTACLE_AVOID
            elif intersection:
                self.state = GroundState.INTERSECTION_WAIT
            elif target_speed < 0.1:
                self.state = GroundState.BRAKE
        # etc. – full implementation in the simulation
        return self.state
