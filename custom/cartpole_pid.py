"""Cascaded PID for the custom CartPole environment.

Run: python cartpole_pid.py --render
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cartpole_env import Parameters, run_simulation, save_gif, save_plots


@dataclass(frozen=True)
class Gains:
    angle_p: float
    angle_d: float
    position_p: float   # Coefficients in u = K*alpha + D*omega + kp*p + kd*v + ki*z
    position_d: float
    position_i: float


def design_gains(par, rates=(1.0, 1.2, 2.0, 3.0, 4.0)):
    """Place the five poles of the linearized point-mass PID system."""
    rates = np.asarray(rates, dtype=float)
    if rates.shape != (5,) or np.any(rates <= 0):
        raise ValueError("Choose five positive pole rates.")
    _, a1, a2, a3, a4, a5 = np.poly(-rates)
    M, m, l, g = par.M, par.m, par.length, par.g
    ki = M * l * a5 / g
    kp = M * l * a4 / g
    kd = (M * l * a3 + l * ki) / g
    D = M * l * a1 + l * kd
    K = M * l * a2 + (M + m) * g + l * kp
    return Gains(K, D, kp, kd, ki)


class CascadedPID:
    """Position PID -> reference lean; angle PD -> force.

    Position error e_p = -p; position integral I_p = -z.
    alpha_ref = -(kp*p + kd*v + ki*z)/K.
    u_raw = K*(alpha - alpha_ref) + D*omega.
    """
    def __init__(self, par, gains):
        self.par, self.gains = par, gains
        self.z = 0.0

    def reset(self):
        self.z = 0.0

    def action(self, state):
        p, v, alpha, omega = state
        k = self.gains
        alpha_ref = -(k.position_p * p + k.position_d * v + k.position_i * self.z) / k.angle_p
        raw = k.angle_p * (alpha - alpha_ref) + k.angle_d * omega
        force = float(np.clip(raw, -self.par.force_limit, self.par.force_limit))
        # Integrate after computing u.
        would_push_further = (raw - force) * (k.position_i * p) > 0
        if k.position_i != 0 and not would_push_further:
            self.z += self.par.dt * p
        return np.array([force], dtype=np.float64)


def simulate(par, initial, duration=15.0, render=False, bias=0.0, playback_speed=1.0,
             no_i=False, no_d=False):
    gains = design_gains(par)
    if no_i:
        gains = replace(gains, position_i=0.0)
    if no_d:
        gains = replace(gains, angle_d=0.0, position_d=0.0)
    controller = CascadedPID(par, gains)
    time, states, forces, failed = run_simulation(
        controller, par, initial, duration, render, bias, playback_speed
    )
    return time, states, forces, failed, gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Show animation.")
    parser.add_argument("--no-i", action="store_true",
                        help="Disable position integral.")
    parser.add_argument("--no-d", action="store_true",
                        help="Disable both derivative terms.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Live/GIF playback multiplier; e.g. 4 plays four times faster.")
    parser.add_argument("--save-gif", type=Path, help="Save a GIF.")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--angle", type=float, default=8.0, help="Initial angle in degrees.")
    parser.add_argument("--position", type=float, default=0.25, help="Initial position in metres.")
    parser.add_argument("--bias", type=float, default=0.0, help="Constant external force in newtons.")
    parser.add_argument("--outdir", type=Path, default=Path("cartpole_results"))
    args = parser.parse_args()
    if not all(np.isfinite(value) and value > 0 for value in (args.seconds, args.speed)):
        parser.error("--seconds and --speed must be finite and positive.")
    if not all(np.isfinite(value) for value in (args.position, args.angle)):
        parser.error("--position and --angle must be finite.")

    par = Parameters()
    initial = [args.position, 0.0, np.deg2rad(args.angle), 0.0]
    if abs(initial[0]) > par.track_limit or abs(initial[2]) > par.angle_limit:
        parser.error("The initial position and angle must be within the environment limits.") 
    time, states, forces, failed, _ = simulate(
        par, initial, args.seconds, args.render, args.bias, args.speed,
        no_i=args.no_i, no_d=args.no_d)
    
    args.outdir.mkdir(parents=True, exist_ok=True)
    save_plots(time, states, forces, args.outdir / "cartpole_response.png")
    if args.save_gif:
        args.save_gif.parent.mkdir(parents=True, exist_ok=True)
        save_gif(time, states, par, args.save_gif, args.speed)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
