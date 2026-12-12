"""Constrained linear MPC for the custom CartPole environment.

Run: python cartpole_mpc.py --render
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import block_diag, expm, solve_discrete_are

from cartpole_env import Parameters, run_simulation, save_gif, save_plots


def discrete_model(par):
    """Linearization with a zero-order-held force."""
    M, m, length, g = par.M, par.m, par.length, par.g
    continuous_a = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -m * g / M, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, (M + m) * g / (M * length), 0.0],
    ])
    continuous_b = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * length)]])
    augmented = np.zeros((5, 5))
    augmented[:4, :4] = continuous_a
    augmented[:4, 4:] = continuous_b
    transition = expm(par.dt * augmented)
    return transition[:4, :4], transition[:4, 4:]


def prediction_matrices(a, b, horizon):
    """X = Phi x + Gamma U for X = [x_1, ..., x_N]."""
    state_size = a.shape[0]
    phi = np.zeros((state_size * horizon, state_size))
    gamma = np.zeros((state_size * horizon, horizon))
    state_block = np.eye(state_size)
    input_block = np.zeros((state_size, horizon))
    for step in range(horizon):
        state_block = a @ state_block
        input_block = a @ input_block
        input_block[:, step:step + 1] = b
        rows = slice(state_size * step, state_size * (step + 1))
        phi[rows] = state_block
        gamma[rows] = input_block
    return phi, gamma


class MPC:
    def __init__(self, par, horizon=60):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("The prediction horizon must be a positive integer.")
        self.par = par
        self.horizon = horizon
        self.a, self.b = discrete_model(par)
        self.q = np.diag([12.0, 1.0, 95.0, 3.0])
        self.r = 0.15
        self.p = solve_discrete_are(self.a, self.b, self.q, [[self.r]])
        self.phi, self.gamma = prediction_matrices(self.a, self.b, horizon)

        # Q x_1 -> x_(N-1), P x_N.
        state_weights = block_diag(*([self.q] * (horizon - 1) + [self.p]))
        hessian = 2.0 * (
            self.gamma.T @ state_weights @ self.gamma + self.r * np.eye(horizon)
        )
        hessian = (hessian + hessian.T) / 2.0
        self.linear_cost = 2.0 * self.gamma.T @ state_weights @ self.phi

        # Keep the position and angle rows for x_1 through x_N.
        state_rows = np.column_stack((4 * np.arange(horizon),
                                      4 * np.arange(horizon) + 2)).ravel()
        self.state_prediction = self.phi[state_rows]
        constrained_inputs = self.gamma[state_rows]
        self.state_limits = np.tile([par.track_limit, par.angle_limit], horizon)
        self.force_limits = np.full(horizon, par.force_limit)
        constraint_matrix = sparse.vstack([
            sparse.eye(horizon), sparse.csc_matrix(constrained_inputs)
        ], format="csc")

        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.triu(sparse.csc_matrix(hessian), format="csc"),
            q=np.zeros(horizon),
            A=constraint_matrix,
            l=-np.r_[self.force_limits, self.state_limits],
            u=np.r_[self.force_limits, self.state_limits],
            verbose=False,
            warm_starting=True,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=20000,
        )

    def action(self, state):
        """Solve the QP from the observed state and apply its first force."""
        state = np.asarray(state, dtype=float)
        if state.shape != (4,) or not np.all(np.isfinite(state)):
            raise ValueError("The state must contain four finite numbers.")
        free_states = self.state_prediction @ state
        lower = np.r_[-self.force_limits, -self.state_limits - free_states]
        upper = np.r_[self.force_limits, self.state_limits - free_states]
        self.solver.update(q=self.linear_cost @ state, l=lower, u=upper)
        result = self.solver.solve(raise_error=False)
        if result.info.status_val != 1 or not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"MPC optimization failed: {result.info.status}.")
        # Clip force (can be because of rounding error)
        force = np.clip(result.x[0], -self.par.force_limit, self.par.force_limit)
        return np.array([force], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Show animation.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Live/GIF playback multiplier.")
    parser.add_argument("--save-gif", type=Path, help="Save an animation.")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--angle", type=float, default=8.0, help="Initial angle in degrees.")
    parser.add_argument("--position", type=float, default=0.25, help="Initial position in metres.")
    parser.add_argument("--outdir", type=Path, default=Path("mpc_results"))
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be a positive integer.")
    if not all(np.isfinite(value) and value > 0 for value in (args.seconds, args.speed)):
        parser.error("--seconds and --speed must be finite and positive.")
    if not all(np.isfinite(value) for value in (args.position, args.angle)):
        parser.error("--position and --angle must be finite.")

    par = Parameters()
    initial = [args.position, 0.0, np.deg2rad(args.angle), 0.0]
    if abs(initial[0]) > par.track_limit or abs(initial[2]) > par.angle_limit:
        parser.error("The initial position and angle must be within the environment limits.")
    controller = MPC(par, args.horizon)
    time, states, forces, failed = run_simulation(
        controller, par, initial, args.seconds, args.render, playback_speed=args.speed
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    save_plots(time, states, forces, args.outdir / "cartpole_response.png")
    if args.save_gif:
        args.save_gif.parent.mkdir(parents=True, exist_ok=True)
        save_gif(time, states, par, args.save_gif, args.speed)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
