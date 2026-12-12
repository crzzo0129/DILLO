import unittest

import numpy as np

from dillo_mjx.reward_3d import (
    REWARD_3D_TERM_NAMES,
    Rolling3DRewardConfig,
    bounded_huber_cost_3d,
    conservative_rolling_potential,
    reward_terms_3d,
    stability_error_cost_3d,
)


def zero_inputs():
    zero = np.asarray(0.0, dtype=np.float32)
    return {
        "conservative_progress": zero,
        "mismatch_progress": zero,
        "backward_progress": zero,
        "forward_velocity": zero,
        "forward_velocity_command": zero,
        "lateral_velocity": zero,
        "lateral_drift": zero,
        "yaw_rate": zero,
        "yaw": zero,
        "yaw_rate_command": zero,
        "rolling_axis_heading_rate": zero,
        "previous_stability_cost": zero,
        "axis_tilt_squared": zero,
        "action_rate": zero,
        "residual_action_cost": zero,
        "torque_cost": zero,
        "control_dt": np.asarray(0.02, dtype=np.float32),
        "forbidden_active": zero,
        "first_turn_active": zero,
        "forbidden_depth": zero,
        "forbidden_max_increment": zero,
        "same_side_foot_contact_start": zero,
        "same_side_foot_contact_active": zero,
        "same_side_foot_excess": zero,
        "same_side_foot_max_increment": zero,
        "same_side_foot_gap": zero,
        "cross_side_foot_contact": zero,
        "roll_potential_positive": zero,
        "failed": zero,
        "failure_severe": zero,
        "failure_nonfinite": zero,
        "remaining_fraction": zero,
    }


class MJX3DRewardTest(unittest.TestCase):
    def test_cumulative_potential_requires_rotation_and_translation(self) -> None:
        rotation = np.asarray([0.0, 0.2, 0.2], dtype=np.float32)
        translation = np.asarray([0.0, 0.0, 0.2], dtype=np.float32)

        potential = conservative_rolling_potential(
            np, rotation, translation
        )

        np.testing.assert_allclose(
            np.diff(potential), np.asarray([0.0, 0.2])
        )

    def test_reward_terms_are_named_and_independent(self) -> None:
        config = Rolling3DRewardConfig()
        inputs = zero_inputs()
        inputs["conservative_progress"] = np.asarray(
            0.1, dtype=np.float32
        )
        inputs["axis_tilt_squared"] = np.asarray(0.01, dtype=np.float32)

        terms = reward_terms_3d(np, config, inputs)

        self.assertEqual(tuple(terms), REWARD_3D_TERM_NAMES)
        self.assertAlmostEqual(float(terms["roll_progress"]), 0.6)
        self.assertAlmostEqual(float(terms["axis_tilt"]), -0.08)
        self.assertAlmostEqual(float(terms["collision"]), 0.0)

    def test_forward_velocity_reward_tracks_command_gaussian(self) -> None:
        config = Rolling3DRewardConfig(
            forward_velocity=8.0,
            forward_velocity_sigma_m_s=0.10,
        )

        def term(velocity, command):
            inputs = zero_inputs()
            inputs["forward_velocity"] = np.asarray(
                velocity, dtype=np.float32
            )
            inputs["forward_velocity_command"] = np.asarray(
                command, dtype=np.float32
            )
            return float(
                reward_terms_3d(np, config, inputs)["forward_velocity"]
            )

        self.assertAlmostEqual(term(0.60, 0.60), 8.0)
        self.assertAlmostEqual(term(0.70, 0.60), 8.0 * np.exp(-1.0), delta=1e-4)
        self.assertAlmostEqual(
            term(0.80, 0.60), 8.0 * np.exp(-4.0), delta=1e-4
        )

    def test_yaw_rate_command_retains_scaled_linear_tracking_while_turning(self) -> None:
        config = Rolling3DRewardConfig(
            forward_velocity=8.0,
            forward_velocity_sigma_m_s=0.10,
            yaw_rate_command=8.0,
            yaw_rate_command_sigma_rad_s=0.05,
            turning_forward_velocity_scale=0.75,
        )

        def terms(turn_cmd, heading_rate, forward_velocity=0.60):
            inputs = zero_inputs()
            inputs["yaw_rate_command"] = np.asarray(turn_cmd, dtype=np.float32)
            inputs["rolling_axis_heading_rate"] = np.asarray(
                heading_rate, dtype=np.float32
            )
            inputs["forward_velocity"] = np.asarray(
                forward_velocity, dtype=np.float32
            )
            inputs["forward_velocity_command"] = np.asarray(
                0.60, dtype=np.float32
            )
            return reward_terms_3d(np, config, inputs)

        # Turning: forward-velocity tracking is retained at reduced weight.
        turning = terms(turn_cmd=0.10, heading_rate=0.10)
        self.assertAlmostEqual(float(turning["forward_velocity"]), 6.0)
        self.assertAlmostEqual(float(turning["yaw_rate_command"]), 8.0)

        # Turning with a rate error: Gaussian decays.
        turning_err = terms(turn_cmd=0.10, heading_rate=0.15)
        self.assertAlmostEqual(
            float(turning_err["yaw_rate_command"]),
            8.0 * np.exp(-1.0),
            delta=1e-4,
        )

        # Straight: forward tracking active, yaw-rate-command term zero.
        straight = terms(turn_cmd=0.0, heading_rate=0.0)
        self.assertEqual(float(straight["yaw_rate_command"]), 0.0)
        self.assertAlmostEqual(float(straight["forward_velocity"]), 8.0)

    def test_lateral_and_yaw_rewards_use_four_independent_signals(self) -> None:
        config = Rolling3DRewardConfig(
            lateral_velocity=1.0,
            lateral_velocity_sigma_m_s=0.2,
            lateral_drift=1.0,
            lateral_drift_sigma_m=0.1,
            yaw_rate=1.0,
            yaw_rate_sigma_rad_s=0.3,
            yaw=1.0,
            yaw_sigma_rad=0.1,
        )
        cases = (
            ("lateral_velocity", "lateral_velocity", 0.2),
            ("lateral_drift", "lateral_drift", 0.1),
            ("yaw_rate", "yaw_rate", 0.3),
            ("yaw", "yaw", 0.1),
        )

        baseline = reward_terms_3d(np, config, zero_inputs())
        for input_name, term_name, sigma in cases:
            with self.subTest(input_name=input_name):
                inputs = zero_inputs()
                inputs[input_name] = np.asarray(sigma, dtype=np.float32)
                terms = reward_terms_3d(np, config, inputs)
                self.assertAlmostEqual(
                    float(terms[term_name]), np.exp(-1.0), places=6
                )
                for other_term in {
                    "lateral_velocity",
                    "lateral_drift",
                    "yaw_rate",
                    "yaw",
                } - {term_name}:
                    self.assertEqual(terms[other_term], baseline[other_term])

    def test_bounded_huber_cost_is_quadratic_linear_and_capped(self) -> None:
        self.assertAlmostEqual(
            float(bounded_huber_cost_3d(np, 0.5, 1.0, 1.0)), 0.125
        )
        self.assertAlmostEqual(
            float(bounded_huber_cost_3d(np, 1.0, 1.0, 1.0)), 0.5
        )
        self.assertAlmostEqual(
            float(bounded_huber_cost_3d(np, 1.5, 1.0, 2.0)), 1.0
        )
        self.assertAlmostEqual(
            float(bounded_huber_cost_3d(np, 3.0, 1.0, 1.0)), 1.0
        )

    def test_robust_stability_costs_use_four_independent_signals(self) -> None:
        config = Rolling3DRewardConfig(
            lateral_velocity=0.0,
            lateral_drift=0.0,
            yaw_rate=0.0,
            yaw=0.0,
            lateral_velocity_cost=1.0,
            lateral_drift_cost=1.0,
            yaw_rate_cost=1.0,
            yaw_cost=1.0,
        )
        cases = (
            ("lateral_velocity", "lateral_velocity_cost", 0.20),
            ("lateral_drift", "lateral_drift_cost", 0.10),
            ("yaw_rate", "yaw_rate_cost", 0.30),
            ("yaw", "yaw_cost", 0.10),
        )

        for input_name, term_name, sigma in cases:
            with self.subTest(input_name=input_name):
                inputs = zero_inputs()
                inputs[input_name] = np.asarray(sigma, dtype=np.float32)
                terms = reward_terms_3d(np, config, inputs)
                self.assertAlmostEqual(float(terms[term_name]), -0.5)
                self.assertAlmostEqual(
                    float(stability_error_cost_3d(np, config, inputs)), 0.5
                )

    def test_recovery_rewards_error_reduction_and_penalizes_growth(self) -> None:
        config = Rolling3DRewardConfig(
            lateral_velocity=0.0,
            lateral_drift=0.0,
            yaw_rate=0.0,
            yaw=0.0,
            lateral_drift_cost=1.0,
            recovery=4.0,
            recovery_clip=0.25,
        )
        inputs = zero_inputs()
        inputs["lateral_drift"] = np.asarray(0.10, dtype=np.float32)

        inputs["previous_stability_cost"] = np.asarray(0.75, dtype=np.float32)
        improving = reward_terms_3d(np, config, inputs)
        self.assertAlmostEqual(float(improving["recovery"]), 1.0)

        inputs["previous_stability_cost"] = np.asarray(0.25, dtype=np.float32)
        worsening = reward_terms_3d(np, config, inputs)
        self.assertAlmostEqual(float(worsening["recovery"]), -1.0)

    def test_same_side_foot_contact_penalty_matches_design(self) -> None:
        config = Rolling3DRewardConfig(
            foot_contact_event=2.0,
            foot_contact_time=4.0,
            allowed_excess_integral=8000.0,
            maximum_allowed_excess=2000.0,
        )
        inputs = zero_inputs()
        inputs["same_side_foot_contact_start"] = np.asarray(
            1.0, dtype=np.float32
        )
        inputs["same_side_foot_contact_active"] = np.asarray(
            1.0, dtype=np.float32
        )
        inputs["same_side_foot_excess"] = np.asarray(
            0.0005, dtype=np.float32
        )
        inputs["same_side_foot_max_increment"] = np.asarray(
            0.0005, dtype=np.float32
        )

        terms = reward_terms_3d(np, config, inputs)

        self.assertAlmostEqual(float(terms["collision"]), -3.16, places=5)

    def test_cross_side_foot_contact_is_strongly_penalized(self) -> None:
        inputs = zero_inputs()
        inputs["cross_side_foot_contact"] = np.asarray(
            1.0, dtype=np.float32
        )

        terms = reward_terms_3d(np, Rolling3DRewardConfig(), inputs)

        self.assertAlmostEqual(float(terms["collision"]), -30.0)

    def test_first_turn_forbidden_contact_can_receive_extra_weight(self) -> None:
        config = Rolling3DRewardConfig(
            forbidden_contact_time=4.0,
            first_turn_forbidden_contact_multiplier=3.0,
        )
        inputs = zero_inputs()
        inputs["forbidden_active"] = np.asarray(1.0, dtype=np.float32)
        inputs["first_turn_active"] = np.asarray(1.0, dtype=np.float32)

        terms = reward_terms_3d(np, config, inputs)

        self.assertAlmostEqual(float(terms["collision"]), -0.32)

    def test_severe_and_nonfinite_terminal_penalties(self) -> None:
        severe_inputs = zero_inputs()
        severe_inputs["failed"] = np.asarray(1.0, dtype=np.float32)
        severe_inputs["failure_severe"] = np.asarray(1.0, dtype=np.float32)
        severe_inputs["remaining_fraction"] = np.asarray(
            1.0, dtype=np.float32
        )

        severe_terms = reward_terms_3d(
            np, Rolling3DRewardConfig(), severe_inputs
        )

        self.assertEqual(float(severe_terms["termination"]), -40.0)
        self.assertEqual(float(severe_terms["early_termination"]), -40.0)

        nonfinite_inputs = zero_inputs()
        nonfinite_inputs["failed"] = np.asarray(1.0, dtype=np.float32)
        nonfinite_inputs["failure_nonfinite"] = np.asarray(
            1.0, dtype=np.float32
        )

        nonfinite_terms = reward_terms_3d(
            np, Rolling3DRewardConfig(), nonfinite_inputs
        )

        self.assertEqual(float(nonfinite_terms["termination"]), -80.0)

    def test_failure_claws_back_accumulated_progress_reward(self) -> None:
        inputs = zero_inputs()
        inputs["failed"] = np.asarray(1.0, dtype=np.float32)
        inputs["roll_potential_positive"] = np.asarray(
            2.0 * np.pi, dtype=np.float32
        )

        terms = reward_terms_3d(
            np,
            Rolling3DRewardConfig(failure_progress_clawback=8.0),
            inputs,
        )

        self.assertAlmostEqual(
            float(terms["failure_progress_clawback"]),
            -16.0 * np.pi,
            places=5,
        )

    def test_late_lateral_failure_cannot_outrank_stable_roll(self) -> None:
        config = Rolling3DRewardConfig(
            roll_progress=8.0,
            lateral_drift=6.0,
            failure_progress_clawback=4.0,
            termination=40.0,
        )
        progress_per_step = 8.6 * 2.0 * np.pi / 500.0

        stable_inputs = zero_inputs()
        stable_inputs["conservative_progress"] = np.asarray(
            progress_per_step, dtype=np.float32
        )
        stable_inputs["lateral_drift"] = np.asarray(
            0.04, dtype=np.float32
        )
        stable_step_reward = sum(
            reward_terms_3d(np, config, stable_inputs).values()
        )
        stable_return = 500.0 * float(stable_step_reward)

        failed_inputs = dict(stable_inputs)
        failed_inputs["lateral_drift"] = np.asarray(
            0.03, dtype=np.float32
        )
        failed_step_reward = sum(
            reward_terms_3d(np, config, failed_inputs).values()
        )
        failure_inputs = dict(failed_inputs)
        failure_inputs["failed"] = np.asarray(1.0, dtype=np.float32)
        failure_inputs["roll_potential_positive"] = np.asarray(
            7.7 * 2.0 * np.pi, dtype=np.float32
        )
        failure_inputs["remaining_fraction"] = np.asarray(
            0.10, dtype=np.float32
        )
        terminal_adjustment = sum(
            reward_terms_3d(np, config, failure_inputs).values()
        ) - failed_step_reward
        failed_return = (
            450.0 * float(failed_step_reward)
            + float(terminal_adjustment)
        )

        self.assertGreater(stable_return, failed_return)

    def test_roll_v7_turning_camber_allowance_and_huber_turn_gradient(self) -> None:
        config = Rolling3DRewardConfig(
            yaw_rate_command=6.0,
            yaw_rate_command_sigma_rad_s=0.10,
            yaw_rate_command_huber=1.5,
            use_smoothed_yaw_rate=True,
            axis_tilt=8.0,
            turning_camber_per_rad_s=0.55,
            turning_max_camber_rad=0.26,
        )
        # During a 0.40 rad/s turn, 0.18 rad (~10.3 deg) camber lean is permitted
        turn_in = zero_inputs()
        turn_in["yaw_rate_command"] = np.asarray(0.40, dtype=np.float32)
        turn_in["smoothed_yaw_rate"] = np.asarray(0.40, dtype=np.float32)
        turn_in["rolling_axis_heading_rate"] = np.asarray(0.0, dtype=np.float32)
        turn_in["axis_tilt_squared"] = np.asarray(0.18**2, dtype=np.float32)
        turn_terms = reward_terms_3d(np, config, turn_in)
        self.assertAlmostEqual(float(turn_terms["axis_tilt"]), 0.0, places=6)
        self.assertAlmostEqual(float(turn_terms["yaw_rate_command"]), 6.0, places=6)
        self.assertAlmostEqual(float(turn_terms["yaw_rate_command_cost"]), 0.0, places=6)

        # Far from target yaw rate (0.0 vs 0.40 rad/s), Huber cost gives strong pulling gradient
        far_in = dict(turn_in)
        far_in["smoothed_yaw_rate"] = np.asarray(0.0, dtype=np.float32)
        mid_in = dict(turn_in)
        mid_in["smoothed_yaw_rate"] = np.asarray(0.20, dtype=np.float32)
        self.assertGreater(
            float(reward_terms_3d(np, config, mid_in)["yaw_rate_command_cost"]),
            float(reward_terms_3d(np, config, far_in)["yaw_rate_command_cost"]),
        )

        # On straight commands (yaw_cmd = 0), zero camber is exempted; full axis_tilt applies
        straight_in = zero_inputs()
        straight_in["axis_tilt_squared"] = np.asarray(0.18**2, dtype=np.float32)
        straight_terms = reward_terms_3d(np, config, straight_in)
        self.assertAlmostEqual(float(straight_terms["axis_tilt"]), -8.0 * 0.18**2, places=5)


if __name__ == "__main__":
    unittest.main()
