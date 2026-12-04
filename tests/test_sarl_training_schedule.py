import unittest

from sarl_waffle.training_schedule import (
    MAX_RL_EPISODES,
    EPSILON_DECAY_EPISODES,
    VALIDATION_INTERVAL_EPISODES,
    VALIDATION_TARGET_STREAK,
    rl_training_stop_reason,
)


class TrainingScheduleTests(unittest.TestCase):
    def test_declared_rl_limit_is_finite_and_validation_aligned(self):
        self.assertEqual(MAX_RL_EPISODES, 10000)
        self.assertEqual(EPSILON_DECAY_EPISODES, 5000)
        self.assertGreaterEqual(MAX_RL_EPISODES, EPSILON_DECAY_EPISODES)
        self.assertGreater(MAX_RL_EPISODES, 0)
        self.assertEqual(MAX_RL_EPISODES % VALIDATION_INTERVAL_EPISODES, 0)
        self.assertEqual(rl_training_stop_reason(0, 0), None)
        self.assertEqual(rl_training_stop_reason(MAX_RL_EPISODES - 1, 0), None)
        self.assertEqual(rl_training_stop_reason(MAX_RL_EPISODES, 0),
                         "rl_episode_limit_reached")

    def test_validation_success_precedes_episode_limit(self):
        self.assertEqual(rl_training_stop_reason(0, VALIDATION_TARGET_STREAK),
                         "validation_target_reached")
        self.assertEqual(rl_training_stop_reason(MAX_RL_EPISODES,
                                                  VALIDATION_TARGET_STREAK - 1),
                         "rl_episode_limit_reached")

    def test_invalid_schedule_state_is_rejected(self):
        for episode, streak in ((-1, 0), (0, -1), (1.0, 0), (0, True)):
            with self.subTest(episode=episode, streak=streak):
                with self.assertRaises(ValueError):
                    rl_training_stop_reason(episode, streak)


if __name__ == "__main__":
    unittest.main()
