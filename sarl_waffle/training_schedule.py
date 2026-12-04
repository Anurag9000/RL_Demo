"""Finite SARL validation schedule shared by the trainer and regressions."""

MAX_RL_EPISODES = 10000
EPSILON_DECAY_EPISODES = 5000
VALIDATION_INTERVAL_EPISODES = 1000
VALIDATION_EPISODES = 100
VALIDATION_TARGET_STREAK = 3

if MAX_RL_EPISODES < EPSILON_DECAY_EPISODES:
    raise ValueError("RL episode budget must cover the complete epsilon decay")


def rl_training_stop_reason(episode, validation_streak):
    """Stop on the validation target or the hard episode budget."""
    if type(episode) is not int or episode < 0:
        raise ValueError("episode must be a nonnegative integer")
    if type(validation_streak) is not int or validation_streak < 0:
        raise ValueError("validation streak must be a nonnegative integer")
    if validation_streak >= VALIDATION_TARGET_STREAK:
        return "validation_target_reached"
    if episode >= MAX_RL_EPISODES:
        return "rl_episode_limit_reached"
    return None
