"""Left-right (sagittal-plane) mirror maps for the G1 policy inputs and actions.

Reflection y -> -y: joints swap left/right, and roll and yaw joints change sign (pitch, knee and elbow keep it);
polar vectors in a body or heading frame negate y, angular velocities (axial vectors) negate x and z, and a
rotation matrix becomes M R M with M = diag(1, -1, 1). The maps are checked against the dataset's own mirrored clips
(``X`` vs ``X_M``). They make the policy exactly reflection-equivariant (networks.Policy.set_symmetric):
pi(M o, M g) = M pi(o, g), so a clip and its mirror twin share their skill.
"""
import torch

from .mdp import NUM_J, OBS_DIM
from .robot import JOINT_NAMES


def _joint_maps():
    if JOINT_NAMES[0].startswith(("FL_", "FR_", "RL_", "RR_")):
        # T1 upright: FL/RL sit on world -y and FR/RR on world +y after the
        # official 90-degree posture transform.  Reflection therefore swaps
        # the named F/R pairs within each limb.  The official/USD joint order
        # interleaves each rear wheel after its knee (indices 9 and 13).
        return (
            [3, 4, 5, 0, 1, 2, 10, 11, 12, 13, 6, 7, 8, 9],
            [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
             -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
        )
    perm, sign = [], []
    for name in JOINT_NAMES:
        other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(JOINT_NAMES.index(other))
        sign.append(-1. if ("_roll_" in name or "_yaw_" in name) else 1.)
    return perm, sign


JOINT_PERM, JOINT_SIGN = _joint_maps()
VEC = (1., -1., 1.)       # polar vector (position, linear velocity, gravity)
AXIAL = (-1., 1., -1.)    # axial vector (angular velocity)
ROT6 = (1., -1., -1., 1., 1., -1.)  # first two columns of M R M, flattened row-major (mat_to_6d)


class Mirror:
    """Index/sign maps of the observation, the goal (``goal_frames`` frames) and the action, on ``device``."""

    def __init__(self, goal_frames, device):
        J = list(range(NUM_J))
        jp = lambda off: [off + JOINT_PERM[i] for i in J]  # noqa: E731
        js = list(JOINT_SIGN)
        n = NUM_J
        # Observation: q error, qd, body angular velocity, gravity, previous action, relative rotation.
        obs_perm = (
            jp(0) + jp(n) + list(range(2 * n, 2 * n + 3)) + list(range(2 * n + 3, 2 * n + 6))
            + jp(2 * n + 6) + list(range(3 * n + 6, OBS_DIM))
        )
        obs_sign = js + js + list(AXIAL) + list(VEC) + js + list(ROT6)
        # Goal frame: dp (3), rot (6), v (3), w (3), q, qd * 0.1.
        g_perm = [0, 1, 2] + list(range(3, 9)) + [9, 10, 11] + [12, 13, 14] + jp(15) + jp(15 + n)
        g_sign = list(VEC) + list(ROT6) + list(VEC) + list(AXIAL) + js + js
        assert len(obs_perm) == OBS_DIM and len(g_perm) == 15 + 2 * n
        G = len(g_perm)
        goal_perm = [k * G + i for k in range(goal_frames) for i in g_perm]
        t = lambda x, dt=torch.long: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        self.obs_perm, self.obs_sign = t(obs_perm), t(obs_sign, torch.float32)
        self.goal_perm, self.goal_sign = t(goal_perm), t(g_sign * goal_frames, torch.float32)
        self.act_perm, self.act_sign = t(JOINT_PERM), t(JOINT_SIGN, torch.float32)
