import numpy as np


JOINT_NAMES = [
    "wrist",

    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",

    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",

    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",

    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",

    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

NUM_JOINTS = len(JOINT_NAMES)

# EgoDex transform name -> canonical joint name.
EGODEX_TO_CANONICAL = {
    "Hand": "wrist",

    "ThumbKnuckle": "thumb_cmc",
    "ThumbIntermediateBase": "thumb_mcp",
    "ThumbIntermediateTip": "thumb_ip",
    "ThumbTip": "thumb_tip",

    "IndexFingerKnuckle": "index_mcp",
    "IndexFingerIntermediateBase": "index_pip",
    "IndexFingerIntermediateTip": "index_dip",
    "IndexFingerTip": "index_tip",

    "MiddleFingerKnuckle": "middle_mcp",
    "MiddleFingerIntermediateBase": "middle_pip",
    "MiddleFingerIntermediateTip": "middle_dip",
    "MiddleFingerTip": "middle_tip",

    "RingFingerKnuckle": "ring_mcp",
    "RingFingerIntermediateBase": "ring_pip",
    "RingFingerIntermediateTip": "ring_dip",
    "RingFingerTip": "ring_tip",

    "LittleFingerKnuckle": "pinky_mcp",
    "LittleFingerIntermediateBase": "pinky_pip",
    "LittleFingerIntermediateTip": "pinky_dip",
    "LittleFingerTip": "pinky_tip",
}

# The four non-thumb metacarpals are deliberately excluded.
EXCLUDED_EGODEX_JOINTS = [
    "IndexFingerMetacarpal",
    "MiddleFingerMetacarpal",
    "RingFingerMetacarpal",
    "LittleFingerMetacarpal",
]

CANONICAL_INDEX = {
    name: index
    for index, name in enumerate(JOINT_NAMES)
}


def get_egodex_joint_name(hand, joint):
    if hand not in ("left", "right"):
        raise ValueError(f"Invalid hand: {hand}")

    return f"{hand}{joint}"


def map_egodex_to_canonical(egodex_joints):
    """
    Parameters
    ----------
    egodex_joints : dict
        {
            "leftHand": array(T, 3),
            "leftThumbKnuckle": array(T, 3),
            ...
        }

    Returns
    -------
    dict
        {
            "left": array(T, 21, 3),
            "right": array(T, 21, 3)
        }
    """

    result = {}

    for hand in ("left", "right"):
        example = next(
            (
                value
                for key, value in egodex_joints.items()
                if key.startswith(hand)
            ),
            None,
        )

        if example is None:
            continue

        num_frames = len(example)

        mapped = np.full(
            (num_frames, NUM_JOINTS, 3),
            np.nan,
            dtype=np.float32,
        )

        for egodex_name, canonical_name in EGODEX_TO_CANONICAL.items():
            source_name = get_egodex_joint_name(hand, egodex_name)

            if source_name not in egodex_joints:
                continue

            index = CANONICAL_INDEX[canonical_name]
            mapped[:, index] = egodex_joints[source_name]

        result[hand] = mapped

    return result
