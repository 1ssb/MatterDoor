"""Semantic label metadata used by supported adapters."""

# Structured3D perspective semantic images use the NYU40 ids documented by
# the dataset.  Values are deliberately explicit so manifests remain readable
# without depending on a machine-local metadata file.
NYU40 = {
    0: "unlabeled",
    1: "wall",
    2: "floor",
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    13: "blinds",
    14: "desk",
    15: "shelves",
    16: "curtain",
    17: "dresser",
    18: "pillow",
    19: "mirror",
    20: "floor mat",
    21: "clothes",
    22: "ceiling",
    23: "books",
    24: "refrigerator",
    25: "television",
    26: "paper",
    27: "towel",
    28: "shower curtain",
    29: "box",
    30: "whiteboard",
    31: "person",
    32: "night stand",
    33: "toilet",
    34: "sink",
    35: "lamp",
    36: "bathtub",
    37: "bag",
    38: "otherstructure",
    39: "otherfurniture",
    40: "otherprop",
}

# Canonical names follow the existing MatterDoor vocabulary.  Classes that do
# not have a distinct NYU40 id (notably microwave and plant) are never guessed.
NYU40_TO_MATTERDOOR = {
    3: "cabinetry",
    4: "bed",
    5: "seating",
    7: "table",
    10: "shelving",
    24: "kitchen_appliance",
    25: "screen",
    34: "sink",
}

DOOR_LABEL_ID = 8

# Official Matterport semantic leaves used by the recovered MatterDoor pool.
# Ambiguous leaves such as ``furniture``, ``misc``, and ``lighting`` are not
# guessed; they are routed to the semantic-review ledger.
MPCAT40_TO_MATTERDOOR = {
    "bed": "bed",
    "cabinet": "cabinetry",
    "chest_of_drawers": "cabinetry",
    "appliances": "kitchen_appliance",
    "plant": "plant",
    "tv_monitor": "screen",
    "chair": "seating",
    "sofa": "seating",
    "cushion": "seating",
    "seating": "seating",
    "stool": "seating",
    "shelving": "shelving",
    "sink": "sink",
    "table": "table",
    "counter": "table",
}

ROBOT_NODE_TO_MATTERDOOR = {
    "bed": "bed",
    "cabinet": "cabinetry",
    "microwave": "kitchen_appliance",
    "refrigerator": "kitchen_appliance",
    "plant": "plant",
    "tv": "screen",
    "chair": "seating",
    "shelf": "shelving",
    "sink": "sink",
    "table": "table",
}
