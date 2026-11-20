"""Versioned public vocabulary; model class order and parent grouping are fixed."""

ONTOLOGY_VERSION = "aerial-object-types-v1"
CLASSES = (
    "Boeing737", "Boeing777", "Boeing747", "Boeing787", "A321", "A220",
    "A330", "A350", "C919", "ARJ21", "other-airplane", "Passenger_Ship",
    "Motorboat", "Fishing_Boat", "Tugboat", "Engineering_Ship",
    "Liquid_Cargo_Ship", "Dry_Cargo_Ship", "Warship", "other-ship",
    "Small_Car", "Bus", "Cargo_Truck", "Dump_Truck", "Van", "Trailer",
    "Tractor", "Truck_Tractor", "Excavator", "other-vehicle",
    "Baseball_Field", "Basketball_Court", "Football_Field", "Tennis_Court",
    "Roundabout", "Intersection", "Bridge",
)
PARENTS = (
    {"id": "aircraft", "name": "飞机", "class_ids": tuple(range(0, 11))},
    {"id": "ship", "name": "船舶", "class_ids": tuple(range(11, 20))},
    {"id": "vehicle", "name": "车辆", "class_ids": tuple(range(20, 30))},
    {"id": "sports_field", "name": "运动场地", "class_ids": tuple(range(30, 34))},
    {"id": "transport_facility", "name": "交通设施", "class_ids": tuple(range(34, 37))},
)
FINE_TO_COARSE = tuple(
    next(i for i, parent in enumerate(PARENTS) if label in parent["class_ids"])
    for label in range(len(CLASSES))
)


def class_metadata(class_id: int) -> dict:
    parent = PARENTS[FINE_TO_COARSE[class_id]]
    return {
        "class_id": class_id, "class_name": CLASSES[class_id],
        "element_id": ONTOLOGY_VERSION + "." + CLASSES[class_id],
        "parent_id": parent["id"], "parent_name": parent["name"],
        "parent_evidence": "fixed_ontology_mapping",
    }
