"""D4 v41. Extend a weak fixed match only with reciprocal evidence in adjacent frames."""
from math import dist

import cv2 as cv

from enemy_aim_track import Target, match, patch
from enemy_track import agrees


def support(previous, image, item, velocity, anchor, audit, fresh):
    """Use the last visible appearance, but never replace the YOLO anchor with a guess."""
    old = patch(previous, item)
    reason = {}
    step = match(image, item, old, velocity, floor=.67, margin=.06, wide=True, audit=reason)
    if step is None:
        audit["reject"] = "local_" + reason["stop"]
        return None
    current = patch(image, step)
    similarity = float(cv.matchTemplate(current, anchor, cv.TM_CCOEFF_NORMED)[0, 0])
    audit["anchor"] = similarity
    # A single fresh detection at the reciprocal match can independently
    # confirm a pose change. Competing overlaps never grant this exception.
    if similarity < .25 and sum(agrees(step, b) for b in fresh) != 1:
        audit["reject"] = "anchor"
        return None
    backward = tuple(a-b for a, b in zip(item.center, step.center))
    back = match(previous, step, current, backward, floor=.67, margin=.06, wide=True)
    if back is None or dist(back.center, item.center) > 3:
        audit["reject"] = "reverse"
        return None
    return step


class LocalTarget(Target):
    def __init__(self):
        super().__init__()
        self.previous = self.confirmed = None

    def project(self, image, stamp, fresh):
        fixed = super().project(image, stamp, fresh)
        if fixed is not None:
            self.confirmed = stamp
            return fixed
        if self.audit["stop"] not in ("correlation", "ambiguous"):
            return None
        if stamp-self.confirmed > .20:
            self.audit["reject"] = "stale"
            return None
        step = support(self.previous, image, self.item, self.velocity, self.template, self.audit, fresh)
        if step is not None:
            self.audit["rescued"] = self.audit.pop("stop")
            self.audit["method"] = "local"
        return step

    def update(self, image, stamp, detections):
        result = super().update(image, stamp, detections)
        self.previous = image if self.item is not None else None
        if self.item is None or self.item.score is not None:
            self.confirmed = self.measured if self.item is not None else None
        return result
