"""Causal warning for the +100 ms preview. Never change or hide a forecast."""
from collections import deque
from math import dist, isfinite


# Provisional screen-pixel threshold at 1920 x 1080, not a confidence level.
WARNING_PX = 20.
HORIZON = .100


class ForecastCheck:
    """Use consecutive observations of one target, with PTS in seconds.

    Clear on loss or re-selection. A 9–26 ms interval matches D4's tracker.
    That spacing leaves at most one earlier forecast due within ±3 ms of
    this frame, and the last 12 forecasts cover the whole 103 ms lookback.
    """
    def __init__(self):
        self.path = deque(maxlen=5)
        self.forecasts = deque(maxlen=12)

    def clear(self):
        self.path.clear()
        self.forecasts.clear()

    def update(self,pts,center,prediction):
        """Flag a recent miss or large change in velocity, using no future data."""
        if center is None or not isfinite(pts):
            self.clear()
            return False
        if self.path and not .009<=pts-self.path[-1][0]<=.026:
            self.clear()
        self.path.append((pts,center))
        if prediction is None:
            return False

        # Compare the old forecast with the current observation, not the
        # latest prediction. Do not substitute a fixed frame count for time.
        prior = next((p for t,p in self.forecasts if .097<=pts-t<=.103),None)
        self.forecasts.append((pts,prediction))
        if prior is not None and dist(prior,center)>WARNING_PX:
            return True
        if len(self.path)<5:
            return False

        # Convert both two-step velocities to displacements over 100 ms.
        (a,u),_,(b,v),_,(c,w) = self.path
        before = tuple((y-x)/(b-a) for x,y in zip(u,v))
        after = tuple((z-y)/(c-b) for y,z in zip(v,w))
        return HORIZON*dist(before,after)>WARNING_PX
