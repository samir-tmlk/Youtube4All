"""FLAME's head: how far its points move for the numbers that SMIRK and SHeaP read from a picture of a face.

The numbers of a frame: up to 100 for the expression, and 3 for the jaw (an axis and an angle)."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from faces import models

EXPRESSION = 100
#: MediaPipe's numbers for the inner and outer ends of the eyebrows.
INNER, OUTER = (55, 285, 107, 336), (63, 293, 105, 334)


class Head:
    def __init__(self, flame=None, masks=None, marks=None):
        d = flame or models.flame()
        self.mask = masks or models.masks()
        self.marks = marks or dict(np.load(models.file("mediapipe_landmark_embedding.npz")))
        self.rest = np.array(d["v_template"], float)
        self.triangles = np.array(d["f"], int)
        shapes = np.array(d["shapedirs"], float)
        self.person, self.shapes = shapes[:, :, :120], shapes[:, :, 300 : 300 + EXPRESSION]
        self.skin = np.array(d["weights"], float)[:, 2:3]  # How much each point follows the jaw.
        self.bend = np.array(d["posedirs"], float)[:, :, 9:18]
        self.hinge = np.asarray(d["J_regressor"].todense())[2]

    def opened(self, points, jaw):
        """All points with the jaw turned, as in FLAME's own code: small corrections, then the turn."""
        r = R.from_rotvec(jaw).as_matrix()
        u, j = points + self.bend @ (r - np.eye(3)).ravel(), self.hinge @ points
        return u + self.skin * ((u - j) @ r.T + j - u)

    def posed(self, expression, jaw):
        return self.opened(self.rest + self.shapes[:, :, : len(expression)] @ expression, jaw)

    def at(self, mark, points):
        """Where one of MediaPipe's points lies on the head."""
        k = list(self.marks["landmark_indices"]).index(mark)
        corners = self.triangles[self.marks["lmk_face_idx"][k]]
        return np.tensordot(self.marks["lmk_b_coords"][k], points[corners], 1)

    def heights(self, expressions):
        """(frames, 2): how far the inner and the outer ends of the eyebrows are raised."""
        raised = [
            np.mean([self.at(m, self.shapes[:, 1]) for m in ends], 0) for ends in (INNER, OUTER)
        ]
        expressions = np.atleast_2d(expressions)
        return expressions @ np.array(raised)[:, : expressions.shape[1]].T
