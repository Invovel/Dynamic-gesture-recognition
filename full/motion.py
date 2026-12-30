"""Geometry shared by 3-D motion capture and the smaller 2-D camera tracks."""
import numpy as np


def path_statistics(track):
    """Input has shape (time, landmarks, axes), relative to the first observation."""
    delta = np.diff(track, axis=0)
    length = np.linalg.norm(delta, axis=-1).sum(axis=0)
    if track.shape[-1] == 3:
        swept = np.cross(track[:-1], track[1:])
    else:
        x, y = track.transpose(2, 0, 1)
        swept = x[:-1]*y[1:] - x[1:]*y[:-1]
    return [track[-1], length, np.ptp(track, axis=0), track.std(axis=0),
            track.min(axis=0), track.max(axis=0), np.abs(delta).sum(axis=0),
            delta.max(axis=0), delta.min(axis=0),
            np.linalg.norm(track[-1], axis=-1) / np.maximum(.01, length),
            swept.sum(axis=0), np.abs(swept).sum(axis=0),
            track / np.maximum(.05, length[:, None])]


def motion_features(points, center, anchors, scale):
    """Summarize translation, finger articulation and shape over eight observed knots."""
    absolute = (points - points[0]) / scale
    relative = (points - center[:, None]) / scale
    if points.shape[-1] == 3:
        # SHREC: wrist, fingertips and the centroid of all 22 joints.
        def tracks(p):
            return np.concatenate([p[:, [0, 5, 9, 13, 17, 21]], p.mean(axis=1, keepdims=True)], axis=1)
        absolute, relative = tracks(absolute), tracks(relative)
    else:
        relative = relative[:, 1:]  # exclude palm relative to itself
    i, j = np.triu_indices(len(anchors), 1)
    ref = points[:, anchors]
    distances = np.linalg.norm(ref[:, i] - ref[:, j], axis=-1) / scale
    delta = np.diff(distances, axis=0)
    parts = path_statistics(absolute) + path_statistics(relative-relative[0])
    parts.extend([distances.mean(axis=0), distances[0], distances[-1],
                  distances[-1]-distances[0], distances.std(axis=0), np.ptp(distances, axis=0),
                  delta.min(axis=0), delta.max(axis=0), relative[[0, 4, 7]]])
    return np.concatenate([part.ravel() for part in parts])
