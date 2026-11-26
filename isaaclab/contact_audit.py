"""Sample GPU contact separations for diagnosing pen/finger interpenetration."""

import numpy as np


def host_array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)


class ContactAudit:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rows = []
        self.current = None

    def begin_frame(self, tick):
        self.current = {'frame': tick, 'left_min_separation_m': None, 'right_min_separation_m': None,
                        'left_contact_points': 0, 'right_contact_points': 0}
        self.rows.append(self.current)

    def sample(self, scene, dt):
        if self.current is None:
            return
        for side in ('left', 'right'):
            _, _, _, distances, counts, starts = scene[f'{side}_contact'].contact_view.get_contact_data(dt)
            counts, starts = host_array(counts).ravel(), host_array(starts).ravel()
            if not counts.any():
                continue
            distances = host_array(distances).ravel()
            for count, start in zip(counts, starts):
                count, start = int(count), int(start)
                if count <= 0:
                    continue
                if start < 0 or start + count > len(distances):
                    raise RuntimeError('Contact detail buffer is insufficient for penetration audit')
                separation = float(np.min(distances[start:start+count]))
                key = f'{side}_min_separation_m'
                previous = self.current[key]
                self.current[key] = separation if previous is None else min(previous, separation)
                self.current[f'{side}_contact_points'] += count

    def summary(self):
        separations = [row[f'{side}_min_separation_m'] for row in self.rows for side in ('left', 'right')
                       if row[f'{side}_min_separation_m'] is not None]
        return {'contact_separations_available': bool(separations),
                'max_detected_overlap_m': max(0.0, -min(separations)) if separations else None,
                'note': 'PhysX contact separation sampled every physics substep. This is collider overlap, '
                        'not visual mesh intersection; no reported contacts does not prove no tunneling.',
                'frames': self.rows}
