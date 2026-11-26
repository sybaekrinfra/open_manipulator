"""Penetration metrics must use valid contact entries, not unused GPU buffer slots."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_audit import ContactAudit


class ContactAuditTests(unittest.TestCase):
    def test_ignores_unreported_buffer_entries(self):
        class View:
            def get_contact_data(self, dt):
                return None, None, None, np.array([[-99.0], [-.0002], [.0001]]), np.array([[2]]), np.array([[1]])
        class Sensor:
            contact_view = View()
        audit = ContactAudit()
        audit.begin_frame(0)
        audit.sample({'left_contact': Sensor(), 'right_contact': Sensor()}, 1/480)
        result = audit.summary()
        self.assertTrue(result['contact_separations_available'])
        self.assertAlmostEqual(result['max_detected_overlap_m'], .0002)
        self.assertEqual(result['frames'][0]['left_contact_points'], 2)

    def test_missing_contact_is_unknown_depth(self):
        audit = ContactAudit()
        audit.begin_frame(0)
        self.assertIsNone(audit.summary()['max_detected_overlap_m'])
        self.assertFalse(audit.summary()['contact_separations_available'])

    def test_substeps_keep_worst_detected_overlap(self):
        class View:
            separation = -.0005
            def get_contact_data(self, dt):
                return None, None, None, np.array([[self.separation]]), np.array([[1]]), np.array([[0]])
        class Sensor:
            def __init__(self): self.contact_view = View()
        sensors = {'left_contact': Sensor(), 'right_contact': Sensor()}
        audit = ContactAudit()
        audit.begin_frame(0)
        audit.sample(sensors, 1/480)
        sensors['left_contact'].contact_view.separation = .0002
        audit.sample(sensors, 1/480)
        self.assertAlmostEqual(audit.summary()['max_detected_overlap_m'], .0005)
