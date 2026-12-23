import unittest

import numpy as np

from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.camera.keyframes import CameraKeyframe, CameraKeyframeTrack
from phanimlib.constants import DEG


def make_frame():
    return CameraFrame()


def angles_in_degrees(frame):
    return frame.get_euler_angles() / DEG


class CameraKeyframeTrackTests(unittest.TestCase):
    def test_frame_is_untouched_until_the_first_keyframe(self):
        frame = make_frame().reorient(theta_degrees=25)
        track = CameraKeyframeTrack()

        track.apply(frame, 4.0)
        self.assertAlmostEqual(angles_in_degrees(frame)[0], 25, places=4)

        track.add(CameraKeyframe(time=2.0, theta=80))
        track.apply(frame, 1.0)
        self.assertAlmostEqual(angles_in_degrees(frame)[0], 25, places=4)

    def test_track_holds_the_last_pose_after_the_last_keyframe(self):
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, theta=0))
        track.add(CameraKeyframe(time=1.0, theta=90))

        track.apply(frame, 5.0)

        self.assertAlmostEqual(angles_in_degrees(frame)[0], 90, places=4)

    def test_keyframes_are_sorted_unique_and_clearable(self):
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=3.0, theta=10))
        track.add(CameraKeyframe(time=1.0, theta=0))

        self.assertEqual([kf.time for kf in track.keyframes], [1.0, 3.0])
        self.assertAlmostEqual(track.start_time, 1.0)
        self.assertAlmostEqual(track.end_time, 3.0)
        with self.assertRaises(ValueError):
            track.add(CameraKeyframe(time=1.0, theta=90))

        track.clear()
        self.assertEqual(len(track), 0)
        self.assertIsNone(track.start_time)

    def test_rotation_moves_monotonically_between_keyframes(self):
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, theta=0))
        track.add(CameraKeyframe(time=1.0, theta=120))

        values = []
        for time in np.linspace(0, 1, 11):
            track.apply(frame, time)
            values.append(angles_in_degrees(frame)[0])

        self.assertTrue(np.all(np.diff(values) > 0))
        self.assertAlmostEqual(values[0], 0, places=4)
        # smooth(0.5) is exactly 0.5
        self.assertAlmostEqual(values[5], 60, places=4)
        self.assertAlmostEqual(values[-1], 120, places=4)

    def test_rotation_takes_the_shorter_way_around(self):
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, theta=170))
        track.add(CameraKeyframe(time=2.0, theta=-170))

        track.apply(frame, 1.0)

        self.assertAlmostEqual(abs(angles_in_degrees(frame)[0]), 180, places=4)

    def test_polar_angle_does_not_wrap(self):
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, phi=10))
        track.add(CameraKeyframe(time=2.0, phi=170))

        track.apply(frame, 1.0)

        self.assertAlmostEqual(angles_in_degrees(frame)[1], 90, places=4)

    def test_center_and_height_interpolate_without_wrapping(self):
        # Values past 360 must not be treated as angles.
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, center=[0, 0, 0], height=8.0))
        track.add(CameraKeyframe(time=2.0, center=[400, 2, 0], height=200.0))

        track.apply(frame, 1.0)

        np.testing.assert_allclose(frame.get_center(), [200.0, 1.0, 0.0], atol=1e-4)
        self.assertAlmostEqual(frame.get_height(), 104.0, places=4)

    def test_unused_channels_are_not_touched(self):
        frame = make_frame().move_to([1.0, 2.0, 0.0])
        height_before = frame.get_height()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, theta=0))
        track.add(CameraKeyframe(time=1.0, theta=90))

        track.apply(frame, 0.5)

        np.testing.assert_allclose(frame.get_center(), [1.0, 2.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(frame.get_height(), height_before, places=6)

    def test_partial_keyframe_uses_the_other_channel(self):
        frame = make_frame()
        track = CameraKeyframeTrack()
        track.add(CameraKeyframe(time=0.0, theta=60))
        track.add(CameraKeyframe(time=1.0, phi=45))

        track.apply(frame, 1.0)

        angles = angles_in_degrees(frame)
        self.assertAlmostEqual(angles[0], 60, places=4)
        self.assertAlmostEqual(angles[1], 45, places=4)


if __name__ == "__main__":
    unittest.main()
