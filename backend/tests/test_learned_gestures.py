"""Tests for the learned (user-taught) gesture classifier."""

import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cammy.common.learned_gestures import NEUTRAL, LearnedGestures, hand_features
from cammy.common.types import GestureType, HandType

try:
    from fastapi.testclient import TestClient
    HAVE_CLIENT = True
except Exception:  # pragma: no cover
    HAVE_CLIENT = False


def make_hand(kind, rnd=None, scale=0.2, angle=0.0, at=(0.5, 0.6), noise=0.004):
    """Synthetic landmarks (image coordinates) of a few distinct hand shapes."""
    rnd = rnd or random.Random(0)
    pts = np.zeros((21, 2))
    # base: knuckles across, fingers straight up (y negative = up)
    for finger, base in zip(range(5), (1, 5, 9, 13, 17)):
        x = (finger - 2) * 0.25
        length = {"point": [0.5, 1.4, 0.3, 0.3, 0.3], "fist": [0.4] * 5, "open": [0.7] * 5}[kind][finger]
        for j in range(4):
            pts[base + j] = (x, -(0.9 + j * length / 3.0))
    pts[9] = (0.0, -1.0)  # middle finger knuckle: scale reference
    pts += np.array([[rnd.gauss(0, noise), rnd.gauss(0, noise)] for _ in range(21)]) / scale
    c, s = math.cos(angle), math.sin(angle)
    pts = pts @ np.array([[c, -s], [s, c]]).T * scale
    pts += np.array(at)
    return [[float(x), float(y), 0.0] for x, y in pts]


class TestFeatures(unittest.TestCase):
    def test_unusable_landmarks(self):
        self.assertIsNone(hand_features([]))
        self.assertIsNone(hand_features([[0.5, 0.5, 0]] * 21))  # no hand size

    def test_invariant_to_position_scale_and_rotation(self):
        base = hand_features(make_hand("point", noise=0.0))
        moved = hand_features(make_hand("point", noise=0.0, at=(0.2, 0.3), scale=0.1, angle=0.7))
        self.assertLess(float(np.linalg.norm(base - moved)), 1e-6)

    def test_shapes_differ(self):
        a = hand_features(make_hand("point", noise=0.0))
        b = hand_features(make_hand("fist", noise=0.0))
        self.assertGreater(float(np.linalg.norm(a - b)), 0.5)


class TestThumbDirection(unittest.TestCase):
    def _taught(self, tmp):
        """Teach thumbs_up (a fist with the thumb up) and a pointing hand."""
        lg = LearnedGestures(Path(tmp) / "s.json", min_samples=10)
        rnd = random.Random(1)
        for _ in range(12):
            lg.add_sample("thumbs_up", make_hand("fist", rnd))
            lg.add_sample("pointing", make_hand("point", rnd))
        return lg

    def test_upside_down_thumb_is_thumbs_down_even_if_only_up_was_taught(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = self._taught(tmp)
            self.assertEqual(lg.predict(make_hand("fist", angle=0.0))[0], GestureType.THUMBS_UP)
            self.assertEqual(lg.predict(make_hand("fist", angle=math.pi))[0], GestureType.THUMBS_DOWN)

    def test_other_gestures_are_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = self._taught(tmp)
            self.assertEqual(lg.predict(make_hand("point", angle=math.pi))[0], GestureType.POINTING)


class TestAtomicState(unittest.TestCase):
    def test_predicting_while_another_thread_clears_never_raises(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            lg = LearnedGestures(Path(tmp) / "s.json", min_samples=10)
            rnd = random.Random(2)
            for _ in range(12):
                lg.add_sample("pointing", make_hand("point", rnd))
                lg.add_sample("fist", make_hand("fist", rnd))
            errors, stop = [], threading.Event()

            def predict():
                hand = make_hand("point", noise=0.0)
                while not stop.is_set():
                    try:
                        lg.predict(hand)
                    except Exception as e:  # pragma: no cover
                        errors.append(e)

            th = threading.Thread(target=predict)
            th.start()
            for _ in range(15):
                lg.clear("fist")
                for _ in range(12):
                    lg.add_sample("fist", make_hand("fist", rnd))
            stop.set()
            th.join()
        self.assertEqual(errors, [])


class TestLearned(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "samples.json"
        self.rnd = random.Random(3)

    def teach(self, model, kind, gesture, n=15, **kw):
        for _ in range(n):
            self.assertTrue(model.add_sample(gesture, make_hand(kind, self.rnd, **kw)))

    def test_identical_samples_do_not_inflate_the_rejection_threshold(self):
        # a recording of a still hand repeats the same vector: copies of one sample are its
        # nearest neighbours at distance 0, the other class must not stand in for them
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing", noise=0.0)
        self.teach(m, "fist", "fist", noise=0.0)
        matrix, labels, reject = m._state
        separation = float(np.linalg.norm(matrix[labels.index("pointing")] - matrix[labels.index("fist")]))
        self.assertGreater(3.0 * separation, 0.6)  # the old code would have used this
        self.assertEqual(reject, 0.6)  # the floor: examples are 0 apart from each other

    def test_inactive_until_two_gestures_are_taught(self):
        m = LearnedGestures(self.path)
        self.assertIsNone(m.predict(make_hand("point")))
        self.teach(m, "point", "pointing")
        self.assertFalse(m.active)
        self.teach(m, "fist", "fist")
        self.assertTrue(m.active)

    def test_predicts_taught_gestures_at_any_position_scale_and_angle(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        self.teach(m, "fist", "fist")
        self.teach(m, "open", "open_palm")
        for kind, expect in (("point", GestureType.POINTING), ("fist", GestureType.FIST), ("open", GestureType.OPEN_PALM)):
            got, conf = m.predict(make_hand(kind, self.rnd, at=(0.3, 0.4), scale=0.13, angle=0.5))
            self.assertEqual(got, expect)
            self.assertGreater(conf, 0.9)

    def test_unlike_anything_taught_is_not_forced_into_a_gesture(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        self.teach(m, "fist", "fist")
        weird = make_hand("open", self.rnd)  # never taught
        self.assertIsNone(m.predict(weird))

    def test_neutral_class_maps_to_none(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        self.teach(m, "open", NEUTRAL)
        got, _ = m.predict(make_hand("open", self.rnd))
        self.assertEqual(got, GestureType.NONE)

    def test_clearing_a_gesture_cancels_its_recording(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        self.assertTrue(m.start_capture("pointing", frames=40))
        m.clear("pointing")
        self.assertIsNone(m.capture_status())
        m.offer_frame(make_hand("point", self.rnd))  # a frame arriving after the clear
        self.assertEqual(m.counts().get("pointing", 0), 0)

    def test_clearing_another_gesture_keeps_the_recording(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        m.start_capture("fist", frames=5)
        m.clear("pointing")
        self.assertEqual(m.capture_status()["gesture"], "fist")

    def test_samples_persist_and_can_be_cleared(self):
        m = LearnedGestures(self.path)
        self.teach(m, "point", "pointing")
        self.teach(m, "fist", "fist")
        again = LearnedGestures(self.path)
        self.assertEqual(again.counts(), {"pointing": 15, "fist": 15})
        self.assertTrue(again.active)
        again.clear("fist")
        self.assertFalse(again.active)
        self.assertEqual(LearnedGestures(self.path).counts(), {"pointing": 15})

    def test_invalid_names_and_landmarks_are_rejected(self):
        m = LearnedGestures(self.path)
        self.assertFalse(m.add_sample("not_a_gesture", make_hand("fist")))
        self.assertFalse(m.add_sample("none", make_hand("fist")))
        self.assertFalse(m.add_sample("fist", []))

    def test_capture_collects_the_requested_frames(self):
        m = LearnedGestures(self.path)
        self.assertTrue(m.start_capture("fist", 5))
        self.assertEqual(m.capture_status(), {"gesture": "fist", "frames_left": 5})
        for _ in range(8):
            m.offer_frame(make_hand("fist", self.rnd))
        self.assertIsNone(m.capture_status())
        self.assertEqual(m.counts(), {"fist": 5})
        self.assertFalse(m.start_capture("bogus", 5))

    def test_corrupt_file_is_ignored(self):
        self.path.write_text("not json")
        self.assertEqual(LearnedGestures(self.path).counts(), {})


class TestPipelineIntegration(unittest.TestCase):
    def test_classifier_prefers_taught_gestures_and_falls_back(self):
        from cammy.hand_pipeline import GestureClassifier

        with tempfile.TemporaryDirectory() as d:
            m = LearnedGestures(Path(d) / "s.json")
            rnd = random.Random(5)
            for _ in range(15):
                m.add_sample("peace", make_hand("point", rnd))  # taught: this shape is "peace"
                m.add_sample("fist", make_hand("fist", rnd))
            clf = GestureClassifier(use_builtin=False, learned=m)
            gesture, _ = clf.classify(make_hand("point", rnd), HandType.RIGHT)
            self.assertEqual(gesture, GestureType.PEACE)
            # unlike anything taught: the rule-based classifier answers
            plain = GestureClassifier(use_builtin=False)
            weird = make_hand("open", rnd)
            self.assertEqual(clf.classify(weird, HandType.RIGHT), plain.classify(weird, HandType.RIGHT))


@unittest.skipUnless(HAVE_CLIENT, "fastapi test client not available")
class TestGestureSampleEndpoints(unittest.TestCase):
    def setUp(self):
        from cammy.server import RestAPI

        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

        class Pipeline:
            learned = LearnedGestures(Path(self.dir.name) / "s.json")

        self.pipeline = Pipeline()
        api = RestAPI()
        api.set_dependencies(hand_pipeline=self.pipeline)
        self.client = TestClient(api.create_app())

    def test_status_capture_and_clear(self):
        r = self.client.get("/api/gestures/samples")
        self.assertEqual(r.json(), {"samples": {}, "active": False, "capture": None})
        r = self.client.post("/api/gestures/samples/fist/capture?frames=3")
        self.assertEqual(r.status_code, 202)
        self.assertEqual(self.client.get("/api/gestures/samples").json()["capture"],
                         {"gesture": "fist", "frames_left": 3})
        for _ in range(3):
            self.pipeline.learned.offer_frame(make_hand("fist"))
        self.assertEqual(self.client.get("/api/gestures/samples").json()["samples"], {"fist": 3})
        self.assertEqual(self.client.delete("/api/gestures/samples/fist").status_code, 200)
        self.assertEqual(self.client.get("/api/gestures/samples").json()["samples"], {})

    def test_validation(self):
        self.assertEqual(self.client.post("/api/gestures/samples/nonsense/capture").status_code, 400)
        self.assertEqual(self.client.post("/api/gestures/samples/fist/capture?frames=0").status_code, 400)
        self.assertEqual(self.client.delete("/api/gestures/samples/nonsense").status_code, 400)

    def test_without_pipeline(self):
        from cammy.server import RestAPI

        client = TestClient(RestAPI().create_app())
        self.assertEqual(client.get("/api/gestures/samples").status_code, 503)


if __name__ == "__main__":
    unittest.main()
