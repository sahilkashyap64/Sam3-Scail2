import unittest

from scail_pipeline.models import JobRecord
from scail_pipeline.timing import calculate_timing, estimate_generation


def command(width=480, height=832, frames=61, steps=16, solver="dpm++"):
    return [
        "python",
        "generate.py",
        "--sample-solver",
        solver,
        "--sample-steps",
        str(steps),
        "--target-w",
        str(width),
        "--target-h",
        str(height),
        "--max-frames",
        str(frames),
    ]


class TimingTests(unittest.TestCase):
    def test_completed_timing_separates_full_stalled_gap(self):
        job = JobRecord(
            id="job",
            project_id="p",
            kind="scail",
            status="succeeded",
            started_at=100.0,
            finished_at=1300.0,
        )
        events = [
            {"timestamp": 200.0, "progress": 0.1},
            {"timestamp": 1000.0, "progress": 0.2},
            {"timestamp": 1200.0, "progress": 0.9},
        ]

        timing = calculate_timing(job, events)

        self.assertEqual(timing["elapsed_seconds"], 1200.0)
        self.assertEqual(timing["stalled_seconds"], 800.0)
        self.assertEqual(timing["active_seconds"], 400.0)

    def test_running_elapsed_uses_supplied_now(self):
        job = JobRecord(
            id="job",
            project_id="p",
            kind="scail",
            status="running",
            started_at=100.0,
        )

        timing = calculate_timing(job, [], now=145.5)

        self.assertEqual(timing["elapsed_seconds"], 45.5)

    def test_exact_history_uses_median_active_duration(self):
        estimate, count = estimate_generation(
            command(),
            [(command(), 2700.0), (command(), 3000.0)],
        )
        self.assertEqual((estimate, count), (2850.0, 2))

    def test_scaled_history_uses_complexity_ratio(self):
        estimate, count = estimate_generation(
            command(width=960),
            [(command(width=480), 2700.0)],
        )
        self.assertEqual((estimate, count), (5400.0, 1))

    def test_history_skips_malformed_and_different_solver(self):
        estimate, count = estimate_generation(
            command(),
            [(["bad"], 10.0), (command(solver="unipc"), 2700.0)],
        )
        self.assertEqual((estimate, count), (None, 0))

    def test_recorded_generation_timing(self):
        job = JobRecord(
            id="e93f5312494f486887aedbeff0b5400f",
            project_id="p",
            kind="scail",
            status="succeeded",
            started_at=1785940888.812063,
            finished_at=1785951230.407831,
        )
        timestamps = [
            1785940888.843317,
            1785940890.584360,
            1785940892.077371,
            1785940896.667409,
            1785941072.397185,
            1785948693.068332,
            1785948789.582902,
            1785948903.558051,
            1785949036.078010,
            1785949171.698522,
            1785949313.288831,
            1785949467.459518,
            1785949926.316304,
            1785950076.376485,
            1785950244.884000,
            1785950422.651000,
            1785950607.959000,
            1785950797.176000,
            1785950989.716487,
            1785951188.705664,
            1785951229.763909,
            1785951230.193196,
            1785951230.404416,
        ]

        timing = calculate_timing(job, [{"timestamp": value} for value in timestamps])

        self.assertAlmostEqual(timing["elapsed_seconds"], 10341.6, delta=0.1)
        self.assertAlmostEqual(timing["stalled_seconds"], 7620.7, delta=0.1)
        self.assertAlmostEqual(timing["active_seconds"], 2720.9, delta=0.2)


if __name__ == "__main__":
    unittest.main()
