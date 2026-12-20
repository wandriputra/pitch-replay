import sys

from pitch_replay.app.jobs import Job, JobQueue, parse_progress, worker_argv


def test_parse_progress():
    assert parse_progress("detect: 0/12") == ("detect", 0, 12)
    assert parse_progress("detect (3.2s): 12/12") == ("detect", 12, 12)
    assert parse_progress("torso colours: 1/3\n") == ("torso colours", 1, 3)
    assert parse_progress("hello") is None


def test_worker_argv():
    argv = worker_argv("v.mp4", "c.json", "out", "s.json")
    assert argv[:3] == [sys.executable, "-m", "pitch_replay.app.worker"]
    assert argv[3:] == ["v.mp4", "c.json", "out", "s.json"]


def script(*lines, code=0, err=None):
    body = "".join(f"print({line!r}, flush=True);" for line in lines)
    if err:
        body += f"import sys; sys.stderr.write({err!r});"
    return [sys.executable, "-c", body + f"raise SystemExit({code})"]


def test_queue_runs_jobs_in_order():
    q = JobQueue()
    events = []

    def job(key, argv):
        return Job(
            key,
            argv,
            on_progress=lambda s, i, n: events.append((key, "progress", s, i, n)),
            on_done=lambda code, err: events.append((key, "done", code, err)),
        )

    q.submit(job("a", script("detect: 0/2", "detect (1.0s): 2/2")))
    q.submit(job("b", script("roles: 0/1")))
    assert q.wait_idle(20)
    q.close()
    assert events == [
        ("a", "progress", "detect", 0, 2),
        ("a", "progress", "detect", 2, 2),
        ("a", "done", 0, None),
        ("b", "progress", "roles", 0, 1),
        ("b", "done", 0, None),
    ]
    assert q.busy_key is None and q.pending_keys() == []


def test_queue_failed_job_reports_last_stderr_line():
    q = JobQueue()
    done = []
    q.submit(Job("a", script(code=1, err="Traceback\nCalibrationError: keyframe 5\n"),
                 lambda *a: None, lambda c, e: done.append((c, e))))  # fmt: skip
    q.submit(Job("b", script(), lambda *a: None, lambda c, e: done.append((c, e))))
    assert q.wait_idle(20)
    q.close()
    assert done == [(1, "CalibrationError: keyframe 5"), (0, None)]


def test_queue_reports_unstartable_command():
    q = JobQueue()
    done = []
    q.submit(
        Job(
            "a", ["/no/such/program"], lambda *a: None, lambda c, e: done.append((c, e))
        )
    )
    assert q.wait_idle(20)
    q.close()
    assert done[0][0] != 0 and done[0][1]
