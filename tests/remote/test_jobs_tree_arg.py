"""The jobs tree is selectable, so two runners can serve two disjoint queues."""

from codenames.cli import build_parser


def test_jobs_tree_defaults_to_the_original_queue():
    args = build_parser().parse_args(["job-status"])
    assert args.jobs_tree == "_jobs"


def test_every_remote_command_accepts_a_second_tree():
    for cmd in (["job-submit", "--jobs-tree", "_jobs_b", "--", "causal-steer"],
                ["job-status", "--jobs-tree", "_jobs_b"],
                ["job-logs", "--jobs-tree", "_jobs_b", "--job", "x"],
                ["job-cancel", "--jobs-tree", "_jobs_b", "--job", "x"]):
        assert build_parser().parse_args(cmd).jobs_tree == "_jobs_b"
