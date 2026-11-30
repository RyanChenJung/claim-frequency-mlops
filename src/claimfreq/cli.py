"""CLI contract: every ``claimfreq`` command, with its final name, arguments, and exit codes.

The Airflow DAGs (Role C) and DVC stages (Role A) call these commands inside the ``trainer``
image, so the command line is the only interface they depend on (ADR-0003). Each command
already exists with its final arguments. Commands not implemented yet are stubs that exit with
``EXIT_NOT_IMPLEMENTED`` until their owner replaces the stub with a real implementation, without
changing the command line; ``tests/test_cli.py`` lists the remaining stubs in ``STUBS``.

Exit codes (any nonzero code makes Airflow mark the task failed):

- ``0`` OK.
- ``1`` unexpected error: any unhandled exception. ``main`` prints the traceback to stderr;
  Python's own default for a crash is also 1; also ``monitor`` when every check that ran
  passed but the Evidently snapshot could not be pushed (no traceback).
- ``2`` usage error (argparse's default for bad arguments).
- ``3`` not implemented yet.
- ``10`` a check failed (data validation or a monitoring test), kept distinct from a crash.
  ``main`` turns an uncaught ``schema.SchemaError`` into 10 and prints its message without a
  traceback, so a command can simply let ``validate_frame`` raise.

Every command runs with the repo root as the working directory (docs/contracts.md, Runtime).
Run it as ``claimfreq <command>`` or ``python -m claimfreq <command>``: bare inside an image,
behind ``uv run`` on the host (docs/contracts.md, Runtime).
"""

import argparse
import sys
import traceback
import urllib.error
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from claimfreq.contracts import paths

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3
EXIT_CHECK_FAILED = 10

ROLE_DATA = "Role A (Data)"
ROLE_SERVING = "Role D (Serving and monitoring)"

Handler = Callable[[argparse.Namespace], int]

# Which `monitor` checks run, and what a window without data means (docs/contracts.md, What the
# monitor must catch). Shown by `claimfreq monitor --help`.
MONITOR_SEMANTICS = (
    "No data: no row in prediction_log or in rejected_request_log for the window (and the "
    "--batch-id filter); monitor logs 'no data in window' and exits 0. Rejection rate runs "
    "whenever the window has at least one request. Data drift and prediction drift run only "
    "with at least monitor.min_predictions predictions; otherwise they are reported as "
    "'skipped (too few predictions: n < min_predictions)'. Calibration and live deviance run "
    "only on the predictions that have ground truth; with none, they are reported as 'skipped "
    "(no ground truth yet)'. A skipped check never fails the run: exit 10 if any check that "
    "ran failed; otherwise exit 1 if the Evidently push failed, else 0. No snapshot is pushed "
    "when the drift checks are skipped."
)


def _not_implemented(owner: str) -> Handler:
    """Return a stub handler that names the command's owner and exits 3."""

    def handler(args: argparse.Namespace) -> int:
        print(
            f"{args.command}: not implemented yet — owner: {owner}; see docs/contracts.md",
            file=sys.stderr,
        )
        return EXIT_NOT_IMPLEMENTED

    return handler


def _ingest(args: argparse.Namespace) -> int:
    """Download OpenML 41214, check it, and write the raw-stage parquet file."""
    # Imported here so `--help` and the stubs stay fast and need no pandas or scikit-learn.
    from claimfreq.ingest import CountCheckError, ingest

    try:
        out, n_rows = ingest()
    except CountCheckError as error:
        # Wrong totals are a failed check (exit 10), like a SchemaError, not a crash.
        print(error, file=sys.stderr)
        return EXIT_CHECK_FAILED
    print(f"ingest: wrote {n_rows} policies to {out}")
    return EXIT_OK


def _fake_data(args: argparse.Namespace) -> int:
    """Write schema-valid synthetic clean-stage policies to a parquet file."""
    # Imported here so `--help` and the stubs stay fast and need no pandas or scikit-learn.
    from claimfreq.contracts.api import MAX_POLICY_ID
    from claimfreq.fakes import make_policies

    # Every IDpol must fit the API's policy_id. Checked here, because it depends on two options.
    if args.id_start + args.rows - 1 > MAX_POLICY_ID:
        print(
            f"fake-data: error: --id-start + --rows - 1 must be at most {MAX_POLICY_ID}, "
            "the largest policy_id",
            file=sys.stderr,
        )
        return EXIT_USAGE
    out = args.out or paths.data_path(paths.FAKE)
    out.parent.mkdir(parents=True, exist_ok=True)
    policies = make_policies(args.rows, seed=args.seed, id_start=args.id_start)
    policies.to_parquet(out, index=False)
    print(f"wrote {args.rows} fake policies to {out}")
    return EXIT_OK


def _make_drift(args: argparse.Namespace) -> int:
    """Write all five drift scenario files from the test split, and print their effects."""
    # Imported here so `--help` and the stubs stay fast and need no pandas.
    from claimfreq.make_drift import EffectSizeError, make_drift

    try:
        written, effects = make_drift()
    except EffectSizeError as error:
        # A scenario too weak to trip its monitoring check is a failed check (exit 10).
        print(error, file=sys.stderr)
        return EXIT_CHECK_FAILED
    for out, n_rows in written.items():
        print(f"make-drift: wrote {n_rows} policies to {out}")
    measured = ", ".join(f"{name}={value:.3f}" for name, value in effects.items())
    print(f"make-drift: effects {measured}")
    return EXIT_OK


def _train(args: argparse.Namespace) -> int:
    """Train every candidate and log one parent MLflow run with a child run per candidate."""
    # Imported here so `--help` and the stubs stay fast and need no mlflow.
    from claimfreq.training import train

    parent_run_id = train()
    print(f"train: logged candidate set {parent_run_id}")
    return EXIT_OK


def _monitor(args: argparse.Namespace) -> int:
    """Run the five checks on one window of the logs; exit 10 if any check that ran failed.

    Otherwise exit 1 if the Evidently push failed, else 0.
    """
    # Imported here so `--help` and the stubs stay fast and need no pandas or Evidently.
    from claimfreq.contracts import env
    from claimfreq.contracts.logs import create_all, make_engine
    from claimfreq.contracts.params import load_params
    from claimfreq.monitoring import publish, reference
    from claimfreq.monitoring.checks import run_checks
    from claimfreq.monitoring.window import Window, load_window

    params = load_params().monitor
    window = Window(since=args.since, until=args.until, batch_id=args.batch_id)
    engine = make_engine(env.get(env.MONITORING_DB_URL))
    try:
        create_all(engine)
        data = load_window(engine, window)
    finally:
        engine.dispose()
    if data.is_empty:
        print(f"monitor: no data in window ({window.describe()})")
        return EXIT_OK

    # Only now, so an empty hourly window needs no champion.
    reference_frame, champion_version = reference.load_reference(env.get(env.MLFLOW_TRACKING_URI))
    print(
        f"monitor: {window.describe()}: {data.n_requests} requests, "
        f"{len(data.predictions)} predictions, champion version {champion_version}"
    )
    report = run_checks(data, reference_frame, params)
    for check in report.checks:
        print(f"monitor: {check.line()}")

    # Publishing must not hide a failed check, so its errors are collected, not raised.
    # The alert goes first: it has its own timeout, so a slow Evidently UI cannot delay it.
    publish_errors = []
    if report.failed:
        names = ", ".join(check.name for check in report.failed)
        print(f"monitor: failed checks: {names}", file=sys.stderr)
        webhook_url = env.get(env.ALERT_WEBHOOK_URL)
        if webhook_url:
            try:
                publish.send_alert(webhook_url, publish.alert_message(report.failed, window))
                print("monitor: sent the alert to ALERT_WEBHOOK_URL")
            except Exception as error:
                # The URL is a secret, so the message names the variable, never its value.
                # The HTTP status code is safe to print; str(error) is not, as it can hold the URL.
                status = f" {error.code}" if isinstance(error, urllib.error.HTTPError) else ""
                publish_errors.append(f"could not send the alert: {type(error).__name__}{status}")
        else:
            print("monitor: ALERT_WEBHOOK_URL is not set, so the alert goes to this log only")

    if report.snapshot is None:
        print("monitor: no Evidently snapshot, because the drift checks were skipped")
    else:
        try:
            publish.push_snapshot_with_timeout(
                env.get(env.EVIDENTLY_UI_URL), report.snapshot, window
            )
            print(f"monitor: pushed the snapshot to project {publish.EVIDENTLY_PROJECT!r}")
        except Exception as error:
            publish_errors.append(f"could not push the snapshot: {type(error).__name__}: {error}")

    for message in publish_errors:
        print(f"monitor: {message}", file=sys.stderr)
    if report.failed:
        # A failed check wins over a publishing error, so retraining still triggers.
        return EXIT_CHECK_FAILED
    return EXIT_ERROR if publish_errors else EXIT_OK


def _registry_command(action: Callable[[], str]) -> int:
    """Run a registry action (``register``, ``promote``, ``evaluate-test``).

    Print its report, or exit 10 on a failed check.
    """
    # Imported here so `--help` and the stubs stay fast and need no mlflow.
    from claimfreq.registry import RegistryCheckError

    try:
        print(action())
    except RegistryCheckError as error:
        print(error, file=sys.stderr)
        return EXIT_CHECK_FAILED
    return EXIT_OK


def _register(args: argparse.Namespace) -> int:
    """Register the best candidate of the latest train run as challenger; exit 10 if none."""

    def action() -> str:
        from claimfreq.registry import register

        result = register()
        lines = []
        if result.skipped_parents:
            lines.append(
                f"register: skipped {result.skipped_parents} newer train run(s) that did not "
                f"finish; falling back to candidate set {result.candidate_set}"
            )
        if result.already_registered:
            lines.append(
                f"register: run {result.run_id} (candidate set {result.candidate_set}) is "
                f"already version {result.version} ({result.semver}); nothing registered"
            )
        else:
            lines.append(
                f"register: version {result.version} ({result.semver}, {result.algorithm}) "
                f"from candidate set {result.candidate_set} is the challenger"
            )
        return "\n".join(lines)

    return _registry_command(action)


def _promote(args: argparse.Namespace) -> int:
    """Move the champion alias to ``--version``; exit 10 if that version does not exist."""

    def action() -> str:
        from claimfreq.contracts.model import TAG_SEMVER
        from claimfreq.registry import promote

        result = promote(args.version)
        target, previous = result.target, result.previous
        was = f"version {previous.version}" if previous is not None else "no champion"
        cleared = "; challenger alias cleared" if result.cleared_challenger else ""
        return (
            f"promote: champion is now version {target.version} "
            f"({target.tags.get(TAG_SEMVER, 'no semver')}); was {was}{cleared}. Restart the api "
            "container to serve it."
        )

    return _registry_command(action)


def _evaluate_test(args: argparse.Namespace) -> int:
    """Score the champion on splits/test and log test_* metrics on its run; exit 10 if none."""

    def action() -> str:
        from claimfreq.evaluation import evaluate_test

        result = evaluate_test()
        scores = ", ".join(f"{key} {value:.4f}" for key, value in result.metrics.items())
        return (
            f"evaluate-test: champion version {result.version} ({result.semver}) on the test "
            f"split: {scores}; logged on run {result.run_id}"
        )

    return _registry_command(action)


# argparse types raise ArgumentTypeError: for any other error, argparse would print the
# function's name ("invalid _positive_int value") instead of the message.


def _positive_int(value: str) -> int:
    """argparse type for a count or an id that must be at least 1."""
    try:
        number = int(value)
        if number >= 1:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")


def _seed(value: str) -> int:
    """argparse type for a seed, in the same range as the ``seed`` fields of params.yaml."""
    # Imported here, not at the top, so `--help` and the stubs need no pydantic or sklearn.
    from claimfreq.contracts.params import SEED_MAX

    try:
        number = int(value)
        if 0 <= number <= SEED_MAX:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected an integer from 0 to {SEED_MAX}, got {value!r}")


def _batch_id(value: str) -> str:
    """argparse type for a batch id: at most ``api.MAX_BATCH_ID_LENGTH`` characters."""
    # Imported here, not at the top, so `--help` and the stubs need no pydantic or pandas.
    from claimfreq.contracts.api import MAX_BATCH_ID_LENGTH

    if len(value) <= MAX_BATCH_ID_LENGTH:
        return value
    raise argparse.ArgumentTypeError(
        f"expected at most {MAX_BATCH_ID_LENGTH} characters, got {len(value)}"
    )


def _utc_datetime(value: str) -> datetime:
    """argparse type for an ISO 8601 time, returned timezone-aware in UTC.

    A naive value (no offset) is read as UTC, so a DAG and a developer get the same window.
    """
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an ISO 8601 datetime, got {value!r}") from None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _clean(args: argparse.Namespace) -> int:
    """Cap ClaimNb and Exposure in the raw file and write the clean-stage file."""
    # Imported here so `--help` and the stubs stay fast and need no pandas.
    from claimfreq.clean import clean

    out, n_rows, n_clipped = clean()
    clipped = ", ".join(f"{column} on {count} rows" for column, count in n_clipped.items())
    print(f"clean: wrote {n_rows} policies to {out} (clipped {clipped})")
    return EXIT_OK


def _split(args: argparse.Namespace) -> int:
    """Split the clean-stage file into the train, validation, and test files."""
    # Imported here so `--help` and the stubs stay fast and need no pandas or scikit-learn.
    from claimfreq.split import split

    for out, n_rows in split().items():
        print(f"split: wrote {n_rows} policies to {out}")
    return EXIT_OK


def _send_traffic(args: argparse.Namespace) -> int:
    """Replay a test or drift file through the API, then write ground truth for scored rows."""
    # Imported here so `--help` and the stubs stay fast and need no pandas or httpx.
    from claimfreq.send_traffic import TrafficError, send_traffic

    try:
        counts = send_traffic(args.source, batch_id=args.batch_id)
    except TrafficError as error:
        # A failed run, not a bug: the message says what went wrong, without a traceback.
        print(f"send-traffic: error: {error}", file=sys.stderr)
        return EXIT_ERROR
    print(
        f"send-traffic: {counts.batches} batches ({counts.scored_batches} scored with HTTP 200, "
        f"{counts.rejected_batches} rejected with HTTP 422); {counts.scored_policies} policies "
        f"scored, {counts.rejected_policies} rejected; {counts.ground_truth_rows} ground_truth rows"
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with every subcommand of the CLI contract."""
    parser = argparse.ArgumentParser(
        prog="claimfreq",
        description="Claim-frequency MLOps pipeline. Data paths are relative to DATA_DIR "
        "(default: data); tunable values come from params.yaml.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(
        name: str, help_text: str, handler: Handler, epilog: str | None = None
    ) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text, description=help_text, epilog=epilog)
        command.set_defaults(handler=handler)
        return command

    # Role A (Data): DVC stages.
    add(
        "ingest",
        "Download OpenML dataset 41214 and write raw/freMTPL2freq.parquet (raw stage).",
        _ingest,
    )
    add(
        "clean",
        "Read raw/, cap ClaimNb and Exposure, and write processed/policies.parquet.",
        _clean,
    )
    add(
        "split",
        "Read processed/ and write splits/train, splits/validation, and splits/test parquet.",
        _split,
    )
    add(
        "make-drift",
        "Read splits/test.parquet and write all five drift/<scenario>.parquet files.",
        _make_drift,
    )

    # Role B (Modeling): Airflow tasks, plus promote (run by a human).
    add(
        "train",
        "Train candidates on splits/train, evaluate on splits/validation, and log each as a "
        "child run of one parent MLflow run per invocation.",
        _train,
    )
    add(
        "register",
        "Register the best candidate of the latest train run by selection_metric with alias "
        "'challenger', its tags, and the reference dataset, and log its comparison with the "
        "'champion'.",
        _register,
    )
    promote = add(
        "promote",
        "Move the 'champion' alias to a registered model version (a human decision).",
        _promote,
    )
    promote.add_argument(
        "--version", type=_positive_int, required=True, metavar="N", help="registry version"
    )
    add(
        "evaluate-test",
        "Evaluate the champion on splits/test and log test_* metrics.",
        _evaluate_test,
    )

    # Role A (Data) owns send-traffic: it replays Role A's test and drift files through the API.
    send_traffic = add(
        "send-traffic",
        "POST a data source to the API in batches of traffic.batch_size, then write "
        "ground_truth for the scored rows. Exit 0 when every batch got HTTP 200 or 422 (the "
        "counts are printed); exit 1 on connection errors or 5xx after retries.",
        _send_traffic,
    )
    send_traffic.add_argument(
        "--source",
        required=True,
        choices=["test", *(scenario.value for scenario in paths.DriftScenario)],
        help="'test' for splits/test.parquet, or a drift scenario for drift/<scenario>.parquet",
    )
    send_traffic.add_argument(
        "--batch-id",
        type=_batch_id,
        metavar="ID",
        help="id of this run, sent as batch_id with every request (at most 64 chars; default: "
        "<source>-<UTC time>, e.g. portfolio_shift-20261201T153000Z)",
    )
    monitor = add(
        "monitor",
        "Compare logged predictions, ground truth, and rejections with the champion's "
        "reference dataset; push results to the Evidently UI; exit 10 if any check that ran "
        "failed and post to ALERT_WEBHOOK_URL if set.",
        _monitor,
        epilog=MONITOR_SEMANTICS,
    )
    monitor.add_argument(
        "--since",
        type=_utc_datetime,
        metavar="ISO",
        help="start of the received_at window, inclusive (ISO 8601; naive means UTC; "
        "default: unbounded)",
    )
    monitor.add_argument(
        "--until",
        type=_utc_datetime,
        metavar="ISO",
        help="end of the received_at window, exclusive (ISO 8601; naive means UTC; "
        "default: unbounded)",
    )
    monitor.add_argument(
        "--batch-id",
        type=_batch_id,
        metavar="ID",
        help="only the requests of the send-traffic run with this batch_id (default: all runs)",
    )

    # Contracts: works now.
    fake_data = add(
        "fake-data",
        "Write schema-valid synthetic clean-stage policies to a parquet file.",
        _fake_data,
    )
    fake_data.add_argument(
        "--rows", type=_positive_int, required=True, metavar="N", help="number of policies"
    )
    fake_data.add_argument(
        "--seed", type=_seed, default=0, metavar="S", help="random seed, 0 to 2**32 - 1"
    )
    fake_data.add_argument(
        "--id-start",
        type=_positive_int,
        default=1,
        metavar="ID",
        help="first IDpol (default: 1); give each fake split its own range of ids",
    )
    fake_data.add_argument(
        "--out",
        type=Path,
        metavar="PATH",
        help="output parquet path (default: DATA_DIR/fake/policies.parquet)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` (default: ``sys.argv[1:]``), run the command, and return its exit code.

    A usage error exits 2 through argparse's ``SystemExit``. An uncaught ``SchemaError`` is a
    failed check: its message (every violation) goes to stderr without a traceback, and the
    exit code is ``EXIT_CHECK_FAILED`` (10). Any other exception is a crash: its traceback goes
    to stderr and the exit code is ``EXIT_ERROR`` (1), never 10, so a bug is not mistaken for a
    failed check.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except Exception as error:
        # Imported here, like the handlers' own imports, so `--help` and the stubs need no
        # pandas. Whatever raised a SchemaError has already imported the module.
        from claimfreq.contracts.schema import SchemaError

        if isinstance(error, SchemaError):
            print(error, file=sys.stderr)
            return EXIT_CHECK_FAILED
        traceback.print_exc()
        return EXIT_ERROR
