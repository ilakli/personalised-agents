"""The `train` subcommand: the exported dataset → a LoRA adapter on local
disk, trained on Together AI. Requires TOGETHER_API_KEY (checked before any
work). Uploads only after a typed confirmation, and deletes what it put on
Together once the adapter is verified locally."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.together_client import RemoteUnavailable, TogetherFineTuneClient
from personalised_agents.train.dataset import (
    MAX_LISTED_PROBLEMS,
    estimate_cost,
    load_dataset,
    split_rows,
)
from personalised_agents.train.flow import Flow
from personalised_agents.train.runs import (
    LockHeld,
    RegistryError,
    Run,
    TrainLock,
    load_registry,
    run_identity,
)


def make_client(config: Config) -> TogetherFineTuneClient:
    return TogetherFineTuneClient()


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "train", help="Fine-tune a LoRA adapter on Together AI and download it"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--yes", action="store_true", help="upload without the confirmation prompt")
    parser.add_argument(
        "--keep-remote",
        action="store_true",
        help="keep the trained model on Together after downloading it "
        "(or when --cancel abandons a download that keeps failing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="train again even if this dataset and config already trained",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--status", action="store_true", help="show runs and retry pending deletions, then exit"
    )
    action.add_argument(
        "--cancel", action="store_true", help="cancel the in-flight run and clean up"
    )
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    train = config.train
    try:
        client = make_client(config)
    except MissingSecretError as error:
        print(str(error), file=sys.stderr)
        return 1

    models_dir = Path(train.models_dir)
    try:
        with TrainLock(models_dir / ".train.lock") as lock:
            if lock.stale_cleared:
                print(
                    "Removed a stale lock left by a train process that no longer exists.",
                    file=sys.stderr,
                )
            flow = Flow(
                client=client,
                config=train,
                registry=load_registry(train.models_path),
                registry_path=Path(train.models_path),
                models_dir=models_dir,
            )
            return _dispatch(args, config, flow)
    except (LockHeld, RegistryError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except RemoteUnavailable as error:
        print(
            f"Lost contact with Together ({error}). Progress is saved in {train.models_path}; "
            "anything already running there keeps running. Re-run `train` to continue.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(
            f"\nInterrupted. Progress is saved in {train.models_path}; anything already "
            "running on Together keeps running. Re-run `train` to continue.",
            file=sys.stderr,
        )
        return 130


def _dispatch(args: argparse.Namespace, config: Config, flow: Flow) -> int:
    flow.retry_all_pending()
    if args.status:
        return _status(flow)

    current = flow.registry.in_flight()
    if args.cancel:
        if current is None:
            print("No run is in flight; nothing to cancel.")
            return 0
        return _finish(flow.cancel(current, keep_remote=args.keep_remote))

    dataset_path = Path(args.dataset or config.synthesize.dataset_path)
    if current is not None and current.phase == "uploading" and not flow.adopt_launched_job(current):
        flow.abandon_upload(current)
        current = None
    if current is not None:
        print(f"Resuming run {current.run_id} ({current.phase}).")
        if dataset_path.exists():
            digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
            if digest != current.dataset["sha256"]:
                print(
                    "The dataset has changed since this run was launched; run `train` again "
                    "after it finishes to train on the new one."
                )
        return _finish(flow.drive(current))
    return _new_run(args, config, flow, dataset_path)


def _new_run(args: argparse.Namespace, config: Config, flow: Flow, dataset_path: Path) -> int:
    train = config.train
    if not dataset_path.exists():
        print(f"No dataset at {dataset_path}; run export first.", file=sys.stderr)
        return 1
    dataset, problems = load_dataset(dataset_path)
    if problems:
        print(f"{dataset_path} has {len(problems)} problem(s); nothing was uploaded:", file=sys.stderr)
        for problem in problems[:MAX_LISTED_PROBLEMS]:
            print(f"  {problem}", file=sys.stderr)
        return 1
    _warn_if_stale(config, dataset_path)

    previous = flow.registry.done_with_identity(run_identity(dataset.sha256, train))
    if previous is not None and not args.force:
        print(
            f"This dataset and config already trained: run {previous.run_id}, adapter at "
            f"{previous.adapter_path}. Use --force to train again."
        )
        return 0

    train_rows, validation_rows = split_rows(dataset.rows, train.validation_fraction)
    estimate = estimate_cost(
        train_rows,
        validation_rows,
        epochs=train.epochs,
        n_evals=train.n_evals,
        price_per_million_tokens=train.price_per_million_tokens,
        min_charge_usd=train.min_charge_usd,
    )
    print(f"Base model:  {train.base_model}")
    print(f"Rows:        {len(train_rows)} train / {len(validation_rows)} validation")
    print(f"Tokens:      ~{estimate.billed_tokens:,} billed ({train.epochs} epochs)")
    print(
        f"Cost:        ~${estimate.usd:.2f} (estimate; Together's minimum is "
        f"${train.min_charge_usd:.2f})"
    )
    print("Destination: uploaded to Together AI; deleted after training")
    if not args.yes:
        answer = input("Upload and start training? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing uploaded.")
            return 0

    launched = flow.start_run(
        dataset, train_rows, validation_rows, estimate, keep_remote=args.keep_remote
    )
    if launched.phase == "failed":
        return 1
    return _finish(flow.drive(launched))


def _finish(run: Run) -> int:
    if run.phase == "done":
        if run.adapter_verified:
            print(f"Done. Adapter: {run.adapter_path} (run {run.run_id}, now current).")
        else:
            print(f"Done, but the adapter needs a look before use: {run.adapter_path}")
        return 0
    if run.phase == "cancelled":
        return 0
    return 1  # failed, or a download left for the next invocation


def _status(flow: Flow) -> int:
    registry = flow.registry
    if not registry.runs:
        print("No training runs yet.")
        return 0
    for item in registry.runs:
        marker = "*" if item.run_id == registry.current else " "
        print(f"{marker} {item.run_id}  {item.phase:<11} job={item.job_status or '-':<16} {item.base_model}")
        if item.adapter_path:
            note = "" if item.adapter_verified else " (unverified)"
            print(f"    adapter: {item.adapter_path}{note}")
        if item.error:
            print(f"    error: {item.error}")
        if item.remote.get("kept_reason"):
            print(f"    kept on Together: {item.remote['kept_reason']}")
        if item.phase == "uploading":
            for file_id in (item.training_file_id, item.validation_file_id):
                if file_id:
                    print(
                        f"    STILL ON TOGETHER: file {file_id} (upload interrupted; "
                        "`train` or `train --cancel` deletes it)"
                    )
        for pending in item.remote["pending_deletions"]:
            print(f"    STILL ON TOGETHER: {pending['kind']} {pending['id']} (deletion pending)")
    current = registry.in_flight()
    if current is not None and current.phase == "training":
        try:
            state = flow.client.job(current.job_id)
        except RemoteUnavailable as error:
            print(f"Could not reach Together for a live status ({error}).")
        else:
            print(f"Live: job {current.job_id} is {state.status}. Run `train` to reattach.")
    return 0


def _warn_if_stale(config: Config, dataset_path: Path) -> None:
    dataset_mtime = dataset_path.stat().st_mtime
    for upstream in (Path(config.enrich.decisions_path), Path(config.synthesize.candidates_path)):
        if upstream.exists() and upstream.stat().st_mtime > dataset_mtime:
            print(f"Warning: {upstream} is newer than {dataset_path}; re-run export?", file=sys.stderr)
            return
