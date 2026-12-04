# claim-frequency-mlops

End-to-end MLOps pipeline that predicts the expected number of motor insurance claims per policy per year, built on the French motor third-party liability dataset `freMTPL2freq`.

Final project for **ADSP 32021 Machine Learning Operations and Inference Engineering** (University of Chicago, Autumn 2026), Group 2.

> **Status:** every command is implemented. The steps in [Run it locally](#run-it-locally) run the whole pipeline on one machine.
>
> - [Project scope](docs/scope.md): what we build, what we don't, roles, and timeline
> - [Contracts](docs/contracts.md): every handoff between roles, and the [dev setup](docs/contracts.md#dev-setup)
> - [Architecture decision records](docs/adr/): why each major choice was made
> - [Glossary](GLOSSARY.md): shared insurance and MLOps vocabulary
> - [Challenges log](docs/challenges.md): engineering problems we hit and how we fixed them

## Problem

Predict annual claim frequency (`ClaimNb / Exposure`) from driver, vehicle, and region attributes, so an insurer can price premiums accurately and detect shifts in portfolio risk.

## Data

- Source: [OpenML dataset 41214](https://www.openml.org/d/41214) (`freMTPL2freq`), CC0 license, 678,013 policies, 12 columns.
- OpenML 41214 contains the same 678,013 policies (identical `IDpol` set and order) with identical `ClaimNb` and rating factors as the [Kaggle copy](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims) named in our proposal; both derive from the pre-2022 [CASdatasets](https://github.com/dutangc/CASdatasets) `freMTPL2freq`. Differences: OpenML encodes `Region` as INSEE codes (`R11`–`R94`), while the Kaggle copy uses region names and merges R41 (Lorraine) into "Nord-Pas-de-Calais"; Kaggle's `Exposure` is rounded to 9 decimals.
- Datasheet and EDA: [docs/datasheet.md](docs/datasheet.md); plots and summary numbers in [docs/eda/](docs/eda/).

## Stack

| Concern | Tool | Where |
|---|---|---|
| Orchestration | Apache Airflow 3.4 (DockerOperator) | <http://localhost:8080> |
| Data versioning | DVC, with a DagsHub remote | `dvc.yaml`, `dvc.lock` |
| Experiment tracking and model registry | MLflow 3.18 | <http://localhost:5001> |
| AutoML | FLAML | inside `claimfreq train` |
| Serving | FastAPI in Docker | <http://localhost:8000/docs> |
| Monitoring | Evidently | <http://localhost:8001> |

## Architecture

Every pipeline step is a `claimfreq` command in the `trainer` image, except `dvc_repro`, which runs `dvc repro` in it; Airflow runs that image with DockerOperator ([ADR-0003](docs/adr/0003-airflow-with-docker-operator.md)). Humans make the two decisions, `promote` and `evaluate-test` ([ADR-0007](docs/adr/0007-semver-and-human-promotion.md)); in the demo they also trigger the DAGs and run `send-traffic`.

```mermaid
flowchart LR
    openml[("OpenML 41214")]
    subgraph dvc["DVC stages, dvc.yaml / dvc.lock (A)"]
        ingest["ingest"] --> clean["clean"] --> split["split"] --> drift["make-drift<br/>5 drift scenarios"]
    end
    openml --> ingest
    dvc -. "manual dvc push / pull,<br/>personal token" .-> dagshub[("DagsHub remote")]

    subgraph airflow["Airflow (C)"]
        tdag["training DAG, manual<br/>dvc_repro → train → register"]
        mdag["monitor DAG, hourly<br/>monitor → retrain_on_drift → monitor_failed"]
    end
    image[["trainer image (C)<br/>claimfreq CLI"]]
    tdag -- DockerOperator --> image
    mdag -- DockerOperator --> image
    image -. "dvc_repro" .-> dvc
    split -- "splits/train, validation" --> image

    subgraph mlflow["MLflow (C)"]
        runs[("experiment claim-frequency<br/>train (B): constant, GLM, LightGBM, FLAML")]
        registry[("registry claim-frequency<br/>register (B): @challenger<br/>promote (B): @champion")]
    end
    image -- "train: runs, metrics, models" --> runs
    image -- "register: version + reference dataset" --> registry
    human(["human"]) -- "promote --version N" --> registry
    evaluate["evaluate-test (B)<br/>test_* on the champion's run"]
    human --> evaluate
    split -- "splits/test" --> evaluate
    registry -- "@champion" --> evaluate

    subgraph serving["Serving and monitoring (D)"]
        api["FastAPI api<br/>/predict /health /model-info"]
        evidently["Evidently UI"]
        alert["alert: red DAG run on any failure,<br/>Discord webhook (if set) when a check fails"]
    end
    postgres[("Postgres (C)<br/>airflow, mlflow, monitoring DBs<br/>prediction_log, rejected_request_log (D)<br/>ground_truth (A)")]
    registry -- "loads @champion at startup" --> api
    traffic["send-traffic (A)<br/>test or drift file"] -- "POST /predict" --> api
    split -- "splits/test" --> traffic
    drift --> traffic
    api -- logs --> postgres
    traffic -- "writes ground_truth" --> postgres
    airflow -. metadata .- postgres
    mlflow -. "backend store" .- postgres
    postgres -- "monitor reads the window" --> image
    registry -- "champion's reference dataset" --> image
    image -- "monitor: snapshots" --> evidently
    image -- "monitor: any nonzero exit" --> alert
    mdag -. "retrain_on_drift:<br/>exit 10 only" .-> tdag
```

- **Data path.** `dvc repro` rebuilds the splits and drift files from OpenML; teammates can `dvc pull` the same versions from DagsHub with a personal token (graders use `dvc repro`, since DagsHub denies anonymous reads, [ADR-0004](docs/adr/0004-dvc-with-dagshub-remote.md)).
- **Training and registry.** The `training` DAG runs `dvc_repro → train → register`. `register` only produces a `challenger`. Moving `champion` is a human `promote`, after which the API is restarted to serve it. No model choice reads `splits/test`: apart from `make-drift`, `send-traffic`, and the EDA's duplicate shares, only `evaluate-test` reads it.
- **Serving and monitoring.** The API logs every prediction and every rejected request. `send-traffic` replays a file and then writes its delayed `ground_truth`. The `monitor` DAG compares that window with the champion's reference dataset, pushes snapshots to the Evidently UI, and fails when a check fails. Only on exit 10 does `retrain_on_drift` trigger the `training` DAG, which again ends at a new challenger; `monitor_failed` keeps the run red.

## Run it locally

These steps reproduce the whole pipeline on one machine, from a fresh clone.

### 0. Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/), with at least **8 GB** of memory in its settings, or another Docker engine with 8 GB, such as [Colima](https://github.com/abiosoft/colima) (`colima start --cpu 4 --memory 8`). The full stack (Postgres, MLflow, Airflow, the API, and the Evidently UI) uses about 2.5 GB, plus 1–2 GB for the trainer container while `train` runs. Colima was tested only partway through step 4 ([#32](https://github.com/RyanChenJung/claim-frequency-mlops/issues/32)): Postgres, MLflow, and the trainer build. Airflow, the Evidently UI, and the API have not run on it.
- At least **20 GB** of free disk. On Docker Desktop, the stack's images alone take about 12.5 GB, and building them adds build cache.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) **0.13.9 or newer within 0.13**. uv installs Python 3.12 itself. Another uv version stops with a `Required uv version` error:
  - With uv's standalone installer, run `uv self update 0.13.9`. This also downgrades a newer uv.
  - If uv came from a package manager such as Homebrew, `uv self update` refuses. Upgrade it with that package manager, for example `brew upgrade uv` (Homebrew had 0.13.12 on 2026-12-03). If uv still stops, write `uvx uv@0.13.9` in place of `uv` in every command, for example `uvx uv@0.13.9 sync`.
- git. On macOS, also `brew install libomp` (LightGBM and XGBoost need it).

### 1. Clone and check

```bash
git clone https://github.com/RyanChenJung/claim-frequency-mlops.git
cd claim-frequency-mlops
uv sync
uv run pytest
```

Every later command runs from this folder (the repo root).

### 2. Configure `.env`

```bash
cp .env.example .env
```

Fill in `.env`. Git ignores it, so never put these values in an issue or PR:

- `POSTGRES_PASSWORD`: any value of letters and digits. If another clone on this machine has already run the stack, copy its value: all clones share one Postgres volume (step 10).
- For Airflow:
  - `HOST_REPO_DIR`: this folder's absolute path (the output of `pwd`).
  - `AIRFLOW_FERNET_KEY`: the output of `python3 -c "import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())"`.
  - `AIRFLOW_JWT_SECRET`: the output of `python3 -c "import secrets; print(secrets.token_urlsafe(64))"`.
- On Linux only, set `AIRFLOW_UID` to the output of `id -u`.
- Optional: `ALERT_WEBHOOK_URL`, a Discord webhook URL for the alerts in step 9. Left empty, an alert goes only to the Airflow task log. The Airflow containers read it only when they are created, so if you set or change it after step 4, run `docker compose --profile airflow up -d` again, while no DAG run is in progress.

### 3. Build the data

```bash
uv run dvc repro
```

This downloads OpenML 41214 and runs `ingest → clean → split → make-drift`, the stages in `dvc.yaml`. Graders need no account for it: DagsHub denies anonymous reads even on public repositories ([ADR-0004](docs/adr/0004-dvc-with-dagshub-remote.md)), so `dvc repro` rebuilds every file from the public source instead of pulling it. A second `uv run dvc repro` skips all four stages as unchanged.

Teammates with DagsHub access can instead fetch the versioned data with `uv run dvc pull`, after setting their token ([#13](https://github.com/RyanChenJung/claim-frequency-mlops/issues/13)).

### 4. Start the services

```bash
docker compose up -d                            # postgres and mlflow
docker compose --profile tools build trainer    # the image every pipeline step runs in
docker compose --profile airflow up -d          # adds Airflow
docker compose up -d evidently-ui               # the Evidently UI, which monitor pushes to
docker compose up -d --build api                # adds the API
```

- MLflow: <http://localhost:5001>.
- Evidently: <http://localhost:8001>. Start it before `monitor` runs: when `monitor` cannot push its snapshot, it exits 1, even if every check passed.
- Airflow: <http://localhost:8080>, with no login. It is only reachable from this machine.
- API: <http://localhost:8000/docs>. Until the API has loaded a champion (step 6), `/health` answers HTTP 503 and `docker compose ps` lists `api` as unhealthy; both are expected.
  - The API is in the `api` profile, so a plain `docker compose up -d` leaves port 8000 free for a dev server. Naming the service, as above, starts it without `--profile api`.
  - The image copies the source in at build time, so `docker compose restart api` keeps the old code. After a code change, run `docker compose build api && docker compose up -d api`. Running `up -d --build api` again also recreates the `mlflow` container, which restarts MLflow, even in the middle of a training run.
- Both DAGs start paused, and a paused DAG runs nothing: a manual trigger just waits in the queue. Unpause them once:

```bash
docker compose exec airflow-scheduler airflow dags unpause training
docker compose exec airflow-scheduler airflow dags unpause monitor
```

`unpause` and `pause` print the old `is_paused` value, even when they worked. To see the current state, run `docker compose exec airflow-scheduler airflow dags list` and read its `is_paused` column.

From then on, `monitor` also runs by itself, once right away and then at every full hour, each time on all of the previous hour's traffic. So the batches you send in steps 8 and 9 are checked again at the next full hour, pooled with the rest of that hour's traffic. Like a manual run, a scheduled run that fails a check triggers `training`. An hour without traffic logs `no data in window` and passes.

### 5. Train and register

```bash
docker compose exec airflow-scheduler airflow dags trigger training
```

The `training` DAG runs `dvc_repro → train → register`. In MLflow, the candidates appear under the `claim-frequency` experiment, and the best one is registered as model `claim-frequency` with alias `challenger`. On the full data, `train` takes about 6 minutes, because FLAML searches for `training.flaml_time_budget_s` (300 s in `params.yaml`).

### 6. Promote and serve

Pick the version number `N` of the challenger in MLflow (Models → `claim-frequency`). Promotion is a human decision ([ADR-0007](docs/adr/0007-semver-and-human-promotion.md)). To compare the challenger with the champion, open the version's source run: `register` logs the comparison there as tags, against the version that was champion when it ran (`champion_version`). `beats_champion` is `true`, `false`, `no_champion`, or `incomparable` (the schema changed), and `champion_val_<metric>` is that champion re-scored on the same validation split.

A later retrain on unchanged data (the same `data_hash` as the champion), such as the drift-triggered one in step 9, still registers a new version: MINOR if the winner's `algorithm` differs from the champion's, PATCH if not. It can also report `beats_champion` as `true` by a small margin. FLAML's search has a time budget, so each run can end with a slightly different model. A small margin on the same `data_hash` is noise, not an improvement.

```bash
docker compose run --rm trainer claimfreq promote --version N
docker compose restart api                      # the API loads @champion at startup
until curl -sf localhost:8000/health > /dev/null; do sleep 2; done   # wait for the champion
curl -s localhost:8000/model-info               # the first champion reports semver 1.0.0
```

If the `until` loop hasn't finished after a minute, see [Troubleshooting](#troubleshooting).

`promote` moves `champion` to version N and, if `challenger` pointed at N, removes `challenger`, so `challenger` never names the current champion.

The API's interactive docs are at <http://localhost:8000/docs>.

### 7. Evaluate on the test set

```bash
docker compose run --rm trainer claimfreq evaluate-test
```

This logs `test_*` metrics on the champion's run. The test set is used only here, and as clean traffic in the next step. `evaluate-test` needs the data the champion was trained on: if the train split under `data/` is not that data (its md5 is not the champion's `data_hash`), it exits 10.

The API reads the champion's metrics only when it loads the champion, so restart it to see the `test_*` metrics in `/model-info`:

```bash
docker compose restart api
```

To write the results table, [`docs/results.md`](docs/results.md), from MLflow:

```bash
uv run python -m claimfreq.results --output docs/results.md
```

It lists the candidates of the latest finished `train` run, and the champion's validation and test metrics. It replaces the committed table, so `git diff docs/results.md` shows how your run differs from ours. Run it before step 9. After step 9, the drift retrain is the latest `train` run, so the table lists its candidates and adds a note that the champion comes from another candidate set.

### 8. Clean traffic: no alert

Do not start `send-traffic` in the last minute before a full hour. A run takes about 10 to 20 s. If it crosses a full hour, its batch is split between two hourly windows, and the scheduled `monitor` run on the smaller part can fail on clean traffic, because the checks are noisy on small windows. That run then triggers `training`.

```bash
docker compose run --rm trainer claimfreq send-traffic --source test --batch-id clean-1
docker compose exec airflow-scheduler airflow dags trigger monitor --conf '{"batch_id": "clean-1"}'
```

The `monitor` run should succeed (green in Airflow), and the Evidently UI at <http://localhost:8001> shows the snapshot.

### 9. A drift scenario: the alert fires

```bash
docker compose run --rm trainer claimfreq send-traffic --source column_swap --batch-id column_swap-1
docker compose exec airflow-scheduler airflow dags trigger monitor --conf '{"batch_id": "column_swap-1"}'
```

- The `monitor` run fails (red in Airflow).
- Its `retrain_on_drift` task triggers the `training` DAG, which registers a new challenger. Promoting it stays a human decision.
- The Evidently dashboard shows the drifted rating factors.
- If `ALERT_WEBHOOK_URL` is set, a Discord message names the failed checks.

The Evidently dashboard shows data drift and prediction drift only. Calibration, live deviance, and the rejection rate are in the Airflow log, and a Discord message names them when they fail. `schema_break` and `out_of_bounds` add no point at all: the API rejects every request, so the drift checks are skipped and no snapshot is pushed.

The other scenarios are `schema_break`, `out_of_bounds`, `portfolio_shift`, and `concept_drift`. [`docs/contracts.md`](docs/contracts.md#what-the-monitor-must-catch) lists which checks each one must trip.

Each of them fails a check too, so each run triggers `training` again. Training runs one at a time, about 6 minutes each, and each run registers one more model version. To check a scenario without retraining, add `"retrain_on_drift": false` to the conf, for example `--conf '{"batch_id": "portfolio_shift-1", "retrain_on_drift": false}'`.

When you are done with the scenarios, and the last `monitor` run has finished, pause `monitor`:

```bash
docker compose exec airflow-scheduler airflow dags pause monitor
```

Otherwise the scheduled run at the next full hour checks these batches again, pooled with the rest of that hour's traffic ([step 4](#4-start-the-services)). If that run fails too, it triggers `training` a second time: one more challenger, trained on the same data, and, if `ALERT_WEBHOOK_URL` is set, one more Discord message. The pause stays after `docker compose down`.

Before the next demo on the same stack, that is, without `down -v` in between:

- Unpause `monitor` only once the hour after your last batch's hour is over: if your last batch went out at 21:40 UTC, after 23:01 UTC. On unpause, `monitor` checks the previous hour right away (step 4). If you unpause earlier, the run on unpause, or the one at the next full hour, checks your batches again: one more red run, one more `training` run, and, if `ALERT_WEBHOOK_URL` is set, one more Discord message. To check first, run `docker compose exec airflow-scheduler airflow dags details monitor`: it is safe once `next_dagrun_data_interval_start` is at or after the end of your last batch's hour (22:00 UTC in the example). Airflow's hours are in UTC; `date -u` prints the current time in UTC.
- Use new batch ids, such as `clean-2` and `column_swap-2`, in both the `send-traffic` and the `trigger` commands. `send-traffic` exits 1 on an id that is already in the monitoring logs (`batch_id=clean-1 is already used`). `down -v` (step 10) clears the logs.

### 10. Stop

```bash
docker compose --profile airflow --profile monitoring --profile api down       # keeps the data in Docker volumes
docker compose --profile airflow --profile monitoring --profile api down -v    # also deletes the data, for a fresh start
```

Name all three profiles: `down` leaves running the services of any profile you do not name, so without `--profile api` the API keeps running.

The compose file fixes the project name to `claim-frequency-mlops`, because the Airflow tasks join its network, `claim-frequency-mlops_default`, by name. So all clones on one machine share one set of containers and volumes, and `down -v` from any of them deletes the data in those volumes.

### Troubleshooting

- **`no configuration file provided`**: run compose from the repo root, or add `--project-directory <repo>`.
- **`Set AIRFLOW_FERNET_KEY, AIRFLOW_JWT_SECRET, and HOST_REPO_DIR in .env`**: `airflow-init` checks these before Airflow starts. See step 2.
- **Port 5000 is taken on macOS**: that is the AirPlay Receiver, which is why MLflow is published on 5001.
- **`api` stays unhealthy, or the wait loop in step 6 never ends**: the API tries to load the champion every 30 s, and each `Could not load the champion (...)` line in `docker compose logs --tail 20 api` says why. `model version N has schema_hash X, but the code's is Y` means the champion was trained on a different feature spec (the rating factors' names, order, dtypes, bounds, or categories) than the code in the api image, which keeps the source from its last build (step 4). Rebuild the api image first: `docker compose build api && docker compose up -d api`. That fixes a stale image, for example after a `git pull` that changed `src/claimfreq/contracts/schema.py`. If the new lines still show a mismatch, fix the champion instead: promote a version whose `schema_hash` tag in MLflow equals the code's, such as the previous champion (`promote` printed it as `was version M`), or train and promote a new one (steps 5 and 6). The API picks it up at its next attempt, without a restart.
- **`Required uv version ... does not match the running version`**: see the uv item in [Prerequisites](#0-prerequisites).
- **`password authentication failed` in `docker compose logs mlflow` after you change `POSTGRES_PASSWORD`, or in a second clone**: Postgres sets the password only on the first start of an empty volume, and all clones on this machine share that volume (step 10). Put back the value the volume was created with; in a second clone, that is the first clone's value. Or start fresh with `docker compose --profile airflow --profile monitoring --profile api down -v`. That deletes every MLflow run and model version, the Airflow history, the prediction logs, and the Evidently dashboard history, for every clone on this machine, but not `data/`.
- **Airflow tasks fail with `permission denied` on `/var/run/docker.sock` (Linux)**: the socket belongs to the `docker` group. Add that group id to `airflow-scheduler` with `group_add` in `docker-compose.yml`.
- **A task fails with exit code 10, 1, or 124**: exit 10 means a check failed, and exit 1 an unexpected error ([contracts: exit codes](docs/contracts.md#cli--clipy)). Exit 124 means a `monitor` run hung until its 30-minute `timeout` ended it; the task log shows how far it got. Trigger `monitor` again once the stack answers. A hung Evidently UI does not cause a 124: `monitor` sends any alert first, gives up on the push after 60 s (`could not push the snapshot: TimeoutError` in the log), and exits 10 if a check failed, else 1. Only that run's point is then missing from the dashboard.

## Development

Work on a branch per issue and open a PR with `Closes #N`; the [PR template](.github/pull_request_template.md) has the checklist. `main` is protected: CI (lint, format, tests, DAG validation, `requirements.txt` freshness, image builds) must be green to merge. The [dev setup](docs/contracts.md#dev-setup) and each role's [day-1 quickstart](docs/contracts.md#develop-against-fakes) are in the contracts.

## Team and contributions

Each member wrote their own row ([#37](https://github.com/RyanChenJung/claim-frequency-mlops/issues/37)). The roles are defined in the [scope](docs/scope.md#team-and-roles).

| Member | Role | Components | Issues |
|---|---|---|---|
| @lx977 | A. Data | `ingest`: OpenML 41214 to the raw parquet, with schema and count checks. `clean` (target caps) and `split` (seeded 70/10/20, stratified on claimants). `make-drift`: the five drift scenarios, with their minimum-effect checks. DVC init and the DagsHub remote, the DVC pipeline and `dvc.lock`. `send-traffic`: replays a split or drift file through the API and writes `ground_truth`. The EDA script (`scripts/eda.py`, `docs/eda/`) and the datasheet (`docs/datasheet.md`). Role A reviews of contract changes (#58, #71) | #8, #9, #10, #11, #12, #19, #29 (PRs #48, #53, #54, #55, #59, #60, #61) |
| @MarSmallK | B. Modeling | `train`: constant baseline, banded Poisson GLM, LightGBM, and a FLAML AutoML search over four Poisson tree learners, logged as nested MLflow runs with git, data and schema lineage. `register` / `promote`: selection by `val_poisson_deviance`, semver (ADR-0007), `challenger` / `champion` aliases, the champion comparison, and the reference dataset. `evaluate-test` and the generated results table (`docs/results.md`). Architecture diagram, PR template. The fresh-clone reproduction test of the README (#32). Slide deck owner, with slides b and d | #14, #15, #16, #24, #28, #32, #38 (PRs #43, #47, #49, #50, #51, #52, #73, #80) |
| @RyanChenJung | C. Platform | Scope, ADR-0001 to ADR-0008, glossary, and the issue breakdown into milestones M0 to M4. M0 contracts: `docs/contracts.md`, `src/claimfreq/contracts/`, fakes, shared metrics, and the CLI skeleton with `fake-data`. Contract changes #58 (concept drift also fails live deviance) and #71 (the rule for the API's schema check). CI (lint, format, tests, DAG validation, `requirements.txt` freshness, image builds), branch protection, the DagsHub repository with write access for the team, and the Discord alert channel. `docker compose` stack: Postgres, MLflow 3.18, the trainer image, Airflow 3.4, and the `api` compose service. The `training` and `monitor` DAGs, with retraining on drift. Stack fixes: reconnecting after a Postgres restart (#69), the stack's idle memory from about 4.1 GiB to about 2.4 GiB (#70), and a 30-minute timeout for a hung `monitor` run (#72). README run instructions, integration dry runs, and the M2 end-to-end run with the slide e screenshots. `docs/challenges.md`. Reviews of the other members' PRs (#43, #47 to #55, #59 to #66, #73, #75, #77, #79, #80) | #5, #6, #7, #21, #22, #23, #26, #27, #34 (PRs #1, #2, #3, #39, #40, #41, #42, #44, #45, #46, #56, #57, #58, #67, #68, #69, #70, #71, #72, #76, #78, #81, #82) |
| @cyq01 | D. Serving and monitoring | FastAPI app (`/predict`, `/health`, `/model-info`) with Pydantic validation. It logs every prediction and every rejected request to Postgres, and loads the champion from MLflow, with retries and a schema check. The API Docker image. `claimfreq monitor`: five checks (rejection rate, data drift, prediction drift, calibration, live deviance) on a time window or a batch, with exit codes for Airflow. The Evidently UI service, with snapshots and drift trend charts. Discord alerts. A check that each drift scenario fails exactly its expected checks, and a full compose run with screenshots for slide f. Memory check of the full stack for the demo. Role D reviews (#68, #69, #71, #72, #73, #76, #78) | #17, #18, #20, #25, #30, #31 (PRs #62, #63, #64, #65, #66, #75, #77, #79) |

## AI assistance

The course asks every submission to list its assisting sources, with the product name and version of any AI tool. Each team member lists their own:

- **RyanChenJung (C. Platform)**: Claude desktop app 5.11492.5 to 18.19841.1 (Anthropic), Code tab, with Claude Code 2.1.325 to 2.1.334 and the model Claude Opus 5.5 (`claude-opus-5-5`). Used to draft code, tests, docs, PR descriptions, and reviews, and to run checks and the compose stack. Some research, drafts, reviews, and checks ran in subagents, and one subagent ran on Claude Haiku 5.5 (`claude-haiku-5-5`). Ryan read and approved each change before it was committed or posted. Commits it helped write carry a `Co-Authored-By: Claude Opus 5.5` trailer.
- **lx977 (A. Data)**: Claude desktop app 7.37095.0 (Anthropic) in Cowork mode, with the model Claude Opus 5.5 (`claude-opus-5-5`), in several chats. Used to draft code, tests, docs, PR descriptions, and review replies, to check plans and reviews against the code, and to run checks in a sandbox. lx977 ran every command, read each change, and made every commit, push, and merge herself.
- **MarSmallK (B. Modeling)**: Claude desktop app 6.28899.6 (Anthropic), Code tab, with Claude Code and the model Claude Opus 5.5 (`claude-opus-5-5`). Used to write Role B's code, tests, and docs (`train`, `register`, `promote`, `evaluate-test`, the results table, the architecture diagram, the PR template, slides b and d), to answer reviews, and to run the real-data training and the checks. Some checks ran in subagents. MarSmallK directed the work and decided what to open and merge. Commits it helped write carry a `Co-Authored-By: Claude Opus 5.5` trailer.
- **cyq01 (D. Serving and monitoring)**: Claude desktop app 6.28899.6 (Anthropic), Code tab, with Claude Code 2.1.328 to 2.1.330 and the model Claude Opus 5.5 (`claude-opus-5-5`). Used to draft code, tests, docs, PR descriptions, and reviews, and to run checks and the compose stack. cyq01 read and approved each change before it was committed, pushed, posted, or merged. Commits it helped write carry a `Co-Authored-By: Claude Opus 5.5` trailer.

## License

[MIT](LICENSE)
