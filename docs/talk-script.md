# Talk script

What each of us says in the class presentation on 12/07, slide by slide, and how each speaker hands over to the next. The talk is 8:00, plus 2:00 for questions (#36). The slides are in the shared deck linked from #36.

## How to use this file

- **This file is the source for what we say.** Change your own sections here, in this PR or a later one. After the 12/05 rehearsal, each speaker pastes their final sections into their slides' speaker notes, so the presenter view shows them.
- **Draft** marks a section someone else wrote from your slide and the repo. Change anything you'd say differently; you know your part best. Sections taken from the deck's speaker notes say whose notes they are.
- **Hand-off** is the last line of a section, said by the speaker who is finishing, and it counts in their time. It tells the room who speaks next and about what. The next speaker starts their slide straight away.
- **Times** assume about 130 words a minute and count numbers as they are said: 0.572 is five words. "About 1:10." at the start of a quote and "(15 s)" inside one are timing cues, not spoken. Each heading gives the slide's budget and the time its text takes now, hand-off included.

## Running order

| # | Slide | Speaker | Budget | Ends at |
|---|---|---|---|---|
| 1 | Title | XiLin | in a | |
| 2 | a. Problem statement and EDA | XiLin | 1:00 | 1:00 |
| 3 | b. Evaluation metric | Mark | 0:45 | 1:45 |
| 4 | c. System architecture | Ryan | 1:10 | 2:55 |
| 5 | d. Experiment tracking | Mark | 1:15 | 4:10 |
| 6 | d backup (hidden) | Ryan | questions only | |
| 7 | e1. Deployment | Ryan | 0:30 | 4:40 |
| 8 | e2. Monitoring baseline | Yingqi | 1:00 | 5:40 |
| 9 | f. Drift analysis | XiLin, then Yingqi | 0:40 + 0:50 | 7:10 |
| 10 | f demo video (hidden) | Yingqi | open question 1 | |
| 11 | Challenges and future work | XiLin, Mark, Ryan, Yingqi | 4 × 0:10 | 7:50 |
| 12 | g. Repository | Ryan | 0:10 | 8:00 |
| | Questions | all | 2:00 | 10:00 |

## Open questions for the rehearsal

1. **The demo video.** Do we play part of it during f (Yingqi suggested the Airflow and Discord parts, about 0:30), or keep it only in the submitted deck? Yingqi asked Mark on #36. The times below leave the video out; if we play it, her half of f has to shrink to fit 0:50 with the video.
2. **Who clicks.** One person runs the slides for everyone, or each speaker takes the clicker. The speaker changes 12 times, 8 of them with a new slide, so a shared clicker saves the most time.
3. **Time.** The text below takes about 8:15 for an 8:00 budget. Headings flag every section over its budget.

---

## 1–2. Title, then a · Problem statement and EDA

**XiLin · 1:00** · now about 1:12 (0:12 over)

On screen: claims per policy-year by bonus-malus level; 678,013 policies; young drivers 2.5×, cities 1.7×, new cars 3.1× (a data artefact).

**On the title slide (draft):**

> We're Group 2. I'm XiLin, and I built our data pipeline.

**Slide a (XiLin's speaker notes in the deck):**

> About 1:00. (15 s) Our system predicts how often each motor policy will claim: the expected claims per policy-year. That number is the core of a fair price, and the number to watch when the portfolio shifts. We use 678,013 French motor policies; most never claim, which Mark comes back to on the next slide. (20 s) The strongest signal is bonus-malus, France's no-claims score: flat in the bonus range, then a step at 100, where a new driver starts, up to 0.48 claims per year at the top. (10 s) Drivers aged 18 to 20 claim 2.5 times the average, and city drivers 1.7 times rural ones. (15 s) One caution from our datasheet: new cars look three times riskier, but that spike disappears in the corrected 2022 data, so it's an artefact, not a risk factor.

**Hand-off to Mark (draft):** "Over to Mark." Her notes already tell the room that Mark picks up the zero claims.

## 3. b · Evaluation metric

**Mark · 0:45** · Draft · now about 0:45

On screen: about 95% of policies have zero claims; three metrics: Poisson deviance (selects the model), Gini (ranking power), calibration ratio (price level).

> I'm Mark, and I built model training and selection. About 95% of policies have no claim, so accuracy rewards predicting "no claim" for everyone, and RMSE says little. We model claims per policy-year, weighting each policy by how long it was insured, and pick the model by Poisson deviance alone: the proper scoring rule for counts. Gini checks the ranking, because weak ranking lets competitors take the good drivers. The calibration ratio, predicted over actual claims, checks the price level; in production it's our concept-drift signal.

**Hand-off to Ryan (draft):** "Ryan now shows the system these metrics run in."

## 4. c · System architecture

**Ryan · 1:10** · Ryan's speaker notes in the deck · now about 1:09

On screen: the training pipeline on top (DVC, train, register in the Airflow training DAG, MLflow, a person promotes the champion); serving and monitoring below (traffic replay, the API, Postgres, the monitor DAG, Evidently, Discord). Letters show who built each part.

> About 1:10. I'm Ryan, and I built the shared platform: the contracts between our four parts, the compose stack, both Airflow DAGs, and CI. The letters show who built each box. Top row: the training DAG runs XiLin's DVC stages, which re-run only what changed, then Mark's train and register, all in one trainer image. Register only proposes a challenger; a person promotes it, because this model sets premiums. Bottom row, from the right: XiLin's traffic replay sends policies to Yingqi's API, which serves the champion and logs every prediction and every rejection to Postgres; the true claims follow. Every hour, the monitor DAG runs Yingqi's five checks against the champion's reference data, updates Evidently, and alerts Discord when one fails. A failed check also starts a retrain, on the same data for now, and that again stops at a challenger, never straight to production.

**Hand-off to Mark (draft):** "Mark shows what one training run produces."

<details>
<summary>Ryan's backup answers for questions</summary>

For Q&A, if asked what a retrain on the same data fixes: nothing by itself. It shows the loop is wired, from a failed check to a challenger a person reviews; it starts to help once the training data includes the new claims (data v2, #33, or folding ground_truth in). It also fires on a rejection-rate failure, which retraining can't fix; that costs one training run and ships nothing, because it stops at a challenger.

If asked about delayed claims: in the replay, the claims are written seconds after each batch. With real delays, the hourly run would skip calibration and deviance (no ground truth yet), so only the drift checks could alert until the claims arrive: the 'Delayed labels' future work. Checking calibration and deviance once they do arrive would also need a lagged window, which we haven't built.

</details>

## 5. d · Experiment tracking

**Mark · 1:15** · Draft · now about 1:12

On screen: validation Poisson deviance of the four candidates (constant 0.6225, GLM 0.5922, LightGBM 0.5739, FLAML 0.5701); the champion v1.0.0 (flaml:lgbm) on test: deviance 0.572, Gini 0.335, calibration 1.001; one train run = one MLflow parent run; lineage; semver.

> Every train run is one MLflow parent run with four candidate child runs: a constant baseline, a Poisson GLM, LightGBM, and a FLAML AutoML search over Poisson tree learners, with every FLAML trial nested under the FLAML child run. All three models beat the constant baseline on validation deviance, and FLAML wins at 0.570. It became the challenger and, once promoted, the champion: version 1.0.0, a LightGBM model that FLAML found. On the test split, scored once, it gets deviance 0.572, Gini 0.335, and calibration 1.001. Test is close to validation, so we didn't overfit to model selection. Every candidate run records its lineage: git commit, data hash, and schema hash. Versions follow semver: a schema change bumps the major version, new data or a new algorithm the minor.

**Hand-off to Ryan (draft):** "Ryan shows how the champion is served."

## 6. d backup (hidden)

**Ryan · questions only** · Ryan's speaker notes in the deck

On screen: MLflow's comparison of the champion's four child runs on the demo machine.

<details>
<summary>Ryan's notes for this slide</summary>

Backup, hidden: show it only if the live MLflow UI is down (in the slide show, type 6 and press Enter). This is MLflow's comparison of the champion's train run on the demo machine: one column per candidate, and the same validation metrics for each. FLAML has the lowest validation deviance, 0.570, so register made it version 1, the challenger, and a person promoted it to champion.

Live: before the talk, open MLflow's compare page for the champion's four child runs (the 11-28 train run, the older of the two) and bookmark it; in Q&A, click the bookmark. If the children don't show under the expanded parent, click Load more.

For Q&A: version 2, from the step 9 drift retrain, beats it by 0.0004 on the same data. On the same data_hash that margin is search noise, and promotion is a person's call (ADR-0007), so nobody promoted it.

</details>

## 7. e1 · Deployment

**Ryan · 0:30** · Ryan's speaker notes in the deck · now about 0:36 (0:06 over)

On screen: `docker compose ps` with the seven long-running services, the API in orange; the end-to-end run: 135,603 clean test policies in 1,357 requests, all HTTP 200; how a model goes live.

> About 0:30. Yingqi built the API and its image; I added it to the compose stack as one more container. At startup it loads whichever model the registry marks as champion, so putting a new model live is a person's promote plus an API restart. In my end-to-end run, all 135,603 clean test policies went through the API, and every request returned HTTP 200.

**Hand-off to Yingqi (draft):** "Yingqi shows how we know it keeps working."

<details>
<summary>Ryan's backup answers for questions</summary>

For Q&A: the image holds the code but no model; the model comes from the registry by its champion alias at startup, so the registry version, not the image, pins the model. Rollback is the same move: promote the old version and restart the API; every version stays in the registry. The restart leaves a short gap, /predict answers 503 until the model is loaded, so there is no zero-downtime switch; canary or shadow deployment is future work. A champion trained on a different feature schema (its schema_hash) isn't served: the API answers 503 and retries every 30 seconds, so pointing the alias back fixes it without a restart.

If asked about the next slide: both rebuilds named their clean batch clean-1. E2 and F are Yingqi's run on a second machine (#79); the live stack here is mine (#76), so its Airflow monitor log for clean-1 shows live deviance 1.004, not 1.005.

</details>

## 8. e2 · Monitoring baseline

**Yingqi · 1:00** · Draft · now about 0:48

On screen: the five checks with their thresholds, all passing on clean-1 (135,603 test policies, a fresh rebuild on a second machine, #79): 0 rejected, 0 of 9 factors drifted, no prediction drift, calibration 1.001, live deviance 1.005; how the monitor works.

> I'm Yingqi. Besides the API, I built the monitor: its five checks, the Evidently dashboard, and the Discord alerts. The checks read the last hour of traffic and its true claims, and each one fails at the threshold in the table: for example, calibration outside 0.9 to 1.1, or live deviance over 1.2 times the reference. I sent 135,603 clean test policies to a fresh rebuild on my machine, and all five passed: nothing rejected, no factor drifted, and calibration 1.001.

**Hand-off to XiLin (draft):** "Next, XiLin breaks the data on purpose."

## 9. f · Drift analysis

**XiLin 0:40, then Yingqi 0:50** · Drafts · now about 0:39 + 0:48

On screen: the five drift scenarios, how each changes the data, and what the monitor caught; the Evidently drift-share chart; 5 Discord alerts, 5 of 5 scenarios caught, 0 alerts on clean traffic.

**XiLin (draft):**

> I also built make-drift and send-traffic, which replays a file through the API. make-drift writes five scenarios from the test split. column_swap swaps vehicle age and power on about half the rows, where the values stay valid. portfolio_shift keeps 40% of the policies, weighted toward young drivers in dense areas, and concept_drift keeps the inputs but raises the claims by half; make-drift checks that both reach a minimum effect. schema_break renames a column, and out_of_bounds sends impossible values.

**Hand-off to Yingqi (draft):** "Yingqi, what did the monitor catch?"

**Yingqi (draft):**

> Each scenario fails exactly the checks we expected, and no others. column_swap fails data drift on 2 of 9 factors, and portfolio_shift on 4, plus prediction drift. concept_drift is the hard one: the inputs don't change, so the drift chart shows nothing, but calibration drops to 0.667 and live deviance rises to 1.356. schema_break and out_of_bounds are rejected outright, 100% with HTTP 422, so the rejection rate fails. That's five Discord alerts for five scenarios, and none on clean traffic.

**Hand-off to the challenges (draft):** "Now one challenge from each of us, starting with XiLin."

## 10. f demo video (hidden)

**Yingqi** · see open question 1

On screen: the 1:24 video (terminal, Airflow, Evidently, Discord). In the slide show, "Watch the demo video" on f jumps here and "Back to slide f" returns. If we leave it out of the talk, it stays in the submitted deck for Canvas items #7 and #9.

## 11. Challenges and future work

**XiLin, Mark, Ryan, Yingqi · about 0:10 each, 0:40 in all** · now about 0:52 (0:12 over)

On screen: one challenge per person, and the future work list (cloud deployment, a severity model, canary or shadow deployment, delayed labels). The future work is on the slide for the audience to read; nobody reads it out.

**XiLin (her speaker notes in the deck, about 0:21):**

> Lin: Our data is the older version: the 2022 correction removes about a quarter of its claims, including the spike that made new cars look three times riskier. So we document it as a known limitation, and adopting the corrected data is our next step.

A 10-second version (draft): "The 2022 correction removes a quarter of our claims and the new-cars spike; we document it and plan to adopt it."

**Mark (draft):**

> FLAML's timed search doesn't always repeat: histgb on one machine, LightGBM on the demo machine. So the registry, not a retrain, pins the model.

**Ryan (draft):**

> Airflow 3's @hourly gave our monitor empty windows: it would have passed silently forever. A data-interval timetable and a CI check fixed it.

**Yingqi (draft):**

> Concept drift only shows in calibration and deviance, and those need the true claims, which in real insurance arrive months later.

**Hand-offs (draft):** none spoken. Each of us says our line as soon as the one before ends, in the order on the slide (XiLin, Mark, Ryan, Yingqi). After Yingqi's line, the slides move to g and Ryan starts.

## 12. g · Repository

**Ryan · 0:10** · Ryan's speaker notes in the deck · now about 0:14 (0:04 over)

On screen: the QR code and the repo URL; what's where in the repo; 35 issues in 5 milestones, 47 merged pull requests, CI must pass before a merge.

> About 0:10. Everything is in our public repo; the link stays up for questions. We worked issue by issue, and main merges only once CI passes.

**Closing (draft):** "Thank you; we're happy to take questions."

<details>
<summary>Ryan's backup answers for questions</summary>

For Q&A, if asked about reviews: 30 of the 47 merged PRs had a teammate's approval: 23 of the teammates' 24, and 7 of my 23. Ten of my 16 unreviewed ones were from the first two days, 11-17 and 11-18: contracts, CI, compose, the trainer image, both DAGs, and the retrain trigger. Later, the bigger DAG and compose changes were reviewed (#68, #72); two small ones, each adding one setting, weren't (#56, #70). CI is required for everyone, me included; since it landed in #39, all 44 merges passed it, and #1 to #3 came before it.

If asked about docs/results.md: #81 regenerated it on the demo machine. Its table is the latest train run, the step 9 retrain, an unpromoted version 2 challenger; the champion section under it is version 1, flaml:lgbm, validation 0.5701, test 0.572.

If asked whether anyone rebuilt it from scratch: two of us ran steps 4 to 9 from empty volumes on our own machines (#76, #79) and got the same learner and test deviance. Mark's fresh-clone test (#32) passed steps 1 to 3 and stopped in step 4 when his disk filled; #82 added the disk and uv fixes it found.

</details>

## Questions (2:00)

Whoever built the part answers; the others add if needed. The QR code stays up.

| Topic | Answers |
|---|---|
| The data, EDA, DVC, the drift scenarios, the traffic replay | XiLin |
| The metric choice, candidates, FLAML, MLflow runs, versions and promotion | Mark |
| Architecture, contracts, the shared metrics code, compose, the DAGs, retraining, deployment and rollback, CI, the repo, reviews, and rebuilds | Ryan |
| The API and its schema check, the five checks, Evidently, Discord alerts | Yingqi |
