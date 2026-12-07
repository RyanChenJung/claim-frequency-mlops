# Talk script

What each of us says in the class presentation on 12/07, and how each speaker hands over to the next. The talk is 8:00, plus 2:00 for questions (#36). The slides are in the shared deck linked from #36.

**Each of us speaks once,** in one block: XiLin, then Mark, then Ryan, then Yingqi. The speaker changes three times, each time with a new slide. Each block ends with its speaker's challenge, then a hand-off to the next speaker.

## How to use this file

- **This file is the source for what we say.** Change your own sections here, in this PR or a later one. After the 12/05 rehearsal, each speaker pastes their final sections into their slides' speaker notes, so the presenter view shows them.
- **Draft** marks text someone else wrote from your slide and the repo; right now that's every spoken line except Ryan's, which he rewrote himself. Change anything you'd say differently; you know your part best.
- **Plain English.** The spoken lines are short sentences for a room that hears them once. The details stay on the slides (each On screen line says what's there) and in the backup answers. The longer first version is in this PR's earlier commits; XiLin's and Ryan's deck notes still have it until we paste in the final lines.
- **Hand-off** is the last line of a block, said by the speaker who is finishing, and it counts in their time. It tells the room who speaks next and about what. The next speaker starts straight away.
- **Times** assume about 130 words a minute and count numbers, hyphenated words and names like column_swap as they are said: 0.572 is five words, 19-year-old three, and column_swap two. Each block and each slide gives its budget and the time its text takes now, hand-off included.

## The story

**In one line:** a pricing model is only useful if it keeps working after it goes live, so we built the whole loop: data, model, platform, and a monitor that notices when the world changes.

Each block answers one question, and its hand-off asks the next one:

1. XiLin: what are we predicting, and what is in the data?
2. Mark: how do we know a model is good, and which one won?
3. Ryan: what runs it all, and how does a new model go live safely?
4. Yingqi: once it's live, how do we know it still works?

**One example runs through it:** a 19-year-old in Paris asking for a quote. XiLin shows why that driver is risky, Mark checks that the model ranks them above safe drivers, Ryan shows how their quote request reaches the model, and Yingqi shows what the monitor does when many more drivers like them show up.

**One number too:** 100 claims. Mark's well-calibrated model predicts 100 and sees 100; XiLin's concept_drift makes drivers claim 50% more; Yingqi's monitor then sees 150 for 100 predicted.

## Running order

| # | Slide | Speaker | Budget | Ends at |
|---|---|---|---|---|
| 1 | Title | XiLin | in a | |
| 2 | a. Problem statement and EDA | XiLin | 0:58 | |
| 3 | a2. Drift scenarios (new) | XiLin | 0:52 with the challenge | 1:50 |
| 4 | b. Evaluation metric | Mark | 0:48 | |
| 5 | d. Experiment tracking | Mark | 1:22 with the challenge | 4:00 |
| 6 | d backup (hidden) | Ryan | questions only | |
| 7 | c. System architecture | Ryan | 1:05 | |
| 8 | e1. Deployment | Ryan | 0:45 with the challenge | 5:50 |
| 9 | e2. Monitoring baseline | Yingqi | 0:46 | |
| 10 | f. Drift analysis | Yingqi | 1:00 with the challenge | |
| 11 | f demo video (hidden) | Yingqi | open question 1 | |
| 12 | Challenges and future work | Yingqi | 0:09 | |
| 13 | g. Repository | Yingqi | 0:15 | 8:00 |
| | Questions | all | 2:00 | 10:00 |

## Open questions for the rehearsal

1. **The demo video.** Do we play part of it during f (Yingqi suggested the Airflow and Discord parts, about 0:30), or keep it only in the submitted deck? Yingqi asked Mark on #36. The times below leave the video out; if we play it, Yingqi's block has to shrink to fit it.
2. **Slide a2.** XiLin's drift scenarios move from f to a new slide a2, so she presents them in her own block. If XiLin and Yingqi would rather keep them only on f, Yingqi presents them there instead, and XiLin's block is the title, a, and her challenge. Without a2, d backup becomes slide 5, so its notes would say "type 5".
3. **Who clicks.** The speaker changes three times, so each of us can take the clicker for our own block.
4. **Time.** The text below takes about 8:33 at 130 words a minute for an 8:00 budget. Ryan's block is longer on paper because he speaks faster than that: at his measured pace it takes about 1:51 of its 1:50. Headings flag every block and slide over its budget at 130 words a minute.

---

## 1. XiLin · title, a, a2 · 0:00–1:50

**Budget 1:50** · now about 1:50

### Title, then a · Problem statement and EDA

**Budget 0:58** · Draft · now about 0:58

On screen: claims per policy-year by bonus-malus level; 678,013 policies; young drivers 2.5×, cities 1.7×, new cars 3.1× (a data artefact).

**On the title slide (draft):**

> We're Group 2. I'm XiLin, and I built our data pipeline.

**Slide a (draft):**

> Imagine a 19-year-old in Paris asking a car insurer for a quote. To price it, the insurer needs to know how many claims that driver makes a year. That's what we predict. My pipeline downloads, cleans, and splits 678,013 French car policies.

> Three things stand out. First, bonus-malus, France's no-claims score: claims jump at 100, where new drivers start. Second, drivers aged 18 to 20 claim 2.5 times the average, and city drivers 1.7 times as often as rural ones. So our 19-year-old in Paris is risky. Third, new cars look three times riskier, but that's a data artefact.

### a2 · Drift scenarios (new slide), then XiLin's challenge

**Budget 0:52** · Draft · now about 0:52

On screen (proposed): the five drift scenarios and how each one changes the test split, from the "How the data changes" column that XiLin wrote on slide f.

> I also built send-traffic, which acts like customers asking for quotes, and make-drift, which changes our test data in five ways. Three look normal: column_swap swaps car age and engine power, portfolio_shift is like suddenly selling to many more young city drivers, and concept_drift makes the same drivers claim 50% more, say after an icy winter. Two are broken: a renamed column, and impossible values, like a 250-year-old driver.

**XiLin's challenge (draft):**

> One challenge: we trained on older data, and the 2022 fix removes about a quarter of its claims, so we'll adopt it next.

**Hand-off to Mark (draft):** "So which model should price that 19-year-old? Mark."

## 2. Mark · b, d · 1:50–4:00

**Budget 2:10** · now about 2:10

### b · Evaluation metric

**Budget 0:48** · Draft · now about 0:48

On screen: about 95% of policies have zero claims; three metrics: Poisson deviance (selects the model), Gini (ranking power), calibration ratio (price level).

> I'm Mark, and I built model training and selection. About 95% of policies have no claim, so a model that says "nobody ever claims" is 95% accurate, and useless for pricing.

> So we predict claims per year insured, where a six-month policy counts half, and pick the model by Poisson deviance, the standard score for counts. Lower is better. We also watch Gini: do we rank risky drivers, like our 19-year-old, above safe ones? If not, competitors win the safe ones. And calibration, predicted over actual claims: predict 100, see 100, and it's 1.0.

### d · Experiment tracking, then Mark's challenge

**Budget 1:22** · Draft · now about 1:22

On screen: validation Poisson deviance of the four candidates (constant 0.6225, GLM 0.5922, LightGBM 0.5739, FLAML 0.5701); the champion v1.0.0 (flaml:lgbm) on test: deviance 0.572, Gini 0.335, calibration 1.001; one train run = one MLflow parent run; lineage; semver.

> Each training run races four candidates in MLflow: a baseline that predicts the average for everyone, a Poisson GLM, LightGBM, and FLAML, an AutoML tool that searches for the best tree model. All three beat the baseline, and FLAML won, at 0.570.

> It became the challenger; a person promoted it to champion: version 1.0.0, a LightGBM that FLAML tuned better than ours. Versions follow semver: changed input columns make it 2.0. On the test set, scored just once, its deviance is 0.572, close to validation, so we didn't fool ourselves. Its Gini is 0.335, and calibration 1.001. Like a lab notebook, every candidate records its git commit, data hash, and schema hash, so we can trace any model back.

**Mark's challenge (draft):**

> One challenge: FLAML's search has a time limit, so a rerun can pick a different model. So the registry, not a rerun, decides what we serve.

**Hand-off to Ryan (draft):** "So what runs all this, and serves that champion? Ryan."

## 3. Ryan · c, e1 · 4:00–5:50

**Budget 1:50** · now about 2:23 at 130 words a minute; about 1:51 at Ryan's own pace (he read the previous version, timed here at 1:49, in 1:25)

### c · System architecture

**Budget 1:05** · Ryan · now about 1:26 (about 1:07 at Ryan's pace)

On screen: the training pipeline on top (DVC, train, register in the Airflow training DAG, MLflow, a person promotes the champion); serving and monitoring below (traffic replay, the API, Postgres, the monitor DAG, Evidently, Discord). Letters show who built each part.

> I'm Ryan, and I built the platform that runs everyone's work: the Docker setup, our two Airflow pipelines, the CI checks, and the contracts between our parts. The letters show who built each box.

> Each row is one Airflow pipeline. Airflow is a scheduler: it runs a list of steps in order, on a schedule.

> The top row makes the model. DVC gets the data ready, and skips that step if nothing changed. Then we train four candidates, and the best one is saved in MLflow as the challenger. It doesn't go live by itself. A person has to approve it before it becomes champion, because it sets real prices.

> The bottom row is the live side. Traffic replay plays our customers, like that 19-year-old asking for a quote. The API answers with the champion, and saves every prediction in Postgres. The real claims get saved there too. Every hour, the monitor checks the last hour. If a check fails, we get a Discord alert, and it retrains. That gives us a new challenger, and again, it waits for a person to approve it.

<details>
<summary>Ryan's backup answers for questions</summary>

For Q&A, if asked what a retrain on the same data fixes: nothing by itself. It shows the loop is wired, from a failed check to a challenger a person reviews; it starts to help once the training data includes the new claims (data v2, #33, or folding ground_truth in). It also fires on a rejection-rate failure, which retraining can't fix; that costs one training run and ships nothing, because it stops at a challenger.

If asked about delayed claims: in the replay, the claims are written seconds after each batch. With real delays, the hourly run would skip calibration and deviance (no ground truth yet), so only the drift checks could alert until the claims arrive: the 'Delayed labels' future work. Checking calibration and deviance once they do arrive would also need a lagged window, which we haven't built.

</details>

### e1 · Deployment, then Ryan's challenge

**Budget 0:45** · Ryan · now about 0:57 (about 0:44 at Ryan's pace)

On screen, after Ryan's edit: the title "Everything runs in containers, including the API"; `docker compose ps` with the seven long-running services, the api row highlighted; the full test run: 135,603 clean test policies in 1,357 requests, all answered; how a model goes live, with a sample prediction of 0.321 claims a year; a small box with Ryan's challenge.

> Here, everything runs in containers, including the API, in the highlighted row. Yingqi built the API; I added it to the stack. To put a new model live, a person approves it, and we restart the API. In our full test run, all 135,603 test policies got an answer.

**Ryan's challenge:**

> My biggest challenge was the monitor. Each hourly run should check the past hour. But in Airflow 3, each run checked zero minutes, like 1:00 to 1:00. So it never saw any data, and it always passed, even if the model was broken. We fixed it to check the full hour, and added a CI test.

**Hand-off to Yingqi:** "So it's live. How do we know it still works? Yingqi."

<details>
<summary>Ryan's backup answers for questions</summary>

For Q&A: the image holds the code but no model; the model comes from the registry by its champion alias at startup, so the registry version, not the image, pins the model. Rollback is the same move: promote the old version and restart the API; every version stays in the registry. The restart leaves a short gap, /predict answers 503 until the model is loaded, so there is no zero-downtime switch; canary or shadow deployment is future work. A champion trained on a different feature schema (its schema_hash) isn't served: the API answers 503 and retries every 30 seconds, so pointing the alias back fixes it without a restart.

If asked about the next slide: both rebuilds named their clean batch clean-1. E2 and F are Yingqi's run on a second machine (#79); the live stack here is mine (#76), so its Airflow monitor log for clean-1 shows live deviance 1.004, not 1.005.

</details>

### d backup (hidden, after d)

**Ryan · questions only** · Ryan's speaker notes in the deck, plus one sentence on version 2

On screen: MLflow's comparison of the champion's four child runs on the demo machine.

<details>
<summary>Ryan's notes for this slide</summary>

Backup, hidden: show it only if the live MLflow UI is down (in the slide show, type 6 and press Enter). This is MLflow's comparison of the champion's train run on the demo machine: one column per candidate, and the same validation metrics for each. FLAML has the lowest validation deviance, 0.570, so register made it version 1, the challenger, and a person promoted it to champion.

Live: before the talk, open MLflow's compare page for the champion's four child runs (the 11-28 train run, the older of the two) and bookmark it; in Q&A, click the bookmark. If the children don't show under the expanded parent, click Load more.

For Q&A: version 2, from the step 9 drift retrain, beats it by 0.0004 on the same data. That's the registry's version number, not semver 2.0: its input columns didn't change. On the same data_hash that margin is search noise, and promotion is a person's call (ADR-0007), so nobody promoted it.

</details>

## 4. Yingqi · e2, f, Challenges, g · 5:50–8:00

**Budget 2:10** · now about 2:09

### e2 · Monitoring baseline

**Budget 0:46** · Draft · now about 0:45

On screen: the five checks with their thresholds, all passing on clean-1 (135,603 test policies, a fresh rebuild on a second machine, #79): 0 rejected, 0 of 9 factors drifted, no prediction drift, calibration 1.001, live deviance 1.005; how the monitor works.

> I'm Yingqi. Besides the API, which turns away bad requests, I built the monitor: five checks, the Evidently dashboard, and the Discord alerts. It compares each hour with a baseline, the champion's validation data, and asks five questions. Are we rejecting too many requests? Have the policies changed? Have our predictions changed? Are we predicting the right number of claims? Is the model's error growing? For example, calibration must stay between 0.9 and 1.1.

> I rebuilt the stack from scratch on my machine, sent the same clean policies, and all five checks passed.

### f · Drift analysis, then Yingqi's challenge

**Budget 1:00** · Draft · now about 1:00

On screen: the five drift scenarios, how each changes the data, and what the monitor caught; the Evidently drift-share chart; 5 Discord alerts, 5 of 5 scenarios caught, 0 alerts on clean traffic.

> Then I replayed XiLin's five files, and each one set off exactly the checks we expected. In column_swap, 2 of our 9 factors drifted. In portfolio_shift, with many more drivers like our 19-year-old, 4 drifted, and so did our predictions.

> concept_drift is the hard one. The drivers look the same, so the drift chart shows nothing. But calibration fell to 0.667: we predicted 100 claims and saw 150, and the model's error grew by more than a third. The two broken files never got in: the API rejected every request. Five scenarios, five Discord alerts, and none on clean traffic.

**Yingqi's challenge (draft):**

> One challenge: catching concept drift needs the real claims, and in insurance those can take months to arrive.

### f demo video (hidden)

**Yingqi** · see open question 1

On screen: the 1:24 video (terminal, Airflow, Evidently, Discord). In the slide show, "Watch the demo video" on f jumps here and "Back to slide f" returns. If we leave it out of the talk, it stays in the submitted deck for Canvas items #7 and #9.

### Challenges and future work

**Budget 0:09** · Draft · now about 0:09

On screen: one challenge per person, and the future work list (cloud deployment, a severity model, canary or shadow deployment, delayed labels). Yingqi points to it in one line and names the four future work items; the challenges were said in each block.

> Here are our challenges, and what's next: the cloud, a claim-size model, safer rollouts, and alerts before claims arrive.

### g · Repository

**Budget 0:15** · Draft, said by Yingqi · now about 0:15

On screen: the QR code and the repo URL; what's where in the repo; 35 issues in 5 milestones, 47 merged pull requests, CI must pass before a merge.

> Everything is in our public repo; the QR code stays up. We worked issue by issue, and nothing merges into main until CI passes.

**Closing (draft):** "Thank you. We're happy to take your questions."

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
