# DOMES-UI & DataScope


This repository provides the PyTorch implementation for the **ICLR2027** paper "Remembering What to Act On: Object-Centric Execution State for Mobile GUI Agents". [[Arxiv]](https://arxiv.org/abs/2606.31612)

### Pipeline
![Pipeline](https://github.com/YenanLiu/DOMES-UI-ICLR27/blob/main/overview.png)

**DOMES-UI** plans Android actions with structured memory and uses a grounding model to locate controls. **DataScope** measures whether agents find the right records and make the requested changes across apps.

| Goal | From the repository root |
| --- | --- |
| [Evaluate a vision model on DataScope](#datascope-online) | `cd datascope-online` |
| [Run the DOMES-UI agent](#domes-ui) | `cd DOMES-UI` |

Choose one directory above and install its client in Bash. Connect to a **dedicated test emulator**. Evaluations reset device data.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-client.txt
```

Use OpenAI-compatible Chat Completions with image input. Hosted providers receive screenshots and may charge per request. Keep keys in environment variables.

## DataScope Online

```bash
export DATASCOPE_HOST=http://127.0.0.1:10030
python -m scripts.check_benchmark --host "$DATASCOPE_HOST"
python run.py --list
```

`Test episode closed` confirms connectivity. A zero score is normal for this model-free check. Omit `--host` to validate all 128 templates offline.

Choose a model below. The default `qwen25vl` adapter expects JSON actions inside `<tool_call>` tags. Run `python run.py --help` for other adapters.

<details>
<summary>Hosted API</summary>

```bash
read -rp "API base URL (include /v1 if needed) > " LLM_BASE_URL
read -rp "Model ID > " MODEL_NAME
read -rsp "API key > " DATASCOPE_MODEL_API_KEY
echo
export LLM_BASE_URL MODEL_NAME DATASCOPE_MODEL_API_KEY
```

</details>

<details>
<summary>Local model with vLLM</summary>

With [vLLM](https://docs.vllm.ai/en/stable/cli/serve/) and a supported GPU, start the model in another terminal. Skip this step if it is already running.

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port 8000
```

In the benchmark terminal, match the URL and model ID to your server.

```bash
unset DATASCOPE_MODEL_API_KEY
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL_NAME=Qwen/Qwen2.5-VL-7B-Instruct
```

</details>

### Evaluate

Runs default to English goals on `DC_v3`.

| Scope | Command |
| --- | --- |
| One task on the easiest version | `python run.py --version DC_v1 --tasks SmsWorkPlanToMarkorTodo` |
| Two tasks on the default version | `python run.py --tasks SmsWorkPlanToMarkorTodo SmsDavidTodoToTasks` |
| All 32 tasks on one version | `python run.py --version DC_v3` |

```bash
# All 128 templates, one summary per version
for version in DC_v0 DC_v1 DC_v2 DC_v3; do
  python run.py --version "$version" || break
done
```

### Scoring

DataScope checks databases, messages and files after each episode. For each app, `app_jaccard = TP / (TP + FP + FN)`. TP, FP and FN count correct, extra and missing items. DataScope averages across apps per task, then across tasks. Higher is better (0–1).

The terminal reports mean scores. `Scored 2/2` means both tasks were graded. Find actions and scores in `logs/<run>/<task>/traj.json` and screenshots in the adjacent `screenshots/` folder.

## DOMES-UI

From `DOMES-UI/`, replace the URLs and model IDs below. Hosted endpoints use `API_KEY` for planning and `EXECUTOR_API_KEY` for grounding. Leave both unset for local servers without authentication.

```bash
export AW_HOST=http://127.0.0.1:6000
python get_task_list.py "$AW_HOST"
export LLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL_NAME=your-planner-model
export EXECUTOR_LLM_BASE_URL=http://127.0.0.1:8001/v1 EXECUTOR_MODEL_NAME=your-grounding-model
```

### Run a subset or a full suite

```bash
# Two tasks in one controlled condition
BENCH=lh LH_ROOT=task_imitation/LH_datascope/t1_d5 \
  TASKS="FilesWorkEventsToCalendar SmsDavidTodoToTasks" \
  LOG_ROOT=logs/t1_d5 bash scripts/run_eval.sh

# All 32 tasks in one version (LH_v0 through LH_v3)
BENCH=lh LH_ROOT=task_imitation/LH_v1 LOG_ROOT=logs/lh_v1 bash scripts/run_eval.sh

# AndroidWorld subset. Omit TASKS to run all 116 tasks.
BENCH=aw TASKS="ContactsAddContact ClockStopWatchRunning" bash scripts/run_eval.sh
```

The [controlled set](DOMES-UI/task_imitation/LH_datascope/manifest.json) has five conditions with ten tasks each. Long-horizon runs report per-app Jaccard, plus scope precision and recall where available. AndroidWorld uses native checks.

Inspect each task's `traj.json`. Reuse `LOG_ROOT` to resume or change it for a new model or dataset. Review logs before sharing.

---

<details>
<summary>Environment servers and offline tests</summary>

On a private emulator host with the required apps installed, run `python -m pip install -r requirements.txt` in the chosen directory.

- **DataScope** — Set `DATASCOPE_SERIAL` to the ADB emulator ID and `DATASCOPE_SNAPSHOT` to a clean snapshot name. Run `python -m uvicorn server.app:create_app --factory --host 127.0.0.1 --port 10030`.
- **DOMES-UI** — With ADB at `/opt/android/platform-tools/adb`, run `python -m server.android_server`. Set `AW_HOST` to the URL mapped to port 5000.
- **Offline tests** — Install `pytest` and run `python -m pytest -q` in either directory.

</details>

[DOMES-UI license](DOMES-UI/LICENSE) · [DataScope license](datascope-online/LICENSE) · [Third-party notices](datascope-online/NOTICE)

### 5. Citation

```
@inproceedings{liu2025dynamic,
@misc{liu2026memoryguiagentsreally,
      title={What Memory Do GUI Agents Really Need? From Passive Records to Active Task-Driving States}, 
      author={Chen Liu and Ling Chen and Hanzhang Zhou and Xu Zhang and Quyu Kong and Panrong Tong and Wenhao Wang and Xin Yu and Steven Hoi and Yue Wang},
      year={2026},
      eprint={2606.31612},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.31612}, 
}
```
### License
This project is licensed under the MIT License - see the [LICENSE file](https://github.com/YenanLiu/DDESeg_TPAMI/blob/main/LICENSE) for details.

