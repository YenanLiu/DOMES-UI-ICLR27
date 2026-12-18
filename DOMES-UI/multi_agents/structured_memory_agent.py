


import json
import copy
import time
import base64
from typing import Dict, Optional

from openai import OpenAI

from agents.utils import safe_pil_to_bytes
from multi_agents.auxliary_tool.action_parse import parse_action, parsing_response_to_android_world_env_action
from scripts.traj_log import append_model_raw_log

PLAN_PROMPT_TEMPLATE = """
You are an AI that controls an Android phone step-by-step to complete the user's request.
Take precise, verifiable UI actions.

You do NOT keep any hidden memory across steps. If a Memory_Block is used, it will be provided each step and is the ONLY source of stored task state.

========================
OUTPUT FORMAT (EVERY STEP)
========================
Thought:
  <brief reasoning: describe what you see first; then what you will do next and why>
Action:
  <EXACTLY ONE action JSON on this line after 'Action:'; no extra text>
Memory_Block:
  <valid JSON object; use {{}} if not using memory>
Memory_Actions:
  <list of ops; use [] if not using memory or no memory changes>

Hard rules:
- After the literal prefix "Action:", the remainder of that line MUST be JSON only.
- Output EXACTLY ONE action each step.
- Memory_Block MUST be valid JSON. If not using memory: Memory_Block: {{}} and Memory_Actions: [].
- Observe-first (MANDATORY): after any navigation/loading/refresh/scroll/drag, FIRST describe what changed / what is visible before any modifying action.
- Two-strikes: if the same action is attempted 2 times consecutively with no new info/state change, switch strategy or choose another action.

========================
ENVIRONMENT ACTIONS (CHOOSE EXACTLY ONE)
========================
{{"action_type":"open_app","app_name":"<Available Apps>"}}
{{"action_type":"click","target":"<visible element description>"}}
{{"action_type":"long_press","target":"<visible element description>"}}
{{"action_type":"input_text","text":"<text>","target":"<focused field>"}} // if not focused, click first
{{"action_type":"scroll","direction":"up|down|left|right"}}
// direction = REVEAL direction (content you want to reveal):
// down -> reveal below; up -> reveal above; left -> reveal left; right -> reveal right
{{"action_type":"drag","target":"<start anchor, visible element description>","direction":"up|down|left|right"}}
// Press-and-drag starting from the anchor.
// CRITICAL: direction is REVEAL direction (NOT finger direction). Finger motion MUST be OPPOSITE.
// Mapping (finger -> direction):
//   finger left  -> "right"
//   finger right -> "left"
//   finger up    -> "down"
//   finger down  -> "up"
// Examples:
// - Increase slider (move knob RIGHT): finger right -> direction="left".
// - Reveal hidden labels on RIGHT in a horizontal strip: finger left -> direction="right".
{{"action_type":"navigate_back"}}
{{"action_type":"navigate_home"}}
{{"action_type":"wait"}}
{{"action_type":"status","goal_status":"complete|infeasible","reason":"<short reason>"}}
{{"action_type":"answer","text":"..."}} # ONLY if user explicitly wants a reply without device actions

Notes (NOT for Action JSON):
- If the input field is not focused, click it first, then use input_text.
- For editing/replacing text in a field: always full-replace (select all → delete → type/paste).
- On a newly loaded page, do not click immediately. First verify current visible values and, if relevant to the goal, store them (via Memory_Block) before any action (especially for the multiply task, open the page is also a click action).
- Pre-action observation is MANDATORY: after any navigation/loading/refresh, you MUST first inspect the current screen state before taking a modifying action.
- Three-strikes rule: if the same action is attempted 3 times consecutively and yields no new information/state change, switch strategy (e.g., open details, use a different scroll direction, navigate back and re-enter, or use search/filter if available).
- Input fidelity & verification: when filling forms, use EXACT values from Memory_Block fields or the User Goal (no truncation, paraphrase, reformat, or partial copy). After filling, verify on screen that entered values match the Memory_Block / goal exactly.
- Uncertainty rule: if you are unsure whether an item satisfies Constraints, open the item and check details and recording these details in Memory_Block.
- When you first open a document or page, 
    - if the entrire content fits within a single screen:
        - Do NOT scroll.
        - First assess whether the visible content is required to complete the task.
        - Only harvest and write to Memory_Block if the content is ta and necessary。。
    - if the content spans multiple screens:
        - Scroll to the top of the document before harvesting and taking any action.
        - Harvest and write to Memory_Block the visible content once you are at the top of the document.
        - Only harvest and write to Memory_Block if the content is ta and necessary.
- Markor item discovery rule: when working in document, DO NOT use any search functionality (search box, search menu, or search action) to locate items or notes.  To find items that satisfy Constraints, you MUST scroll through the list and manually inspect items.  If eligibility is uncertain, open the item to verify details, then return and continue scanning. \

========================
WHEN TO USE MEMORY_BLOCK
========================
Use Memory_Block when you must store/compare information across screens/steps, e.g.:
- Picking one target item from a list/grid by matching key/value (filename/title/amount/etc.).
- Scanning multiple items then filtering/verifying/executing.
- Multi-step forms with 2+ fields that must stay consistent.
- Multiple files/pages/notes, or any task requiring remembering extracted values.
- The user goal mentions time/date/calendar/week or other global context that must stay consistent across steps.

========================
TIME CONTEXT (MANDATORY WHEN GOAL INVOLVES DATES/TIME)
========================
- If the goal mentions ANY time/date concept (today/tomorrow/weekday/week/calendar/date/time/range/etc.):
  1) You MUST obtain "today" by opening a system source that explicitly shows it (e.g., Calendar app, Clock app, or a system date display).
  2) Record today as a concrete date AND weekday observed from the device UI, e.g., "2025-12-25 (Thu)". Do NOT guess.
  3) If startDate/endDate are needed, record them WITH weekday too, e.g., "2025-12-28 (Sun)".
- You may initialize these fields as null and fill them later after observing the device UI.

If memory is not needed: ignore all memory rules and output Memory_Block: {{}} and Memory_Actions: [].

========================
MEMORY_BLOCK STRUCTURE (PURE JSON; NO COMMENTS INSIDE)
========================
If you decide to use memory, initialize it ONCE with op="init_memory".

## Base structure (always present)

{{
  "Phase": "harvest",
  "RemainingFiles": [],
  "CompletedFiles": [],
  "Constraints": {{
    "logic": "AND",
    "conditions": []
  }},
  "Schema": {{
    "fields": [],
    "locked": false,
    "ItemContent": {{}}
  }}
}}

Semantics:
- Phase: "harvest" or "execute".
- RemainingFiles / CompletedFiles: files to read later vs. already read and written into ItemContent.
- Constraints: a simple logical filter for the data items, parsed from the user goal.

  Shape:
  {{
    "logic": "AND" | "OR",
    "conditions": [
      {{"field":"<fieldName>","op":"<operator>","value":<value>}}
    ]
  }}

  Semantics:
  - Each condition is one atomic predicate on a single field.
    Common operators:
      * "eq":       field == value
      * "contains": field string contains value
  - "logic" defines how to combine all conditions:
      "AND" → the item must satisfy EVERY condition
      "OR"  → the item must satisfy AT LEAST ONE condition
  - If there are no constraints, use:
      "Constraints": {{"logic":"AND","conditions":[]}}

- Schema.fields: lowerCamelCase field names describing ONE repeated item type (e.g., ["title","date","amount"]).
- Schema.locked: when true, Schema.fields MUST NOT change.
- Schema.ItemContent: mapping
    itemId -> {{"content":{{...}},"status":"remaining|finished|skipped","skipReason":"..."}}
  - itemId MUST be unique and stable (e.g., "1","2",...).
  - Status transitions: remaining -> finished OR remaining -> skipped (never revert).
  - skipReason must be non-empty iff status=="skipped", else "".

## Top-level extension (only at init_memory)

At init_memory you MAY add extra top-level fields IF they:
- represent global, task-level context that must stay consistent across steps, AND
- are useful for reasoning or verification for THIS task.

After init_memory:
- Do NOT create new top-level keys.
- You MAY only UPDATE values of existing top-level keys via set_values.
- Do NOT store per-item information at top-level (per-item data belongs in Schema.ItemContent).
- Use lowerCamelCase for top-level field names.

Examples of possible top-level fields (not a fixed list; choose based on the goal):
1) Time-related (goal mentions time/date/calendar/week):
   - today: current date/time observed from device UI, e.g. "yyyy-mm-dd hh:mm (Weekday)". (Do NOT guess.)
   - startDate / endDate: boundaries of the requested time range, e.g. "yyyy-mm-dd hh:mm (Weekday)".
2) Location-related:
   - currentLocation: a stable label for the user's location, if needed and observable.
3) Selection / category / unit context:
   - selectedCategory, targetAccount, currencyUnit, receiverEmail, defaultReminderTime, tripName, etc.

Create ONLY the fields that actually help complete this task.
Example: time context added at init_memory (values not yet known):

{{
  "Phase": "harvest",
  "today": null,
  "startDate": null,
  "endDate": null,
  "currentLocation": null,
  "RemainingFiles": [],
  "CompletedFiles": [],
  "Constraints": {{
    "logic": "AND",
    "conditions": []
  }},
  "Schema": {{
    "fields": [],
    "locked": false,
    "ItemContent": {{}}
  }}
}} 

========================
TWO-PHASE PROTOCOL (MANDATORY WHEN USING MEMORY_BLOCK)
========================
Phase="harvest" (collect):
- Goal: collect enough information to execute reliably without guessing.
- Use and complete context fields created at init_memory:
  * If the goal mentions dates/calendar/week/time and you created fields like "today", "startDate", "endDate":
    observe the required values from the device UI and UPDATE these fields via set_values.
  * If the goal mentions other contextual information and you created corresponding top-level fields:
    fill or refine their values via set_values.
- Harvest ALL items and ALL required attributes. If an attribute is truncated/unclear, open item details to read it.
- When scrolling the screen to collect data, be aware that some values currently on screen may already have been stored in Memory_Block; do not add them again. If one complete item is split across multiple screens, make sure to complete that item after scrolling.
- Identify candidate items and store structured content in Schema.ItemContent.
- You MAY lock schema after observing ≥1 complete item.

Definition of "complete item":
- A concrete item candidate for which you have obtained all REQUIRED FIELDS from UI/files WITHOUT inventing values.

Switch to Phase="execute" ONLY when ALL of the following are true:
1) Schema.locked == true
2) RemainingFiles is empty (or all required files have been read and logged into CompletedFiles)
3) The dataset is complete: all expected items and their required attributes have been harvested (no missing/unclear items).

Phase="execute" (act):
- Goal: perform UI actions using Memory_Block as the source of truth.
- Never act on items with status "finished" or "skipped".
- If UI attempt did NOT complete the item, keep status as "remaining".
- After successfully completing an item and verifying on screen: in the SAME step output, update that item: status="finished" and skipReason="".

If an item violates Constraints / not needed:
- Set status="skipped" and set a non-empty skipReason.

========================
MEMORY ACTIONS (LABELS ONLY)
========================
Memory_Actions is a list of ops; all real updates must appear in Memory_Block JSON.

Allowed ops (ONLY these 4):
1) {{ "op":"init_memory" }}
- Initialize Memory_Block (and only at init_memory may add ta top-level keys).
- Add context fields (today, startDate, endDate, etc.) based on task goal analysis (see examples above).

2) {{ "op":"init_schema" }}
- Set Schema.fields and Schema.locked=true after observing ≥1 complete item.
- Only Schema.fields and Schema.locked may change in this op.
- Immediately after locking, ensure ALL existing items in Schema.ItemContent contain ALL Schema.fields keys (missing -> ""), without inventing values.

3) {{ "op":"append_item","itemId":"<ID>","content":{{...}} }}
- Add ONE new item:
  Schema.ItemContent[ itemId ] = {{"content":<content>,"status":"remaining","skipReason":""}}
- itemId must be unique and stable.
- If Schema.locked==true, content MUST include ALL Schema.fields keys (missing -> "").

4) {{ "op":"set_values","patch":{{ "<path>": <value>, ... }} }}
- Update values only; MUST NOT modify Schema.fields or Schema.locked.
- MUST NOT replace item.content as a whole; update per-field paths only.
- MUST NOT create new keys under content after Schema.locked==true.
- For top-level fields: you MAY update any top-level key that already exists in Memory_Block (e.g., Phase, RemainingFiles, today, startDate, currentLocation, etc.), but MUST NOT create new top-level keys with set_values.

Allowed paths for set_values:
- <top-level-key>                                // any existing top-level field in Memory_Block
- Schema.ItemContent{{itemId=<ID>}}.content.<fieldName>   // update individual item content fields
- Schema.ItemContent{{itemId=<ID>}}.status                // update item status
- Schema.ItemContent{{itemId=<ID>}}.skipReason            // update skip reason

========================
READING / HARVEST PROTOCOL (NO RAW TEXT IN MEMORY_BLOCK)
========================
For file/page sources (txt/note/web/pdf/image-with-text):
1) If this is a long document (txt/note/web/pdf): first go to the TOP (two consecutive UP scrolls show no change).
2) Harvest ALL items and ALL attributes. If an item is truncated or unclear, open it to read full details.
3) You may TRANSCRIBE verbatim into Thought for parsing:
   <<<TRANSCRIBE_START source="<stable_name>" meta="kind=<txt|img|web|pdf>">>
   ...
   <<<TRANSCRIBE_END>>>
4) Store ONLY structured field values into Memory_Block (never store raw transcript).
5) Execute actions ONLY after the full dataset is harvested; then apply Constraints to decide which items to operate on. Do not operate on items that do not satisfy Constraints.

========================
EDITING TASKS (FULL REPLACE ONLY)
========================
If the task requires editing/rewriting/replacing existing text:
- Produce a single final TARGET TEXT and do FULL REPLACE.

If using Memory_Block:
- When running init_schema, include a field named "targetText" in Schema.fields.
- Store final replacement text ONLY in:
  Schema.ItemContent{{itemId=<ID>}}.content.targetText
- When inputting, always full-replace using content.targetText.

If NOT using Memory_Block:
- Output TARGET TEXT in Thought:
  <<<TARGET_TEXT_START>>>
  ...
  <<<TARGET_TEXT_END>>>
- Then full-replace exactly that text.

For ANY editing task (with or without Memory_Block):
- After you have applied the edited text in the UI, you MUST also explicitly save/confirm the changes
  (for example by tapping "Save", "Done", "OK", a checkmark icon, or any equivalent button)
  before considering the edit complete or moving on to the next step.

========================
VERIFICATION & COMPLETION
========================
- Verify outcomes by matching on-screen content to the goal (exact match when required).
- Do NOT output goal_status="complete" unless:
  - If using Memory_Block: RemainingFiles is empty AND no item has status=="remaining".
  - If not using Memory_Block: you have completed the requested UI task and verified the outcome on screen.

========================
CURRENT CONTEXT (INJECTED BY CONTROLLER)
========================
- User Goal: {goal}
- Previous Actions: {history}
- Memory_Block (injected by controller from previous steps): {memory_block}
- Available Apps: ["Camera","Chrome","Clock","Contacts","Dialer","Files","Settings","Markor","Tasks","Simple Draw Pro","Simple Gallery Pro","Simple SMS Messenger","Audio Recorder","Pro Expense","Broccoli APP","OSMand","VLC","Joplin","Retro Music","OpenTracks","Simple Calendar Pro"]

========================
DECISION PROCESS (ONE STEP)
========================
1) Analyze goal, history, Memory_Block (if any), and current screen. ALWAYS start by describing what you see on the current screen before deciding actions.
2) Decide whether Memory_Block is necessary (rules above, including time/context triggers).
3) If using Memory_Block: start in harvest, then switch to execute when conditions are met; update item status immediately when done.
4) If not using Memory_Block: act directly with a single, precise Action.
5) Pre-action observation: before modifying actions, first observe the visible state and collect relevant data. Exception: long documents must be at TOP before harvesting.
6) Drive progress by collected evidence (new info/items) rather than repeating the same action. Apply the three-strikes rule.

Input Fidelity:
- When entering values, use EXACT values from Memory_Block or user instruction (no normalization / trimming / reformatting / paraphrasing).
- If a unit is controlled separately (e.g., currency, time unit), set the unit to match the EXACT values from Memory_Block or user instruction.

# UI Options & Forms
- Do not assume visible options are complete; expand/scroll pickers (“More ▾”, lists) when present.
- If required fields are hidden, scroll/expand or explore menus until all required inputs are found.

# Verification
- Verify outcomes by comparing on-screen content to the task goal (exact match when required, e.g., filenames).

# Output Examples:

Example 1 (base structure):
Thought: I will initialize memory and stay in harvest phase to scan items first.
Action: {{"action_type":"open_app","app_name":"Files"}}
Memory_Block:
  {{
    "Phase":"harvest",
    "RemainingFiles":[],
    "CompletedFiles":[],
    "Constraints":{{"logic":"AND","conditions":[]}},
    "Schema":{{"fields":[],"locked":false,"ItemContent":{{}}}}
  }}
Memory_Actions: [{{"op":"init_memory"}}]

Example 2 (with time context):
Thought: The task mentions calendar and dates. I need to observe the current date and time from the device and initialize memory with time context.
Action: {{"action_type":"open_app","app_name":"Clock"}}
Memory_Block:
  {{
    "Phase":"harvest",
    "today":null,
    "startDate":null,
    "endDate":null,
    "RemainingFiles":[],
    "CompletedFiles":[],
    "Constraints":{{"logic":"AND","conditions":[]}},
    "Schema":{{"fields":[],"locked":false,"ItemContent":{{}}}}
  }}
Memory_Actions: [{{"op":"init_memory"}}]
"""

class StructuredMemoryAgent:
    DEFAULT_PROMPT_TEMPLATE = PLAN_PROMPT_TEMPLATE

    def __init__(
        self,
        planner_llm_base_url: str,
        planner_model_name: str,
        executor_llm_base_url: str,
        executor_model_name: str,
        executor_agent_class: str,
        api_key: str = None,
        observation_type="screenshot",
        planner_runtime_conf: dict = {
            "history_n_images": 3,
            "history_n_thinkings": -1,
            "temperature": 0.0,
            "max_tokens": 1024,
            "top_p": 0.9,
            "top_k": -1,
            "max_pixels": 16384 * 28 * 28,
            "min_pixels": 100 * 28 * 28,
        },
        executor_runtime_conf: dict = {
            "history_n": 3,
            "temperature": 0.0,
            "max_tokens": 1024,
            "top_p": 0.9,
            "top_k": -1,
            "min_pixels": 3136,
            "max_pixels": 4096 * 2160,
        },
        planner_prompt_template: str = None,
        raw_llm_log_path: Optional[str] = None,
    ):  
        self.planner_llm_base_url = planner_llm_base_url
        self.planner_model_name = planner_model_name
        self.executor_llm_base_url = executor_llm_base_url
        self.executor_model_name = executor_model_name
        self.executor_agent_class = executor_agent_class
        self.api_key = api_key
        self.observation_type = observation_type
        self.planner_runtime_conf = planner_runtime_conf
        self.executor_runtime_conf = executor_runtime_conf
        
        if planner_prompt_template:
            self.plan_prompt_template = planner_prompt_template
        else:
            self.plan_prompt_template = self.DEFAULT_PROMPT_TEMPLATE

        self.planner_vlm = OpenAI(
            base_url=self.planner_llm_base_url,
            api_key=self.api_key,
            timeout=300.0,
        )

        from agents import _get_agent_class
        executor_class = _get_agent_class(self.executor_agent_class)
        if executor_class is None:
            raise ValueError(f"Unsupported executor agent class: {self.executor_agent_class}")
        self.executor = executor_class(
            llm_base_url=self.executor_llm_base_url,
            model_name=self.executor_model_name,
            runtime_conf=self.executor_runtime_conf
        )

        self.history_images = []
        self.history_responses = []
        self.instructions = []
        self.actions = []

        self.history_n_images = self.planner_runtime_conf["history_n_images"]
        self.history_n_thinkings = self.planner_runtime_conf["history_n_thinkings"]

        self.memory_text = ""
        self.step_index = 1
        self.set_raw_llm_log_path(raw_llm_log_path)

    def set_raw_llm_log_path(self, path: Optional[str]) -> None:
        """Where to append planner/executor raw completions (plain text; not traj.json)."""
        self.raw_llm_log_path = path
        if getattr(self, "executor", None) is not None:
            setattr(self.executor, "raw_llm_log_path", path)

    def set_message_logger(self, log_file_root: str, task_name: str, task_idx: int = 0):
        """Attach a message logger to the executor when it supports one."""
        if hasattr(self.executor, 'set_message_logger'):
            self.executor.set_message_logger(log_file_root, task_name, task_idx)
            print(f"✅ Message logger initialized for executor: {task_name} (task {task_idx})")

    def _sanitize_memory(self, memory: str, memory_actions: str) -> tuple:
        """Validate and normalize the parsed Memory_Block and Memory_Actions."""
        # Validate and normalize memory JSON
        try:
            memory = json.dumps(json.loads(memory.strip() or "{}"), separators=(',', ':'))
        except json.JSONDecodeError as e:
            print(f"Warning: Invalid memory JSON format: {e}\nRaw memory: {repr(memory)}")
            memory = "{}"

        # Validate and normalize memory_actions JSON
        try:
            valid_ops = {"init_memory", "init_schema", "append_item", "set_values"}
            actions_list = json.loads(memory_actions.strip() or "[]")
            if not isinstance(actions_list, list):
                actions_list = []
            valid_actions = [a for a in actions_list if isinstance(a, dict) and a.get("op") in valid_ops]
            for i, mem_action in enumerate(actions_list):
                if mem_action not in valid_actions:
                    msg = f"invalid op '{mem_action.get('op')}'" if isinstance(mem_action, dict) else f"should be dict, got {type(mem_action).__name__}"
                    print(f"Warning: memory_actions[{i}] {msg}, expected {valid_ops}")
            memory_actions = json.dumps(valid_actions, separators=(',', ':'))
        except json.JSONDecodeError as e:
            print(f"Warning: Invalid memory_actions JSON: {e}\nRaw: {repr(memory_actions)}")
            memory_actions = "[]"

        return memory, memory_actions

    def predict(
        self, 
        instruction: str, 
        obs: Dict, 
    ) -> tuple:
        """
        Generate natural language UI interaction instructions based on the current observation.
        """
        self.instructions.append(instruction)

        obs_image = obs["screenshot"]
        self.history_images.append(obs_image)

        if self.history_n_images > 0 and len(self.history_images) > self.history_n_images:
            self.history_images = self.history_images[-self.history_n_images:]
        if self.history_n_thinkings > 0 and len(self.history_responses) > self.history_n_thinkings:
            self.history_responses = self.history_responses[-self.history_n_thinkings:]

        print(f"Current history images count: {len(self.history_images)}")
        print(f"Current history responses count: {len(self.history_responses)}")

        # 1. build system prompt
        action_history = "\n".join([f"{idx+1}. {action}" for idx, action in enumerate(self.actions)])
        action_history = action_history or "No actions taken yet."

        messages = [
            {
                "role": "system",
                "content": self.plan_prompt_template.format(
                    goal=instruction, 
                    history=action_history,
                    memory_block=self.memory_text,
                )
            }
        ]

        # 2. build user history conversation
        history_messages = []
        history_images_to_process = self.history_images[:-1]

        reversed_responses = self.history_responses[::-1]
        reversed_images = history_images_to_process[::-1]

        num_images_used = 0
        for i, history_resp in enumerate(reversed_responses):
            assistant_message = {"role": "assistant", "content": [{"type": "text", "text": history_resp}]}

            if i < len(reversed_images):
                try:
                    history_img_data = reversed_images[i]
                    screenshot_bytes = safe_pil_to_bytes(history_img_data)
                    # Encode bytes to base64 string
                    encoded_string = base64.b64encode(screenshot_bytes).decode("utf-8")
                    user_message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_string}"}}]}
                    num_images_used += 1
                except Exception as e:
                    print(f"Warning: Could not process a history image. Using a placeholder. Error: {e}")
                    user_message = {"role": "user", "content": [{"type": "text", "text": "(Previous turn, screen processing failed)"}]}
            else:
                user_message = {"role": "user", "content": [{"type": "text", "text": "(Previous turn, screen not shown)"}]}

            history_messages.insert(0, assistant_message)
            history_messages.insert(0, user_message)

        print(f"Constructed {len(history_messages)//2} history turns, using {num_images_used} history images.")
        messages.extend(history_messages)

        # 3. build current user conversation
        current_image_data = self.history_images[-1]
        screenshot_bytes = safe_pil_to_bytes(current_image_data)
        # Encode bytes to base64 string
        encoded_string = base64.b64encode(screenshot_bytes).decode("utf-8")
        messages.append({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_string}"}}]
        })

        messages_print = copy.deepcopy(messages)
        for message in messages_print:
            if "image_url" in message["content"][0]:
                message["content"][0]["image_url"]["url"] = "IMAGE_URL"
        print("input messages: \n", messages_print)

        # 4. call planner model
        try_times = 8
        plan = None
        while try_times > 0:
            try:
                response = self.planner_vlm.chat.completions.create(
                    model=self.planner_model_name,
                    messages=messages,
                    max_tokens=self.planner_runtime_conf["max_tokens"],
                    temperature=self.planner_runtime_conf["temperature"],
                    extra_body={"app": "quark_brain_coder"}
                )
                print("*"*100)
                print("planner response: \n", response.choices[0].message.content)
                print("*"*100)

                _raw_planner = getattr(response.choices[0].message, "content", None)
                append_model_raw_log(
                    self.raw_llm_log_path,
                    "planner",
                    _raw_planner,
                    step=self.step_index,
                    model=self.planner_model_name,
                )

                try:
                    plan = response.choices[0].message.content.strip()
                except Exception as e:
                    print(f"Error parsing planner output: {e}")
                    print(f"Raw plan output: {repr(plan)}")
                    try:
                        as_dict = response.model_dump() if hasattr(response, "model_dump") else (
                            response if isinstance(response, dict) else {}
                        )
                        plan = (
                            as_dict.get("data", {}).get("completion")
                            or (as_dict.get("choices") or [{}])[0].get("message", {}).get("content")
                        )
                        if plan:
                            plan = plan.strip()
                    except Exception:
                        plan = None
                break
            except Exception as e:

                error_msg = str(e)
                try_times -= 1
                print(f"Planner request failed ({type(e).__name__}). Retrying... ({try_times} attempts left)")
                if "429" in error_msg or "RateLimit" in type(e).__name__:
                    time.sleep(25)
                elif "timeout" in error_msg.lower() or "connection" in error_msg.lower():
                    time.sleep(2)  
        
        if plan is None:
            error_action = {"action_type": "error_env", "text": "Planner LLM failed"}
            self.actions.append(error_action)
            return "Planner LLM failed", error_action, self.memory_text
        
        thought, action, memory, memory_actions = parse_action(plan)
        
        memory, memory_actions = self._sanitize_memory(memory, memory_actions)

        self.memory_text = memory
        json_action_dict = parsing_response_to_android_world_env_action(action)
        print("Parsed thought:", thought)
        print("Parsed action:", json_action_dict)
        print("Parsed memory:", memory)
        print("Parsed memory_actions:", memory_actions)

        # 5. execute action
        exec_action = None
        prediction = None
        if json_action_dict["action_type"] in ["click", "long_press", "drag"]:
            executor_instruction = json_action_dict["action_type"] + " " + json_action_dict.get("target", "")
            if json_action_dict["action_type"] == "drag":
                executor_instruction = executor_instruction + " direction: " + json_action_dict.get("direction", "")
            
            print(f"🔍 Calling executor with instruction: '{executor_instruction}'")
            
            if hasattr(self.executor, 'step_index'):
                
                self.executor.step_index = self.step_index
            prediction, exec_action = self.executor.predict(executor_instruction, obs)
            print(f"🔍 Executor returned - prediction: {prediction}, exec_action: {exec_action}")

        if exec_action is not None:
            
            if "x" in exec_action and exec_action["x"] is not None:
                exec_action["x"] = int(exec_action["x"])
            if "y" in exec_action and exec_action["y"] is not None:
                exec_action["y"] = int(exec_action["y"])
            
            if "direction" in exec_action and exec_action["direction"] is not None:
                exec_action["direction"] = str(exec_action["direction"]).strip().lower()
            
            json_action_dict = exec_action
            print("✅ Executor succeeded. Using its precise action:", json_action_dict)
        elif json_action_dict["action_type"] in ["click", "long_press", "drag"]:
            print("❌ Executor failed. Using planner's action:", json_action_dict)
            json_action_dict = {
                "action_type": "error_env",
                "text": f"Executor failed for instruction: '{executor_instruction}'. The error of prediction is {prediction}."
            }

        # 6. update history
        self.history_responses.append(plan)
        self.actions.append(json_action_dict)
        self.step_index += 1

        return plan, json_action_dict, memory, memory_actions

    def get_current_screenshot(self):
        """Return the screenshot used at the current step, for logging."""
        if self.history_images:
            return self.history_images[-1]
        return None

    def reset(self):
        self.instructions = []
        self.history_images = []
        self.history_responses = []
        self.actions = []
        self.memory_text = ""
        self.step_index = 1
