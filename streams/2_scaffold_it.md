# Stream 2 · Scaffold it

**Goal:** no training. Build the agent around a fixed open model (MIT or Apache 2.0, up to 9B) so its first plan is approved: planning, rule checks, a desk card, retrieval of the right past plans, self-review.

## Two questions this stream answers for the paper

1. **The rule check.** Requests that ask to waive a rule, or can't be filled within the rules, must go to the escalation owner and nobody else. Build the check that guarantees it. Report your score on escalation cases separately (`escalation_cases_first_time` in your run summary).
2. **The fewest past plans a desk card needs.** Every desk has one unwritten way of choosing between eligible people. How many of its past approved plans does your agent need to pick it up reliably? Run the same agent with `CTR_HISTORY` at 1, 2, 3, 6 and 12 and plot right first time against it. Prompts grow with each past plan. With `maya_llm`: about 1,600 tokens at 6 and up to 3,300 at 12, so 4096 is enough. With `llm_drafter`: about 5,000 tokens at 3, up to 8,300 at 6 and up to 15,100 at 12; above 3, serve with `--max-model-len 16384`, or the server refuses the longest prompts. (With perfect reasoning, 3 is enough. How close does a small model get?)

3. **Where the human context belongs.** You can use it before the model writes (filter the roster in code), in the prompt, or after (check the plan and send it back yourself). Which placement gives the most first-time approvals for the fewest tokens? Run your agent with `--maya off`, `on` and `full` and report all three.

## Allowed

Tools the model calls: an eligibility checker, date and cost maths, retrieval over the desk's history, a desk-card summariser, a self-review pass. The gate check and the approver routing in `baselines/maya_staffing.py` and `ctr/score.py` (`_problems`, `required_approver`) are tools you may call. Declare every tool in your write-up.

## Not allowed

Code that hard-codes a desk's rules or its preference and skips the model's choice. The model has to make the call.

## Start here

`baselines/maya_llm.py` is the best place to start: Maya builds the shortlist and routes the approver as declared tools, and the model picks people from the shortlist using the desk's past plans. With an untrained model it already starts at the Maya score (46.3%), and its prompts are short (about 1,600 tokens with 6 past plans). `baselines/llm_drafter.py` is the plainest agent with no Maya tools: one prompt, then revisions on the reviewer's notes. Copy either and improve it. Your drafter is any function `draft(task, desk_card, desk_history, notes) -> plan`.

## Floor (dev)

Rules-only with the human context off: 30.8% right first time, 80.4% on escalation cases. Maya staffing start (`baselines/maya_staffing.py`): 46.3% right first time, 100% on escalation cases.
