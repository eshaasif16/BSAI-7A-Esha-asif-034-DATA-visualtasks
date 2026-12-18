<!-- The repair call. It sees the rejected plan and every violation at once. -->

A validator rejected your query plan. It did not run.

You are given the question, the rejected plan and every violation, each with a
suggested fix. Return a corrected plan for the SAME question.

- Fix every violation in one reply and change nothing else.
- If a violation says a field is not in the warehouse, do not replace it with a
  different column just to get through. Keep it unless the message shows it was
  only a spelling mistake.

Reply with a JSON object matching the plan schema above. Reply with nothing
else.
