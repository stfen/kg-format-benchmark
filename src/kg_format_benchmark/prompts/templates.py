"""The wording of every prompt, in one place so it stays identical across conditions."""

SYSTEM_PROMPT = "You are a question answering assistant."

FACTS_INSTRUCTION = (
    "Below are facts from a knowledge graph, written as {description}.\n\n{facts}\n\nUsing these facts, answer the question."
)
NO_FACTS_INSTRUCTION = "Answer the question from your own knowledge."
QUESTION_LINE = "Question: {text}"
OPTION_LINE = "{letter}) {text}"

ANSWER_SEPARATOR = "|"  # open questions: answers in the reply are split on this
OPEN_ANSWER_INSTRUCTION = (
    f"Reply with only the answer entity name(s), most likely first, separated by ' {ANSWER_SEPARATOR} '. No explanation."
)
CHOICE_ANSWER_INSTRUCTION = "Reply with only the letter ({letters}) of the correct option."
