"""The wording of every prompt, in one place so it stays identical across conditions."""

SYSTEM_PROMPT = "You are a question answering assistant."

FACTS_INSTRUCTION = (
    "Below are facts from a knowledge graph, written as {description}.\n\n{facts}\n\nUsing these facts, answer the question."
)
NO_FACTS_INSTRUCTION = "Answer the question from your own knowledge."
QUESTION_LINE = "Question: {text}"
OPTION_LINE = "{letter}) {text}"

# KG embedding condition: the facts block holds this marker, which the model backend replaces by one
# soft-prompt vector per subject, relation and object (and time); the rest of the prompt is unchanged.
KG_EMBEDDING_DESCRIPTION = "knowledge graph embeddings (one vector each for subject, relation and object)"
KG_EMBEDDING_PLACEHOLDER = "<kg-embeddings>"

ANSWER_SEPARATOR = "|"  # open questions: answers in the reply are split on this
OPEN_ANSWER_INSTRUCTION = (
    f"Reply with only the answer entity name(s), most likely first, separated by ' {ANSWER_SEPARATOR} '. No explanation."
)
CHOICE_ANSWER_INSTRUCTION = "Reply with only the letter ({letters}) of the correct option."
