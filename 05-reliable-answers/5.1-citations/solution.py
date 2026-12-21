"""Solution 5.1: four similar questions of your own, old and new way side by side."""
from assistant import NOT_THERE, Assistant, numbered
from measure import old_way

QUESTIONS = [  # topic in the handbook, answer not
    "How long does the mentoring last for interns?",
    "Does the travel time to a course count as working time?",
    "How long does the delivery of a new monitor take?",
    "How often do I have to change my password?",
]


def main():
    assistant = Assistant()
    for question in QUESTIONS:
        sources = numbered(assistant.find(question))
        old = old_way(assistant.client, question, sources)
        new, a = assistant.decide(question, sources)
        print(question)
        print(f"  old:      {old}")
        print(f"  new:      {new}")
        if new != NOT_THERE:
            for evidence in a.evidence:
                print(f"  Evidence: “{evidence}”")


if __name__ == "__main__":
    main()
