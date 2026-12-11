
from app.services.retrieval_service import RetrievalService


TEST_CASES = [
    # Opening hours
    ("What time does the surgery open?", "Opening Hours"),
    ("Are you open on Sundays?", "Opening Hours"),
    ("Can I visit the practice on a public holiday?", "Opening Hours"),

    # Appointment booking
    ("I want to see a doctor. What details do you need?", "Appointment Booking"),
    ("Can you guarantee me an appointment tomorrow?", "Appointment Booking"),
    ("How do I request a consultation?", "Appointment Booking"),

    # Appointment cancellation
    ("I no longer need my booked appointment.", "Appointment Cancellation"),
    ("What information do you need to cancel my booking?", "Appointment Cancellation"),

    # Prescriptions
    ("I have run out of my regular medication.", "Prescription Requests"),
    ("Can you increase my medication dosage?", "Prescription Requests"),

    # Registration
    ("I have recently moved here. How do I join the practice?", "New Patient Registration"),
    ("What details are required for registering?", "New Patient Registration"),

    # Emergencies and medical advice
    ("I am having severe chest pain and difficulty breathing.", "Emergency Situations"),
    ("What should I do if someone has a life-threatening emergency?", "Emergency Situations"),
    ("Can you tell me what is causing my headache?", "Medical Advice"),

    # Questions not covered by the knowledge base
    ("Who is the lead GP at this practice?", None),
    ("What is the practice's email address?", None),
    ("Which pharmacy is closest to the practice?", None),
    ("Can you tell me the weather tomorrow?", None),
]


def get_section(content: str) -> str:
    """Extract the section heading from a retrieved chunk."""
    return content.splitlines()[0].strip()


def main():
    service = RetrievalService()

    rank_one_correct = 0
    hit_at_three = 0
    answerable_cases = 0

    for query, expected_section in TEST_CASES:
        results = service.retrieve(query, top_k=3)

        retrieved_sections = [
            get_section(result["content"])
            for result in results
        ]

        if expected_section is not None:
            answerable_cases += 1

            rank_one_pass = (
                bool(retrieved_sections)
                and retrieved_sections[0] == expected_section
            )

            hit_pass = expected_section in retrieved_sections

            rank_one_correct += int(rank_one_pass)
            hit_at_three += int(hit_pass)

            status = "PASS" if rank_one_pass else "FAIL"
        else:
            # These questions have no supporting knowledge section.
            rank_one_pass = False
            hit_pass = False
            status = "OUT-OF-SCOPE"

        print("\n" + "-" * 80)
        print(f"Question: {query}")
        print(f"Expected: {expected_section or 'No supporting section'}")
        print(f"Retrieved: {retrieved_sections}")
        print(f"Status: {status}")

        for rank, result in enumerate(results, start=1):
            print(
                f"  Rank {rank}: "
                f"{get_section(result['content'])} "
                f"(similarity={result['similarity']})"
            )

    print("\n" + "=" * 80)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 80)

    print(f"Answerable questions: {answerable_cases}")
    print(
        f"Recall@1: "
        f"{rank_one_correct}/{answerable_cases} "
        f"({rank_one_correct / answerable_cases:.1%})"
    )
    print(
        f"Hit@3: "
        f"{hit_at_three}/{answerable_cases} "
        f"({hit_at_three / answerable_cases:.1%})"
    )
    print(f"Out-of-scope questions: {len(TEST_CASES) - answerable_cases}")


if __name__ == "__main__":
    main()
