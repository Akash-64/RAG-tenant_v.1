"""Built-in benchmark corpus and curated evaluation questions with known answers and source passages."""

BUILTIN_CORPUS: list[dict[str, str]] = [
    {
        "filename": "eval_leave_policy.txt",
        "content": (
            "Annual Leave\n\n"
            "Full-time employees accrue 20 days of annual leave per calendar year, prorated for anyone "
            "who joins partway through the year. Unused annual leave can be carried over into the next "
            "year, but no more than 5 days may be carried over, and carried-over days must be used "
            "within the first three months of the new year.\n\n"
            "Sick Leave\n\n"
            "Employees are entitled to 10 paid sick days per year. A doctor's note is required for any "
            "sick leave lasting more than three consecutive days. Sick leave does not carry over to "
            "the next year and unused days are not paid out.\n\n"
            "Parental Leave\n\n"
            "New parents are eligible for 16 weeks of paid parental leave, available to either parent "
            "regardless of gender, and usable any time within the first year after the child's birth "
            "or adoption. Parental leave can be split into two separate blocks if needed.\n\n"
            "Notice Periods\n\n"
            "Employees who resign must give at least 4 weeks of written notice. During the first 90 "
            "days of employment, known as the probation period, the required notice period is reduced "
            "to 1 week for either party.\n\n"
            "Probation Period\n\n"
            "New employees are on a 90 day probation period during which performance and fit are "
            "formally reviewed. Either the employee or the company may end the employment relationship "
            "during probation with 1 week of notice.\n\n"
            "Remote Work\n\n"
            "Employees may work remotely up to 3 days per week with manager approval. Fully remote "
            "arrangements require director-level sign-off and are reviewed every 6 months."
        ),
    },
    {
        "filename": "eval_product_faq.txt",
        "content": (
            "Pricing\n\n"
            "The Starter plan costs 19 dollars per month and includes up to 3 team members. The Pro "
            "plan costs 49 dollars per month and includes up to 15 team members and priority support. "
            "Annual billing gives a 20 percent discount compared to paying monthly.\n\n"
            "Refund Policy\n\n"
            "New subscriptions can be refunded in full within 14 days of purchase, no questions asked. "
            "After 14 days, refunds are only issued for billing errors or duplicate charges, not for "
            "general dissatisfaction.\n\n"
            "Supported Platforms\n\n"
            "The product is available as a web app, a desktop app for Windows and macOS, and a mobile "
            "app for iOS and Android. The Linux desktop app is currently in beta and must be requested "
            "through support.\n\n"
            "Data Retention\n\n"
            "Deleted projects are kept in a recoverable trash folder for 30 days before being "
            "permanently erased. Account data for cancelled subscriptions is retained for 90 days in "
            "case the customer resubscribes, then permanently deleted.\n\n"
            "Support Hours\n\n"
            "Email support is available 24 hours a day, 7 days a week, with a typical first response "
            "time of 4 hours. Live chat support is available Monday through Friday, 9 AM to 6 PM "
            "Eastern time.\n\n"
            "API Rate Limits\n\n"
            "The API allows 100 requests per minute on the Starter plan and 500 requests per minute on "
            "the Pro plan. Requests beyond the limit receive a 429 response and should be retried with "
            "exponential backoff."
        ),
    },
    {
        "filename": "eval_science_facts.txt",
        "content": (
            "Water and Boiling Point\n\n"
            "Water boils at 100 degrees Celsius, which is 212 degrees Fahrenheit, at standard "
            "atmospheric pressure at sea level. At higher altitudes, where atmospheric pressure is "
            "lower, water boils at a lower temperature.\n\n"
            "The Speed of Light\n\n"
            "Light travels at approximately 299,792 kilometers per second in a vacuum. This is the "
            "maximum speed at which information or matter can travel according to the theory of "
            "relativity.\n\n"
            "Photosynthesis\n\n"
            "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide "
            "into glucose and oxygen. It takes place primarily in the chloroplasts of plant cells, "
            "using a pigment called chlorophyll to capture light energy.\n\n"
            "Gravity\n\n"
            "Gravity is the force that attracts two bodies with mass toward each other. On Earth's "
            "surface, objects accelerate toward the ground at approximately 9.8 meters per second "
            "squared, regardless of their mass, when air resistance is ignored.\n\n"
            "DNA\n\n"
            "DNA, or deoxyribonucleic acid, carries the genetic instructions used in the growth, "
            "development, and reproduction of all known living organisms. It is structured as a "
            "double helix made of two strands wound around each other.\n\n"
            "The Human Heart\n\n"
            "The average adult human heart beats around 60 to 100 times per minute at rest and pumps "
            "roughly 5 liters of blood through the body every minute."
        ),
    },
]

BUILTIN_EVAL_QUESTIONS: list[dict] = [
    {
        "id": "q1",
        "type": "factoid",
        "question": "How many days of annual leave do full-time employees accrue per year?",
        "expected_answer": "Full-time employees accrue 20 days of annual leave per calendar year.",
        "gold_document": "eval_leave_policy.txt",
        "gold_passage": "20 days of annual leave per calendar year",
    },
    {
        "id": "q2",
        "type": "factoid",
        "question": "How long is paid parental leave and can it be split?",
        "expected_answer": "Paid parental leave is 16 weeks and can be split into two separate blocks.",
        "gold_document": "eval_leave_policy.txt",
        "gold_passage": "16 weeks of paid parental leave",
    },
    {
        "id": "q3",
        "type": "factoid",
        "question": "How much does the Pro plan cost per month and how many team members does it include?",
        "expected_answer": "The Pro plan costs 49 dollars per month and includes up to 15 team members.",
        "gold_document": "eval_product_faq.txt",
        "gold_passage": "Pro plan costs 49 dollars per month and includes up to 15 team members",
    },
    {
        "id": "q4",
        "type": "factoid",
        "question": "How long are deleted projects kept in the trash folder before permanent erasure?",
        "expected_answer": "Deleted projects are kept in a recoverable trash folder for 30 days.",
        "gold_document": "eval_product_faq.txt",
        "gold_passage": "kept in a recoverable trash folder for 30 days",
    },
    {
        "id": "q5",
        "type": "factoid",
        "question": "What does photosynthesis produce from sunlight, water, and carbon dioxide?",
        "expected_answer": "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
        "gold_document": "eval_science_facts.txt",
        "gold_passage": "glucose and oxygen",
    },
    {
        "id": "q6",
        "type": "paraphrase",
        "question": "If I cancel right after signing up, within how many days can I get a full refund?",
        "expected_answer": "New subscriptions can be refunded in full within 14 days of purchase.",
        "gold_document": "eval_product_faq.txt",
        "gold_passage": "refunded in full within 14 days",
    },
    {
        "id": "q7",
        "type": "paraphrase",
        "question": "What is the maximum number of unused vacation days that roll over to next year?",
        "expected_answer": "No more than 5 unused annual leave days may be carried over into the next year.",
        "gold_document": "eval_leave_policy.txt",
        "gold_passage": "no more than 5 days may be carried over",
    },
    {
        "id": "q8",
        "type": "paraphrase",
        "question": "According to relativity, what is the fastest speed matter or information can travel?",
        "expected_answer": "Light travels at approximately 299,792 kilometers per second in a vacuum, the maximum speed.",
        "gold_document": "eval_science_facts.txt",
        "gold_passage": "299,792 kilometers per second",
    },
    {
        "id": "q9",
        "type": "ambiguous",
        "question": "remote days allowed",
        "expected_answer": "Employees may work remotely up to 3 days per week with manager approval.",
        "gold_document": "eval_leave_policy.txt",
        "gold_passage": "up to 3 days per week",
    },
    {
        "id": "q10",
        "type": "ambiguous",
        "question": "api limits pro",
        "expected_answer": "The API allows 500 requests per minute on the Pro plan.",
        "gold_document": "eval_product_faq.txt",
        "gold_passage": "500 requests per minute on the Pro plan",
    },
    {
        "id": "q11",
        "type": "no_answer",
        "question": "What is the refund policy for the Enterprise plan?",
        "expected_answer": None,
        "gold_document": None,
        "gold_passage": None,
    },
    {
        "id": "q12",
        "type": "no_answer",
        "question": "What is the boiling point of mercury in Celsius?",
        "expected_answer": None,
        "gold_document": None,
        "gold_passage": None,
    },
]
