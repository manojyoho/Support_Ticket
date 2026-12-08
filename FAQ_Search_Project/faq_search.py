
import numpy as np
import re
from sentence_transformers import SentenceTransformer

# Step 1: Create 12 FAQ questions and answers

faqs = [
    # HR FAQs
    {
        "category": "HR",
        "question": "How can I apply for annual leave?",
        "answer": "Submit a leave request through the HR portal and wait for manager approval."
    },
    {
        "category": "HR",
        "question": "What guidelines apply to remote working arrangements?",
        "answer": "Employees should follow the approved remote working policy and get manager approval when required."
    },
    {
        "category": "HR",
        "question": "How is employee attendance recorded?",
        "answer": "Attendance is recorded through the company's attendance management system."
    },
    {
        "category": "HR",
        "question": "When are employee performance reviews conducted?",
        "answer": "Performance reviews are conducted according to the company's review cycle."
    },

    # IT FAQs
    {
        "category": "IT",
        "question": "How can I regain access to my company account?",
        "answer": "Use the password reset portal. If access is not restored, contact the IT support team."
    },
    {
        "category": "IT",
        "question": "How do I reset my account password?",
        "answer": "Open the password reset page, verify your identity and create a new password."
    },
    {
        "category": "IT",
        "question": "How can I request new software installation?",
        "answer": "Raise a software installation request with the IT department."
    },
    {
        "category": "IT",
        "question": "What should I do if I receive a suspicious email?",
        "answer": "Do not click suspicious links. Report the email to the IT security team."
    },

    # Payroll FAQs
    {
        "category": "Payroll",
        "question": "What is the monthly compensation payment schedule?",
        "answer": "The payroll department follows the company's monthly payment schedule."
    },
    {
        "category": "Payroll",
        "question": "Where can I download my monthly payslip?",
        "answer": "Log in to the employee payroll portal and open the payslip section."
    },
    {
        "category": "Payroll",
        "question": "Why are deductions shown in my monthly payment?",
        "answer": "Payment deductions may include taxes and other authorised deductions."
    },
    {
        "category": "Payroll",
        "question": "How can I update my bank account details?",
        "answer": "Submit updated bank information through the payroll portal for verification."
    }
]

print("Total FAQs:", len(faqs))


# Step 2: Load the sentence transformer model

model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 3: Prepare FAQ questions and answers

faq_texts = [
    faq["question"] + " " + faq["answer"]
    for faq in faqs
]


# Step 4: Convert FAQ text into embeddings

faq_embeddings = model.encode(faq_texts)

print("FAQ embeddings created successfully!")


# Step 5: Implement cosine similarity using NumPy

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)

    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = dot_product / (norm_a * norm_b)

    return float(similarity)


# Step 6: Create semantic search function

def semantic_search(query, top_k=3):

    query_embedding = model.encode(query)

    scores = []

    for i, faq_embedding in enumerate(faq_embeddings):
        score = cosine_similarity(query_embedding, faq_embedding)
        scores.append((i, score))

    scores.sort(key=lambda item: item[1], reverse=True)

    results = []

    for index, score in scores[:top_k]:
        results.append({
            "category": faqs[index]["category"],
            "question": faqs[index]["question"],
            "answer": faqs[index]["answer"],
            "score": round(score, 3)
        })

    return results


# Step 7: Create keyword search function

def keyword_search(query):

    stop_words = {
        "i", "is", "the", "a", "an", "my",
        "when", "what", "are", "do", "how",
        "to", "for", "from", "in", "on",
        "of", "and", "should", "please",
        "me", "can", "you"
    }

    query_words = set(re.findall(r"\b\w+\b", query.lower()))
    query_words = query_words - stop_words

    best_result = None
    best_score = 0

    for faq in faqs:

        faq_content = (
            faq["question"] + " " + faq["answer"]
        ).lower()

        faq_words = set(re.findall(r"\b\w+\b", faq_content))

        common_words = query_words.intersection(faq_words)

        score = len(common_words)

        if score > best_score:
            best_score = score
            best_result = faq

    return best_result


# Step 8: Test the required queries

queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules"
]

comparison_rows = []

print("\n---------- SEARCH RESULTS ----------")

for query in queries:

    keyword_result = keyword_search(query)

    semantic_results = semantic_search(query, top_k=3)

    if keyword_result:
        keyword_text = keyword_result["question"]
    else:
        keyword_text = "No keyword match"

    semantic_text = semantic_results[0]["question"]

    comparison_rows.append({
        "Query": query,
        "Keyword result": keyword_text,
        "Semantic result": semantic_text
    })

    print("\nQuery:", query)

    print("Keyword result:", keyword_text)

    print("Semantic results:")

    for result in semantic_results:
        print(
            result["category"],
            "|",
            result["question"],
            "| Score:",
            result["score"]
        )


# Step 9: Print the comparison table

print("\n---------- KEYWORD VS SEMANTIC SEARCH ----------")

print(
    f"{'Query':<30} | "
    f"{'Keyword result':<48} | "
    f"{'Semantic result'}"
)

print("-" * 130)

for row in comparison_rows:

    print(
        f"{row['Query']:<30} | "
        f"{row['Keyword result']:<48} | "
        f"{row['Semantic result']}"
    )
    print()