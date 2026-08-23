"""
kb/policies.py — Flipkart Policy Knowledge Base
12+ policy documents covering return windows, COD refunds, delivery SLAs,
and reverse-pickup eligibility. Each document is 2-4 sentences.
"""

POLICY_DOCUMENTS = [
    {
        "id": "POL-001",
        "title": "Apparel, Clothing & Footwear Return Window",
        "text": (
            "Apparel, clothing, fashion, and footwear products are eligible for return within 30 days of delivery. "
            "Items must be unused, unwashed, and in their original packaging with all tags attached. "
            "Innerwear is non-returnable for hygiene reasons."
        ),
    },
    {
        "id": "POL-002",
        "title": "Electronics Return Window",
        "text": (
            "Electronics products including smartphones, laptops, and accessories can be returned "
            "within 10 days of delivery. The product must be in its original condition with all "
            "accessories, manuals, and packaging intact. Software-activated devices may only be "
            "eligible for replacement, not refund."
        ),
    },
    {
        "id": "POL-003",
        "title": "Home & Kitchen Return Window",
        "text": (
            "Home and kitchen products are eligible for return within 15 days of delivery. "
            "Large appliances must be returned in original packaging and may require a scheduled "
            "pickup appointment. Installed products are not eligible for return."
        ),
    },
    {
        "id": "POL-004",
        "title": "COD Refund Timeline & Cash Refund Policy",
        "text": (
            "For Cash on Delivery (COD) orders, refunds are processed within 7-10 business days "
            "after the returned item is received and inspected at our warehouse. Cash refunds are "
            "not handed over in physical cash; instead, COD refunds are issued directly to the "
            "customer's bank account via NEFT or to their Flipkart wallet."
        ),
    },
    {
        "id": "POL-005",
        "title": "Prepaid Order Refund Timeline",
        "text": (
            "For prepaid orders paid via credit card, debit card, UPI, or net banking, refunds "
            "are initiated within 3-5 business days after the return is approved. The amount "
            "typically reflects in the original payment method within 5-7 additional business days "
            "depending on the bank."
        ),
    },
    {
        "id": "POL-006",
        "title": "Standard Delivery SLA",
        "text": (
            "Standard delivery for metro cities is 2-4 business days from the date of order. "
            "For tier-2 and tier-3 cities, delivery takes 4-7 business days. Remote or rural "
            "areas may take up to 10 business days."
        ),
    },
    {
        "id": "POL-007",
        "title": "Express Delivery SLA",
        "text": (
            "Flipkart Plus members are eligible for free express delivery on selected items, "
            "with guaranteed delivery within 1-2 business days in serviceable pin codes. "
            "Express delivery is available for orders placed before 2 PM IST."
        ),
    },
    {
        "id": "POL-008",
        "title": "Reverse Pickup Eligibility",
        "text": (
            "Reverse pickup is available for most returnable products in serviceable pin codes. "
            "Customers can schedule a pickup through the Flipkart app or website within the "
            "return window. Items above INR 500 in value are eligible for free reverse pickup."
        ),
    },
    {
        "id": "POL-009",
        "title": "Reverse Pickup for Large Items",
        "text": (
            "For large items such as furniture, large appliances, and gym equipment, reverse "
            "pickup must be scheduled at least 48 hours in advance. A logistics partner will "
            "coordinate the pickup time with the customer directly."
        ),
    },
    {
        "id": "POL-010",
        "title": "Damaged or Defective Product Policy",
        "text": (
            "If a product arrives damaged or defective, the customer can request a replacement "
            "or full refund within 48 hours of delivery. Photographic evidence of the damage "
            "must be uploaded through the Flipkart app. Replacement is subject to stock availability."
        ),
    },
    {
        "id": "POL-011",
        "title": "Warranty Claims Process",
        "text": (
            "For products under manufacturer warranty, customers must contact the brand's "
            "authorized service center directly. Flipkart facilitates warranty claims only "
            "for Flipkart-assured products within the first 6 months of purchase."
        ),
    },
    {
        "id": "POL-012",
        "title": "Non-Returnable Items Policy",
        "text": (
            "Certain product categories are non-returnable including grocery items, personal "
            "care products once opened, customized or personalized items, and digital products "
            "such as e-books or software licenses. Gift cards are also non-refundable."
        ),
    },
    {
        "id": "POL-013",
        "title": "Beauty Products Return Policy",
        "text": (
            "Beauty and personal care products can be returned within 15 days if unopened and "
            "in original sealed packaging. Opened beauty products are eligible for return only "
            "if they are defective or significantly different from the listing description."
        ),
    },
    {
        "id": "POL-014",
        "title": "Books Return Policy",
        "text": (
            "Books can be returned within 10 days of delivery if they arrive damaged, have "
            "missing pages, or are the wrong edition. Books returned due to change of mind "
            "must be in unread condition with no markings."
        ),
    },
    {
        "id": "POL-015",
        "title": "Discounts and Promotional Coupons Policy",
        "text": (
            "Discounts, promotional vouchers, and coupon offers are applied automatically at checkout during eligible sales. "
            "Customer support agents cannot generate manual discount codes or offer personalized free discounts on demand. "
            "Customers should check the Flipkart Deals page for active promotional offers."
        ),
    },
]


def get_chunks():
    """
    Chunk each policy document sentence-wise.
    Returns list of dicts: {chunk_id, doc_id, doc_title, text, sentence_index}
    """
    chunks = []
    for doc in POLICY_DOCUMENTS:
        # Split on period followed by space (preserving sentence boundaries)
        sentences = [s.strip() for s in doc["text"].split(". ") if s.strip()]
        for i, sentence in enumerate(sentences):
            # Re-add period if it was removed by split
            if not sentence.endswith("."):
                sentence += "."
            chunks.append({
                "chunk_id": f"{doc['id']}_S{i}",
                "doc_id": doc["id"],
                "doc_title": doc["title"],
                "text": sentence,
                "sentence_index": i,
            })
    return chunks


# Pre-built retrieval answer key for evaluation (Task 10)
# For each test query, which document(s) are relevant
RETRIEVAL_ANSWER_KEY = [
    {
        "query": "What is the return window for shoes and clothing?",
        "relevant_docs": ["POL-001"],
    },
    {
        "query": "How long does a COD refund take?",
        "relevant_docs": ["POL-004"],
    },
    {
        "query": "How many days for delivery to a small town?",
        "relevant_docs": ["POL-006"],
    },
    {
        "query": "Can I schedule a reverse pickup for a returned refrigerator?",
        "relevant_docs": ["POL-008", "POL-009"],
    },
    {
        "query": "I received a broken laptop, what should I do?",
        "relevant_docs": ["POL-010"],
    },
    {
        "query": "Can I return an opened perfume bottle?",
        "relevant_docs": ["POL-013"],
    },
]


if __name__ == "__main__":
    chunks = get_chunks()
    print(f"Total policy documents: {len(POLICY_DOCUMENTS)}")
    print(f"Total chunks (sentences): {len(chunks)}")
    for c in chunks[:5]:
        print(f"  {c['chunk_id']}: [{c['doc_id']}] {c['text'][:80]}...")
