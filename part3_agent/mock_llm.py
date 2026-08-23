"""
mock_llm.py — Deterministic MOCK_LLM Response Generator
Zero network calls, zero API keys. Default mode for all transcripts.
"""

SIMILARITY_THRESHOLD = 0.35  # Cosine similarity threshold for grounded answers


def mock_generate(intent, retrieved_chunks=None, tool_output=None, user_input=""):
    """
    Template-based deterministic response generator.

    Args:
        intent: One of "policy", "return_risk", "product_category"
        retrieved_chunks: List of dicts with "text", "score", "doc_id", "doc_title"
        tool_output: Dict from check_return_risk or classify_product_image
        user_input: Original user query (for context in response)

    Returns:
        Dict with "answer", "source", "confidence"
    """
    if intent == "policy":
        if not retrieved_chunks or len(retrieved_chunks) == 0:
            return {
                "answer": "I don't have a confident policy answer for that "
                          "-- please check with a human agent.",
                "source": "policy_kb",
                "confidence": 0.0,
            }

        best = max(retrieved_chunks, key=lambda c: c["score"])

        # Output-side guardrail: refuse if similarity is below threshold
        if best["score"] < SIMILARITY_THRESHOLD:
            return {
                "answer": (
                    f"I don't have a confident policy answer for that. "
                    f"The best match I found has a similarity score of {best['score']:.4f}, "
                    f"which is below the confidence threshold of {SIMILARITY_THRESHOLD}. "
                    f"Please check with a human agent for accurate information."
                ),
                "source": "policy_kb",
                "confidence": best["score"],
                "guardrail": "output_groundedness",
                "threshold": SIMILARITY_THRESHOLD,
                "actual_score": best["score"],
            }

        # Gather relevant chunks specifically from the best-matching document
        relevant_texts = []
        for chunk in retrieved_chunks:
            if chunk["doc_id"] == best["doc_id"] and chunk["score"] >= SIMILARITY_THRESHOLD:
                relevant_texts.append(chunk["text"])

        if not relevant_texts:
            relevant_texts = [best["text"]]

        combined_answer = " ".join(relevant_texts)
        return {
            "answer": combined_answer,
            "source": f"policy_kb (doc: {best['doc_id']} - {best['doc_title']})",
            "confidence": best["score"],
        }

    elif intent == "return_risk":
        if not tool_output:
            return {
                "answer": "I could not assess the return risk. Please provide valid order features.",
                "source": "return_risk_tool",
                "confidence": 0.0,
            }
        prob = tool_output["return_probability"]
        bucket = tool_output["risk_bucket"]
        return {
            "answer": (
                f"This order has a **{bucket}** return risk "
                f"(predicted return probability: {prob:.4f}). "
                f"{'Recommend proactive customer outreach to reduce return likelihood.' if bucket == 'High' else ''}"
                f"{'Consider standard monitoring.' if bucket == 'Medium' else ''}"
                f"{'No special action needed.' if bucket == 'Low' else ''}"
            ),
            "source": "return_risk_tool",
            "confidence": prob,
        }

    elif intent == "product_category":
        if not tool_output:
            return {
                "answer": "I could not classify the product image. Please provide a valid image path.",
                "source": "image_classifier_tool",
                "confidence": 0.0,
            }
        label = tool_output["label"]
        conf = tool_output["confidence"]
        return {
            "answer": (
                f"This product image looks like: **{label}** "
                f"(confidence: {conf:.4f})."
            ),
            "source": "image_classifier_tool",
            "confidence": conf,
        }

    elif intent == "unclear":
        return {
            "answer": "I can help with return policies, checking an order's return risk, or identifying a product's category. Could you rephrase your question?",
            "source": "policy_kb",
            "confidence": 0.0,
        }

    else:
        return {
            "answer": "I'm sorry, I can only help with Flipkart order-related queries "
                      "(policy questions, return risk assessment, and product image classification).",
            "source": "unknown",
            "confidence": 0.0,
        }
