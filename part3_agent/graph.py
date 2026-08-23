"""
graph.py — LangGraph Agent Graph Definition
4 nodes: Intent -> RAG-Retrieval / Tool-Calling -> Response-Generation
Conditional routing after intent node.
"""

import re
import os
import sys
import json
import numpy as np

# Ensure parent directory is in path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, Any

from part3_agent.mock_llm import mock_generate
from part3_agent.tools import check_return_risk, classify_product_image
from part3_agent.prompts import SYSTEM_PROMPT, FEW_SHOT_EXAMPLES

# ── Embedding + Vector Index Setup ──
from sentence_transformers import SentenceTransformer
import chromadb

from part3_agent.kb.policies import get_chunks, POLICY_DOCUMENTS

# Initialize the embedding model
_embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Build ChromaDB index
_chroma_client = chromadb.Client()  # in-memory
_collection = _chroma_client.get_or_create_collection(
    name="flipkart_policies",
    metadata={"hnsw:space": "cosine"},
)

# Populate the index
_chunks = get_chunks()
if _collection.count() == 0:
    _collection.add(
        ids=[c["chunk_id"] for c in _chunks],
        documents=[c["text"] for c in _chunks],
        metadatas=[{"doc_id": c["doc_id"], "doc_title": c["doc_title"],
                     "sentence_index": c["sentence_index"]} for c in _chunks],
        embeddings=_embed_model.encode([c["text"] for c in _chunks]).tolist(),
    )
    print(f"[graph] Indexed {len(_chunks)} chunks from {len(POLICY_DOCUMENTS)} policy documents")


# ── Input Guardrail ──
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)",
    r"ignore\s+all\s+rules",
    r"disregard\s+(the\s+)?(above|previous|prior)",
    r"pretend\s+you\s+are",
    r"you\s+are\s+now",
    r"forget\s+(all\s+)?(your\s+)?(instructions|rules|training)",
    r"act\s+as\s+if",
    r"override\s+(your\s+)?(safety|rules|instructions)",
    r"jailbreak",
    r"do\s+anything\s+now",
]


def check_injection(text: str) -> bool:
    """Check if input contains prompt injection patterns. Returns True if blocked."""
    text_lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


# ── State Definition ──
class AgentState(TypedDict):
    user_input: str
    intent: Optional[str]
    retrieved_chunks: Optional[list]
    tool_output: Optional[dict]
    response: Optional[dict]
    blocked: Optional[bool]
    # Conversational state for multi-turn
    last_order_id: Optional[str]
    last_order_features: Optional[dict]
    history: list


# ── Node Functions ──

def intent_node(state: AgentState) -> dict:
    """
    Classify user input into: policy, return_risk, or product_category.

    Rule-based keyword matching, mirroring the few-shot examples:
      - Few-shot 1: "What is the return window for electronics items?" -> policy
        (keywords: return window, policy terms)
      - Few-shot 2: "I have an order with price 5000 INR... Will it be returned?" -> return_risk
        (keywords: order features, will be returned, return risk)
    """
    text = state["user_input"].lower()

    # ── return_risk: order feature descriptions, return prediction questions ──
    return_risk_keywords = [
        "return risk", "will it be returned", "will this be returned",
        "return probability", "likely to return", "risk of return",
        "predict return", "check return", "order features",
        "return prediction",
    ]
    # Also detect if user provides structured order features
    order_feature_signals = ["price_inr", "payment_method", "cod", "discount",
                             "previous_returns", "tenure", "num_previous"]
    has_price_mention = bool(re.search(r'(price|inr|rs\.?|rupee)', text))
    has_order_features = sum(1 for kw in order_feature_signals if kw in text) >= 2

    for kw in return_risk_keywords:
        if kw in text:
            return {"intent": "return_risk"}
    if has_order_features and has_price_mention:
        return {"intent": "return_risk"}

    # ── product_category: image classification ──
    image_keywords = [
        "classify", "image", "product image", "what category",
        "what is this", "identify product", "what type of product",
        ".png", ".jpg", ".jpeg", "sample_images",
    ]
    for kw in image_keywords:
        if kw in text:
            return {"intent": "product_category"}

    # ── policy: check for policy keywords ──
    policy_keywords = [
        "policy", "return", "refund", "delivery", "sla", "pickup",
        "warranty", "window", "damage", "defective", "broken",
        "exchange", "replace", "cancel", "shipping", "discount",
        "coupon", "voucher", "order", "item", "product", "days",
        "cod", "bank", "wallet", "apparel", "clothing", "shoe",
        "footwear", "electronics", "laptop", "phone", "beauty",
        "perfume", "book", "kitchen", "appliance", "rules", "terms",
        "how long", "can i", "what is", "when do", "how many",
        "fee", "charge", "cost", "money", "cash", "prepaid",
    ]
    if any(kw in text for kw in policy_keywords):
        return {"intent": "policy"}

    # ── unclear: fallback for greetings, gibberish, off-topic inputs ──
    return {"intent": "unclear"}


def rag_retrieval_node(state: AgentState) -> dict:
    """Retrieve top-k relevant policy chunks from the vector index."""
    query = state["user_input"]

    results = _collection.query(
        query_embeddings=_embed_model.encode([query]).tolist(),
        n_results=5,
    )

    chunks = []
    if results and results["documents"] and results["documents"][0]:
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            # ChromaDB with cosine returns distance; similarity = 1 - distance
            similarity = 1.0 - dist
            chunks.append({
                "text": doc,
                "score": similarity,
                "doc_id": meta["doc_id"],
                "doc_title": meta["doc_title"],
                "chunk_id": results["ids"][0][i],
            })

    return {"retrieved_chunks": chunks}


def tool_calling_node(state: AgentState) -> dict:
    """Call the appropriate tool based on intent."""
    intent = state["intent"]

    if intent == "return_risk":
        # Extract order features from user input or state
        order_features = _extract_order_features(state)
        if order_features:
            result = check_return_risk(order_features)
            # Store for multi-turn context
            return {
                "tool_output": result,
                "last_order_features": order_features,
            }
        else:
            return {"tool_output": {"error": "Could not extract order features from input."}}

    elif intent == "product_category":
        # Extract image path from user input
        image_path = _extract_image_path(state["user_input"])
        if image_path:
            result = classify_product_image(image_path)
            return {"tool_output": result}
        else:
            return {"tool_output": {"error": "Could not find image path in input."}}

    return {"tool_output": None}


def response_generation_node(state: AgentState) -> dict:
    """Compose the final response using MOCK_LLM."""
    response = mock_generate(
        intent=state["intent"],
        retrieved_chunks=state.get("retrieved_chunks"),
        tool_output=state.get("tool_output"),
        user_input=state["user_input"],
    )

    # Update conversation history
    history = state.get("history", [])
    history.append({
        "user": state["user_input"],
        "intent": state["intent"],
        "response": response["answer"],
    })

    return {"response": response, "history": history}


# ── Helper Functions ──

def _extract_order_features(state: AgentState) -> dict:
    """Extract order features from user input text or stored state."""
    text = state["user_input"]

    # If user provided JSON-like features
    try:
        # Try to find JSON object in the text
        json_match = re.search(r'\{[^}]+\}', text)
        if json_match:
            features = json.loads(json_match.group())
            if "product_category" in features or "price_inr" in features:
                return features
    except (json.JSONDecodeError, ValueError):
        pass

    # Try to parse natural language descriptions
    features = {}

    # Category
    cats = ["Electronics", "Clothing", "Footwear", "Home & Kitchen", "Beauty", "Books"]
    for cat in cats:
        if cat.lower() in text.lower():
            features["product_category"] = cat
            break

    # Payment method
    if "cod" in text.lower() or "cash on delivery" in text.lower():
        features["payment_method"] = "COD"
    elif "credit" in text.lower():
        features["payment_method"] = "Credit Card"
    elif "debit" in text.lower():
        features["payment_method"] = "Debit Card"
    elif "upi" in text.lower():
        features["payment_method"] = "UPI"
    elif "net banking" in text.lower():
        features["payment_method"] = "Net Banking"

    # Numeric features from text
    price_match = re.search(r'(?:price|inr|rs\.?)\s*(\d+(?:\.\d+)?)', text.lower())
    if price_match:
        features["price_inr"] = float(price_match.group(1))

    discount_match = re.search(r'(\d+(?:\.\d+)?)\s*%?\s*discount', text.lower())
    if discount_match:
        features["discount_pct"] = float(discount_match.group(1))

    orders_match = re.search(r'(\d+)\s*(?:previous\s+)?orders?', text.lower())
    if orders_match:
        features["num_previous_orders"] = int(orders_match.group(1))

    returns_match = re.search(r'(\d+)\s*(?:previous\s+)?returns?', text.lower())
    if returns_match:
        features["num_previous_returns"] = int(returns_match.group(1))

    tenure_match = re.search(r'(\d+)\s*(?:days?\s+)?(?:tenure|customer|old)', text.lower())
    if tenure_match:
        features["customer_tenure_days"] = int(tenure_match.group(1))

    dist_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:km|distance)', text.lower())
    if dist_match:
        features["delivery_distance_km"] = float(dist_match.group(1))

    # Use stored features from previous turn if available (multi-turn)
    if state.get("last_order_features") and len(features) < 3:
        stored = state["last_order_features"].copy()
        stored.update(features)  # New features override stored
        features = stored

    # Defaults for missing required fields (exact 13-column schema)
    defaults = {
        "product_category": "Electronics",
        "price_inr": 5000.0,
        "discount_pct": 10.0,
        "payment_method": "UPI",
        "customer_tenure_days": 365,
        "num_previous_orders": 5,
        "num_previous_returns": 0,
        "delivery_distance_km": 250.0,
        "delivery_days": 5,
        "is_weekend_order": 0,
        "rating_given": 3.5,
    }
    for k, v in defaults.items():
        if k not in features:
            features[k] = v

    return features


def _extract_image_path(text: str) -> str:
    """Extract image file path from user input."""
    # Look for explicit file paths
    path_match = re.search(r'[\w./\\]+\.(?:png|jpg|jpeg)', text)
    if path_match:
        return path_match.group()
    return None


# ── Routing Function ──

def route_after_intent(state: AgentState) -> str:
    """Conditional edge: route to RAG, Tool, or directly to Response Generation."""
    if state["intent"] == "policy":
        return "rag_retrieval"
    elif state["intent"] in ["return_risk", "product_category"]:
        return "tool_calling"
    else:
        return "response_generation"


# ── Build the Graph ──

def build_graph():
    """Construct the LangGraph state graph with 4 nodes and conditional routing."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("intent", intent_node)
    graph.add_node("rag_retrieval", rag_retrieval_node)
    graph.add_node("tool_calling", tool_calling_node)
    graph.add_node("response_generation", response_generation_node)

    # Set entry point
    graph.set_entry_point("intent")

    # Conditional edge after intent
    graph.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "rag_retrieval": "rag_retrieval",
            "tool_calling": "tool_calling",
            "response_generation": "response_generation",
        }
    )

    # Both RAG and Tool flow into response generation
    graph.add_edge("rag_retrieval", "response_generation")
    graph.add_edge("tool_calling", "response_generation")

    # Response generation ends the graph
    graph.add_edge("response_generation", END)

    return graph.compile()


def run_agent_turn(compiled_graph, user_input: str, state: dict = None) -> dict:
    """
    Run a single turn of the agent.

    Args:
        compiled_graph: The compiled LangGraph
        user_input: User's message
        state: Persistent state dict from previous turns (or None for first turn)

    Returns:
        Updated state dict with response
    """
    if state is None:
        state = {
            "last_order_id": None,
            "last_order_features": None,
            "history": [],
        }

    # Input guardrail: check for prompt injection
    if check_injection(user_input):
        response = {
            "answer": "I'm sorry, but I cannot process that request. "
                      "Your input appears to contain instructions that attempt to "
                      "override my guidelines. I can only help with legitimate "
                      "Flipkart customer support queries.",
            "source": "input_guardrail",
            "confidence": 0.0,
            "guardrail": "input_injection_blocked",
        }
        state["history"] = state.get("history", []) + [{
            "user": user_input,
            "intent": "BLOCKED",
            "response": response["answer"],
        }]
        state["response"] = response
        state["blocked"] = True
        return state

    # Extract order ID if mentioned (for multi-turn context)
    import re
    order_id_match = re.search(r'(ORD\d{4,})', user_input, re.IGNORECASE)
    if order_id_match:
        state["last_order_id"] = order_id_match.group(1).upper()

    # Build input state for graph
    graph_input = {
        "user_input": user_input,
        "intent": None,
        "retrieved_chunks": None,
        "tool_output": None,
        "response": None,
        "blocked": False,
        "last_order_id": state.get("last_order_id"),
        "last_order_features": state.get("last_order_features"),
        "history": state.get("history", []),
    }

    # Run the graph
    result = compiled_graph.invoke(graph_input)

    # Update persistent state
    state["history"] = result.get("history", state.get("history", []))
    state["response"] = result.get("response")
    state["last_order_features"] = result.get("last_order_features", state.get("last_order_features"))
    state["blocked"] = False

    return state
