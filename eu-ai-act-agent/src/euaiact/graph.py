from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from euaiact.llm import Llm
from euaiact.nodes.classify import classify
from euaiact.nodes.draft import draft_annex_iv
from euaiact.nodes.gaps import analyse_gaps
from euaiact.retriever import Retriever
from euaiact.schemas import AnnexIVDraft, Classification, GapReport, ReviewDecision


class AgentState(TypedDict, total=False):
    description: str
    documentation: str
    classification: Classification
    gaps: GapReport
    decision: ReviewDecision
    draft: AnnexIVDraft | None


def build_graph(llm: Llm, retriever: Retriever):
    def classify_node(state: AgentState) -> dict:
        return {"classification": classify(state["description"], llm, retriever)}

    def gaps_node(state: AgentState) -> dict:
        gaps = analyse_gaps(
            state["description"],
            state.get("documentation", ""),
            state["classification"],
            llm,
            retriever,
        )
        return {"gaps": gaps}

    def human_review(state: AgentState) -> dict:
        raw = interrupt({"classification": state["classification"], "gaps": state["gaps"]})
        decision = raw if isinstance(raw, ReviewDecision) else ReviewDecision.model_validate(raw)
        update: dict = {"decision": decision}
        if decision.action == "reject":
            update["draft"] = None
        elif (
            decision.action == "edit"
            and decision.tier is not None
            and decision.tier is not state["classification"].tier
        ):
            edited = state["classification"].model_copy(update={"tier": decision.tier})
            update["classification"] = edited
            update["gaps"] = analyse_gaps(
                state["description"], state.get("documentation", ""), edited, llm, retriever
            )
        return update

    def route(state: AgentState) -> Literal["draft_annex_iv", "__end__"]:
        return END if state["decision"].action == "reject" else "draft_annex_iv"

    def draft_node(state: AgentState) -> dict:
        return {
            "draft": draft_annex_iv(
                state["description"], state.get("documentation", ""), state["gaps"], llm, retriever
            )
        }

    g = StateGraph(AgentState)
    g.add_node("classify", classify_node)
    g.add_node("analyse_gaps", gaps_node)
    g.add_node("human_review", human_review)
    g.add_node("draft_annex_iv", draft_node)
    g.add_edge(START, "classify")
    g.add_edge("classify", "analyse_gaps")
    g.add_edge("analyse_gaps", "human_review")
    g.add_conditional_edges("human_review", route, {"draft_annex_iv": "draft_annex_iv", END: END})
    g.add_edge("draft_annex_iv", END)
    return g.compile(checkpointer=MemorySaver())
