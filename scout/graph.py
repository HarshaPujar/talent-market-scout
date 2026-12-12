"""Assemble the StateGraph."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "clarify", "plan", "approve_plan", "fetch", "broaden",
                 "analyse_batch", "merge_analysis", "write_brief"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.route_after_intake, {"clarify": "clarify", "plan": "plan"})
    g.add_edge("clarify", "intake")                       # re-parse with the new answers
    g.add_conditional_edges("plan", nodes.route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"})
    g.add_edge("approve_plan", "fetch")
    g.add_conditional_edges("fetch", nodes.route_after_fetch,
                            ["broaden", "merge_analysis", "analyse_batch"])
    g.add_edge("broaden", "fetch")                        # the retry loop
    g.add_edge("analyse_batch", "merge_analysis")         # fan-in after all parallel batches
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
