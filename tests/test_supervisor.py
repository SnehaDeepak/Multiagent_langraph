"""
tests/test_supervisor.py
Unit tests for the supervisor routing logic.
Tests routing decisions without calling Azure OpenAI (mocked).
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import HumanMessage
from memory.state import AgentState
from agents.supervisor import supervisor_node, route_after_supervisor


def make_state(**kwargs) -> AgentState:
    defaults = {
        "task": "Research AI trends and write a summary",
        "messages": [HumanMessage(content="start")],
        "iteration_count": 0,
        "research_output": "",
        "analysis_output": "",
        "final_report": "",
        "next_agent": "supervisor",
        "human_approved": False,
        "tool_results": [],
        "errors": [],
    }
    defaults.update(kwargs)
    return AgentState(**defaults)


class TestRouteAfterSupervisor:
    """Test conditional edge routing — no LLM calls needed."""

    def test_routes_to_researcher_when_next_agent_is_researcher(self):
        state = make_state(next_agent="researcher", iteration_count=1)
        assert route_after_supervisor(state) == "researcher"

    def test_routes_to_finish_when_next_agent_is_finish(self):
        state = make_state(next_agent="FINISH", iteration_count=2)
        assert route_after_supervisor(state) == "FINISH"

    def test_forces_finish_when_iteration_count_exceeds_limit(self):
        state = make_state(next_agent="researcher", iteration_count=11)
        assert route_after_supervisor(state) == "FINISH"

    def test_routes_to_analyst(self):
        state = make_state(next_agent="analyst", iteration_count=3)
        assert route_after_supervisor(state) == "analyst"


class TestSupervisorNode:
    """Test supervisor node with mocked LLM."""

    @patch("agents.supervisor.get_llm")
    def test_supervisor_increments_iteration_count(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_llm.with_structured_output.return_value = mock_structured

        from agents.supervisor import RoutingDecision
        mock_structured.invoke.return_value = RoutingDecision(
            next_agent="researcher",
            reasoning="Need to gather information first."
        )

        state = make_state(iteration_count=2)
        result = supervisor_node(state)

        assert result["iteration_count"] == 3
        assert result["next_agent"] == "researcher"

    @patch("agents.supervisor.get_llm")
    def test_supervisor_returns_message(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_llm.with_structured_output.return_value = mock_structured

        from agents.supervisor import RoutingDecision
        mock_structured.invoke.return_value = RoutingDecision(
            next_agent="analyst",
            reasoning="Research complete, time to analyse."
        )

        state = make_state(research_output="Some research here")
        result = supervisor_node(state)

        assert len(result["messages"]) == 1
        assert "analyst" in result["messages"][0].content


class TestGraphIntegration:
    """Integration test — runs the full graph with mocked LLM calls."""

    @patch("agents.supervisor.get_llm")
    @patch("agents.researcher.get_llm")
    @patch("agents.analyst_writer.get_llm")
    def test_full_graph_completes(self, mock_writer_llm, mock_analyst_llm,
                                   mock_researcher_llm, mock_supervisor_llm):
        """Smoke test: graph runs from start to END without errors."""
        from graph import build_graph
        from langchain_core.messages import AIMessage

        # Mock all LLM responses
        def make_mock_llm(content):
            m = MagicMock()
            m.with_structured_output.return_value = m
            m.bind_tools.return_value = m
            m.invoke.return_value = AIMessage(content=content)
            return m

        from agents.supervisor import RoutingDecision
        sup_mock = MagicMock()
        sup_mock.with_structured_output.return_value = sup_mock
        # First call → researcher, second call → FINISH
        sup_mock.invoke.side_effect = [
            RoutingDecision(next_agent="researcher", reasoning="Need research"),
            RoutingDecision(next_agent="FINISH", reasoning="Done"),
        ]
        mock_supervisor_llm.return_value = sup_mock
        mock_researcher_llm.return_value = make_mock_llm("Research findings here.")
        mock_analyst_llm.return_value = make_mock_llm("Analysis complete.")
        mock_writer_llm.return_value = make_mock_llm("Final report.")

        graph = build_graph(checkpointer=None)
        initial = AgentState(
            task="Test task",
            messages=[HumanMessage(content="Test task")],
        )
        config = {"configurable": {"thread_id": "test-001"}}
        result = graph.invoke(initial, config=config)
        assert isinstance(result, dict)
