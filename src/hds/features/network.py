"""Network / graph features.

Derived from the peer-recognition log: edges point from the sender
of a thank-you to the receiver. We convert that log into a graph up to a
given snapshot date and compute three classes of signal:

* Connectivity — number of immediate connections.
* Contagion — how many of those connections resigned recently.
* Influence — in-degree centrality as a proxy for how influential each
  employee is in the network.

Attrition tends to cluster: losing an influential neighbour or several
neighbours in quick succession is a strong leading indicator that the
remaining employee is also preparing to leave.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd


def build_recognition_graph(recognition: pd.DataFrame, asof: pd.Timestamp, lookback_months: int = 12) -> nx.DiGraph:
    """Build a directed graph of thank-yous in the ``lookback_months`` prior to ``asof``."""
    start = asof - pd.DateOffset(months=lookback_months)
    window = recognition[(recognition["EVENT_DATE"] >= start) & (recognition["EVENT_DATE"] < asof)]
    g = nx.DiGraph()
    for sender, receiver in window[["SENDER_ID", "RECEIVER_ID"]].itertuples(index=False):
        if g.has_edge(sender, receiver):
            g[sender][receiver]["weight"] += 1
        else:
            g.add_edge(sender, receiver, weight=1)
    return g


def network_features_for_snapshot(
    employees_snapshot: pd.DataFrame,
    recognition: pd.DataFrame,
    recent_resignees: set[str],
    asof: pd.Timestamp,
    lookback_months: int = 12,
) -> pd.DataFrame:
    """Compute per-employee network features for a single ``as_of`` date.

    Parameters
    ----------
    employees_snapshot
        Employee rows all sharing the same ``AS_OF_DATE``.
    recognition
        Recognition event log (full history — it is windowed internally).
    recent_resignees
        Set of employee ids who tendered resignation in the recent past
        (e.g. last 3 months). Used to compute contagion signals.
    asof
        Snapshot date.
    lookback_months
        Window length for building the graph.
    """
    graph = build_recognition_graph(recognition, asof=asof, lookback_months=lookback_months)
    undirected = graph.to_undirected()
    try:
        centrality = nx.in_degree_centrality(graph)
    except ZeroDivisionError:  # empty graph
        centrality = {}

    rows = []
    for emp_id in employees_snapshot["EMPLOYEE_ID"]:
        neighbours = set(undirected.neighbors(emp_id)) if emp_id in undirected else set()
        resigned_neighbours = neighbours & recent_resignees
        rows.append(
            {
                "EMPLOYEE_ID": emp_id,
                "AS_OF_DATE": asof,
                "NET_CONNECTIONS": len(neighbours),
                "NET_RESIGNED_NEIGHBOURS": len(resigned_neighbours),
                "NET_RESIGNED_NEIGHBOUR_RATIO": (
                    len(resigned_neighbours) / len(neighbours) if neighbours else 0.0
                ),
                "NET_IN_DEGREE_CENTRALITY": centrality.get(emp_id, 0.0),
                "NET_ACTIVE": int(emp_id in graph),
            }
        )
    return pd.DataFrame(rows)


def add_network_features(
    employees: pd.DataFrame,
    recognition: pd.DataFrame,
    lookback_months: int = 12,
    resignee_window_months: int = 3,
) -> pd.DataFrame:
    """Compute network features for every ``AS_OF_DATE`` in ``employees``.

    A recently-resigned neighbour is any employee whose ``TENDER_DATE_FINAL``
    falls within the ``resignee_window_months`` prior to the snapshot.
    """
    out = []
    tender = pd.to_datetime(employees.get("TENDER_DATE_FINAL"))
    for asof, group in employees.groupby("AS_OF_DATE"):
        window_start = asof - pd.DateOffset(months=resignee_window_months)
        recent_mask = tender.between(window_start, asof, inclusive="both")
        recent = set(employees.loc[recent_mask, "EMPLOYEE_ID"])
        out.append(
            network_features_for_snapshot(
                group, recognition, recent, pd.Timestamp(asof), lookback_months=lookback_months
            )
        )
    features = pd.concat(out, ignore_index=True)
    return employees.merge(features, on=["EMPLOYEE_ID", "AS_OF_DATE"], how="left")
